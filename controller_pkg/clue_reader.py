#!/usr/bin/env python3
"""
Clue board reader: finds the blue board in a BGR frame, straightens it,
cuts out each character and classifies it with a trained CNN (TFLite).

Usage:
    reader = ClueReader('/path/to/conv_model.tflite')
    result = reader.read(frame)          # (top_text, bottom_text) or None
"""

import cv2
import numpy as np

# Gray panel inset inside the blue border, as a fraction of the board size.
# Tune on a clean straight-on board: panel_width / board_width, etc.
PANEL_MARGIN_X = 0.12
PANEL_MARGIN_Y = 0.08

# Prefer the lightweight runtime if installed (pip install tflite-runtime),
# otherwise fall back to the interpreter that ships with full TensorFlow.
try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

# Blue filter used for the board and the characters (from the notebook)
LOWER_BLUE = np.array([105, 120, 50])
UPPER_BLUE = np.array([125, 255, 255])

BOARD_W, BOARD_H = 600, 360        # Size of the straightened board
MIN_AREA_FRAC = 0.004              # Smallest board area, as a fraction of the whole frame
GLYPH_W, GLYPH_H = 32, 48          # CNN input size (width, height)

# !!! Must be in the SAME ORDER as the labels you trained the CNN with !!!
CLASSES = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'


def order_corners(pts):
    """Orders 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


class ClueReader:
    def __init__(self, model_path):
        self.interp = Interpreter(model_path=model_path)
        self.interp.allocate_tensors()

        inp = self.interp.get_input_details()[0]
        out = self.interp.get_output_details()[0]
        self.in_idx, self.out_idx = inp['index'], out['index']
        self.in_dtype = inp['dtype']
        self.in_quant = inp['quantization']          # (scale, zero_point); (0, 0) if float

        # We feed one glyph at a time, so the model must take (1, 48, 32, 1)
        if tuple(inp['shape']) != (1, GLYPH_H, GLYPH_W, 1):
            raise ValueError(f"Model input shape is {tuple(inp['shape'])}, "
                             f"expected (1, {GLYPH_H}, {GLYPH_W}, 1)")
        if out['shape'][-1] != len(CLASSES):
            raise ValueError(f"Model has {out['shape'][-1]} outputs but CLASSES "
                             f"has {len(CLASSES)} entries")

        # The first invoke is slower; do it now instead of mid-round
        self.classify(np.zeros((GLYPH_H, GLYPH_W), np.uint8))

        self.dst = np.array([[0, 0], [BOARD_W, 0], [BOARD_W, BOARD_H], [0, BOARD_H]], np.float32)

        mx, my = PANEL_MARGIN_X * BOARD_W, PANEL_MARGIN_Y * BOARD_H
        self.panel_dst = np.array([[mx, my], [BOARD_W - mx, my],
                                [BOARD_W - mx, BOARD_H - my], [mx, BOARD_H - my]], np.float32)

    # ----------------------------------------------------------
    # Step 1: find and straighten the board
    # ----------------------------------------------------------
    def find_board_quad(self, img, min_area_frac=MIN_AREA_FRAC):
        """
        Looks for a FULL blue rectangle in the frame (not clipped by the edges,
        4 corners, area at least min_area_frac of the frame).
        Returns (corners, area_frac) for the largest one, or None.
        """
        h, w = img.shape[:2]
        min_area = min_area_frac * h * w

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_BLUE, UPPER_BLUE)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best, best_area = None, 0.0
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area or area <= best_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
                continue                                    # clipped by the frame edge
            hull = cv2.convexHull(c)
            approx = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
            if len(approx) != 4:
                continue
            best, best_area = approx, area

        if best is None:
            return None
        return best, best_area / (h * w)

    #If blue fails, look for grey rectangle
    def find_panel_quad(self, img, min_area_frac=MIN_AREA_FRAC):
        """
        Fallback: finds the gray panel as a HOLE inside a blue blob. Immune to other
        blue boards touching the outer border. Returns 4 corners or None.
        """
        h, w = img.shape[:2]
        min_area = 0.4 * min_area_frac * h * w          # panel is smaller than the board

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_BLUE, UPPER_BLUE)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            return None
        hier = hier[0]

        best, best_area = None, 0.0
        for i, c in enumerate(cnts):
            parent = hier[i][3]
            if parent == -1:                              # only look at holes
                continue
            area = cv2.contourArea(c)
            if area < min_area or area <= best_area:
                continue

            # the blue blob around the hole must not be clipped by the frame edge
            x, y, bw, bh = cv2.boundingRect(cnts[parent])
            if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
                continue

            hull = cv2.convexHull(c)
            approx = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
            if len(approx) != 4:
                continue
            best, best_area = approx, area
        return best

    def find_board(self, img):
        """Returns the straightened board (BOARD_H x BOARD_W BGR), or None."""
        found = self.find_board_quad(img)
        if found is not None:
            M = cv2.getPerspectiveTransform(order_corners(found[0]), self.dst)
        else:
            panel = self.find_panel_quad(img)             # board merged with another one
            if panel is None:
                return None
            M = cv2.getPerspectiveTransform(order_corners(panel), self.panel_dst)
        return cv2.warpPerspective(img, M, (BOARD_W, BOARD_H))

    # ----------------------------------------------------------
    # Step 2: cut out characters
    # ----------------------------------------------------------
    def extract_chars(self, board):
        """Returns (mask, top_boxes, bottom_boxes), each list sorted left to right."""
        H, W = board.shape[:2]
        hsv = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_BLUE, UPPER_BLUE)

        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 30 or not (0.07 * H < h < 0.30 * H):  # drop specks and big blobs
                continue
            boxes.append((x, y, w, h))

        top = sorted(b for b in boxes if b[1] + b[3] / 2 < 0.5 * H and b[0] > 0.35 * W)
        bottom = sorted(b for b in boxes if b[1] + b[3] / 2 >= 0.5 * H)
        return mask, top, bottom

    @staticmethod
    def box_to_canvas(mask, box, out_w=GLYPH_W, out_h=GLYPH_H, pad=4):
        """Crops one character, rescales it keeping aspect ratio, centers it on a canvas."""
        x, y, w, h = box
        g = mask[y:y + h, x:x + w]
        s = min((out_w - 2 * pad) / w, (out_h - 2 * pad) / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((out_h, out_w), np.uint8)
        ox, oy = (out_w - nw) // 2, (out_h - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = g
        return canvas

    # ----------------------------------------------------------
    # Step 3: classify
    # ----------------------------------------------------------
    def read(self, img):
        """
        Returns (top_text, bottom_text), or None if no board / no characters were found.
        """
        board = self.find_board(img)
        if board is None:
            return None

        mask, top, bottom = self.extract_chars(board)
        boxes = top + bottom
        if not boxes:
            return None

        glyphs = [self.box_to_canvas(mask, b) for b in boxes]
        text = ''.join(CLASSES[self.classify(g)] for g in glyphs)
        return text[:len(top)], text[len(top):]

    def classify(self, glyph):
        """Runs the TFLite model on one (48, 32) uint8 glyph; returns the class index."""
        x = glyph.astype(np.float32)[None, ..., None] / 255.0   # (1, 48, 32, 1)
        if self.in_dtype != np.float32:                         # quantized model
            scale, zero = self.in_quant
            x = np.round(x / scale + zero).astype(self.in_dtype)
        self.interp.set_tensor(self.in_idx, x)
        self.interp.invoke()
        return int(np.argmax(self.interp.get_tensor(self.out_idx)[0]))
