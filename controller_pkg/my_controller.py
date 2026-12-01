#!/usr/bin/env python3
"""!
@file my_controller.py
@brief Drives the robot! TODO documentation
"""

import numpy as np
import rclpy
import cv2
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge, CvBridgeError
from std_msgs.msg import String

# Score tracker
TEAM_NAME = 'TeamName'
PASSWORD = 'password'
START_TIMER_MSG = String(data=f'{TEAM_NAME},{PASSWORD},0,NA')
END_TIMER_MSG = String(data=f'{TEAM_NAME},{PASSWORD},-1,NA')

# Road following
ROI_FRACTION = 0.60            # Cut off this fraction of the top to look at road for driving
ROAD_LOWER = (0, 0, 50)        # HSV range for the gray road    TUNE
ROAD_UPPER = (180, 40, 130)
KP = 3.60                      # TUNE
KD = 0.55                      # TUNE
SPEED = 0.70                   # m/s    TUNE

# Clue boards
BLUE_LOWER = (110, 150, 50)    # HSV range for the blue board border    TUNE
BLUE_UPPER = (130, 255, 255)
BLUE_FRACTION = 0.020          # Fraction of the image that must be blue    TUNE
CLUE_READ_TIME = 6.0           # How long to stop at a board (s)    TUNE
CLUE_COOLDOWN = 5.0            # Ignore blue this long after reading a board (s)

# Red line before the crosswalk
RED_LOWER = (0, 150, 100)      # HSV range for the red line    TUNE
RED_UPPER = (10, 255, 255)
RED_FRACTION = 0.105           # Fraction of the ROI that must be red to stop    TUNE
ALIGN_KP = 13.0                # How hard to turn while squaring up    TUNE
ALIGN_TOLERANCE = 0.005        # Slope of the red line that counts as level    TUNE

# Pedestrian and crossing
MOTION_FRACTION = 0.001        # Fraction of the image that must change to count as movement    TUNE
QUIET_TIME = 0.3               # Frame must be still this long before we go
CROSS_SPEED = 1.2              # m/s    TUNE
CROSS_TIME = 2.0               # How long to drive straight across (s)    TUNE

# Second clue board
BOARD2_DELAY = 4.4             # Seconds of PD after crossing before we look right    TUNE
LOOK_TURN_SPEED = 0.8          # rad/s while turning to look for the board    TUNE
LOOK_MAX_TIME = 3.0            # Give up looking after this long (s)

# Timing
ROUND_LENGTH = 235.0           # End before the 240 s round is over


class MyControllerNode(Node):
    """!
    @brief ROS 2 node that drives the robot through the competition course.
    """

    def __init__(self):
        """!
        @brief Creates publishers and subscribers; starts timer.
        """
        super().__init__(node_name='my_controller_node',
                        parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.bridge = CvBridge()

        self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.score_pub = self.create_publisher(String, '/score_tracker', 1)
        self.image_sub = self.create_subscription(Image, '/camera/image_raw', self.callback, 1)

        # States
        self.state = 'WAITING'
        self.state_start_time = 0.0
        self.round_start_time = 0.0

        # PD memory
        self.last_error = 0.0
        self.last_time = None

        # Clue memory
        self.clue_id = 0
        self.last_clue_time = -100.0

        # Crosswalk memory
        self.crosswalk_done = False     # True once we've crossed, so we ignore red after
        self.last_gray = None           # Previous frame, to compare against
        self.motion = 0.0               # How much the image changed (for the debug window)
        self.saw_pedestrian = False     # Have we seen the pedestrian move yet?
        self.last_motion_time = 0.0     # When we last saw movement

        # Second board memory
        self.crosswalk_exit_time = None # When we finished crossing
        self.board2_done = False        # True once we've looked for board 2
        self.look_time = 0.0            # How long we turned right, so we can turn back

        # Start the round after 1 s so the publishers have time to connect
        self.start_timer = self.create_timer(1.0, self.start_round)

    # ========================================================
    # Helpers
    # ========================================================

    def start_round(self):
        """!
        @brief Runs once at the start: sends the start-timer message and begins driving.
        """
        self.start_timer.cancel()
        self.score_pub.publish(START_TIMER_MSG)
        self.round_start_time = self.now()
        self.change_state('DRIVE')

    def now(self):
        """!
        @brief Returns the current simulation time in seconds.
        """
        return self.get_clock().now().nanoseconds / 1e9

    def change_state(self, new_state):
        """!
        @brief Switches to a new state and remembers when it happened.
        @param new_state Name of the new state.
        """
        self.get_logger().info(f'{self.state} -> {new_state}')
        self.state = new_state
        self.state_start_time = self.now()
        self.last_error = 0.0

    def time_in_state(self):
        """!
        @brief Returns how many seconds we have been in the current state.
        """
        return self.now() - self.state_start_time

    def stop(self):
        """!
        @brief Stops the robot.
        """
        self.vel_pub.publish(Twist())

    # ========================================================
    # Main loop: runs every time a camera frame arrives
    # ========================================================

    def callback(self, msg):
        """!
        @brief Runs on every camera frame: decides what to do and sends a command.
        @param msg The ROS image message from the camera.
        """
        if self.state in ('WAITING', 'DONE'):
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError as e:
            self.get_logger().error(str(e))
            return
        if self.now() - self.round_start_time > ROUND_LENGTH:
            self.stop()
            self.score_pub.publish(END_TIMER_MSG)
            self.change_state('DONE')
            return

        if self.state == 'DRIVE':
            if self.sees_clue_board(frame):
                self.stop()
                self.change_state('READ_CLUE')
            elif not self.crosswalk_done and self.red_fraction(frame) > RED_FRACTION:
                self.stop()
                self.change_state('SQUARE_UP')
            elif self.time_to_look_for_board2():
                self.stop()
                self.board2_done = True
                self.change_state('LOOK_RIGHT')
            else:
                self.follow_road(frame)

        elif self.state == 'READ_CLUE':
            self.stop()
            if self.time_in_state() > CLUE_READ_TIME:
                clue = self.read_clue(frame)
                if clue is not None:
                    self.send_clue(clue)
                self.last_clue_time = self.now()
                if self.look_time > 0:
                    self.change_state('TURN_BACK')      # We turned to find this board
                else:
                    self.change_state('DRIVE')
        elif self.state == 'SQUARE_UP':
            if self.square_up(frame):
                self.stop()
                self.change_state('AT_CROSSWALK')
        elif self.state == 'AT_CROSSWALK':
            self.stop()
            if self.pedestrian_just_crossed(frame):
                self.change_state('CROSS')
        elif self.state == 'CROSS':
            twist = Twist()
            twist.linear.x = CROSS_SPEED        # Straight ahead, no steering
            self.vel_pub.publish(twist)
            if self.time_in_state() > CROSS_TIME:
                self.crosswalk_done = True
                self.crosswalk_exit_time = self.now()
                self.change_state('DRIVE')

        elif self.state == 'LOOK_RIGHT':
            twist = Twist()
            twist.angular.z = -LOOK_TURN_SPEED      # negative = turn right, in place
            self.vel_pub.publish(twist)
            if self.blue_fraction(frame) > BLUE_FRACTION:
                self.look_time = self.time_in_state()
                self.stop()
                self.change_state('READ_CLUE')
            elif self.time_in_state() > LOOK_MAX_TIME:
                self.look_time = self.time_in_state()
                self.change_state('TURN_BACK')      # didn't find it, turn back anyway

        elif self.state == 'TURN_BACK':
            twist = Twist()
            twist.angular.z = LOOK_TURN_SPEED       # positive = turn left, in place
            self.vel_pub.publish(twist)
            if self.time_in_state() > self.look_time:
                self.look_time = 0.0
                self.stop()
                self.change_state('DRIVE')

        self.show_debug(frame)

    # ========================================================
    # Road following
    # ========================================================

    def find_road_center(self, frame):
        """!
        @brief Finds the x position of the center of the gray road.
        @param frame BGR image.
        @return (center_x, mask). center_x is None if no road is visible.
        """
        height = frame.shape[0]
        roi = frame[int(height * ROI_FRACTION):, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, ROAD_LOWER, ROAD_UPPER)

        M = cv2.moments(mask)
        if M['m00'] == 0:
            return None, mask
        center_x = M['m10'] / M['m00']
        return center_x, mask

    def follow_road(self, frame):
        """!
        @brief Steers toward the road center using a PD controller.
        @param frame BGR image.
        """
        road_x, mask = self.find_road_center(frame)

        if road_x is None:
            self.get_logger().warn('No road found, keeping last command')
            return

        # Positive error = road is left of the image center = turn left
        image_center = frame.shape[1] / 2
        error = (image_center - road_x) / image_center

        now = self.now()
        dt = now - self.last_time if self.last_time is not None else 0.0
        self.last_time = now

        p_term = KP * error
        d_term = KD * (error - self.last_error) / dt if dt > 0 else 0.0
        self.last_error = error

        twist = Twist()
        twist.linear.x = SPEED
        twist.angular.z = p_term + d_term
        self.vel_pub.publish(twist)

    # ========================================================
    # Red line
    # ========================================================
    def red_mask(self, frame):
        """!
        @brief Finds the red line in the bottom of the image.
        @param frame BGR image.
        @return Black/white mask of the ROI (white = red).
        """
        height = frame.shape[0]
        roi = frame[int(height * ROI_FRACTION):, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, RED_LOWER, RED_UPPER)
    
    def red_fraction(self, frame):
        """!
        @brief Measures how much of the ROI is red.
        @param frame BGR image.
        @return Fraction of ROI pixels that are red (0 to 1).
        """
        mask = self.red_mask(frame)
        return np.count_nonzero(mask) / mask.size
    
    def red_line_slope(self, frame):
        """!
        @brief Measures how tilted the red line looks.
        @param frame BGR image.
        @return Slope of the line: 0 = level (robot is square),
                negative = right end higher (robot is angled right),
                positive = left end higher (robot is angled left).
                None if there isn't enough red to tell.
        """
        ys, xs = np.nonzero(self.red_mask(frame))
        if len(xs) < 50:
            return None
        # Fit a straight line y = slope * x + b through all the red pixels
        slope, b = np.polyfit(xs, ys, 1)
        return slope
    
    def square_up(self, frame):
        """!
        @brief Turns in place so the robot faces straight across the red line.
        @param frame BGR image.
        @return True once the line is level (or can't be seen).
        """
        slope = self.red_line_slope(frame)
        if slope is None or abs(slope) < ALIGN_TOLERANCE:
            return True
        # Angled right (slope < 0) -> turn left (positive angular.z), and vice versa
        twist = Twist()
        twist.angular.z = -ALIGN_KP * slope
        self.vel_pub.publish(twist)
        return False

    # ========================================================
    # Pedestrian
    # ========================================================
    def measure_motion(self, frame):
        """!
        @brief Measures how much the image changed since the last frame.
                Only meaningful while the robot is stopped.
        @param frame BGR image.
        @return Fraction of pixels that changed (0 to 1).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)    # blur so tiny noise doesn't count
        if self.last_gray is None:
            self.last_gray = gray
            return 0.0
        diff = cv2.absdiff(gray, self.last_gray)    # how much each pixel changed
        self.last_gray = gray
        return np.count_nonzero(diff > 25) / diff.size
    
    def pedestrian_just_crossed(self, frame):
        """!
        @brief Decides when it's safe to cross: right after the pedestrian
                finishes walking across (they then wait about 3 s).
        @param frame BGR image.
        @return True once we've seen movement and then QUIET_TIME of stillness.
        """
        self.motion = self.measure_motion(frame)
        if self.motion > MOTION_FRACTION:
            self.saw_pedestrian = True
            self.last_motion_time = self.now()
            return False
        still_for = self.now() - self.last_motion_time
        return self.saw_pedestrian and still_for > QUIET_TIME

    # ========================================================
    # Second clue board
    # ========================================================

    def time_to_look_for_board2(self):
        """!
        @brief Checks whether we've driven long enough after the crosswalk to
                be next to the second clue board.
        @return True once BOARD2_DELAY seconds have passed since crossing
                (only once).
        """
        if self.board2_done or self.crosswalk_exit_time is None:
            return False
        return self.now() - self.crosswalk_exit_time > BOARD2_DELAY

    # ========================================================
    # Clue boards
    # ========================================================

    def blue_fraction(self, frame):
        """!
        @brief Measures how much of the image is clue-board blue.
        @param frame BGR image.
        @return Fraction of pixels that are blue (0 to 1).
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER)
        return np.count_nonzero(mask) / mask.size

    def sees_clue_board(self, frame):
        """!
        @brief Checks whether enough blue is in view to be a clue board.
        @param frame BGR image.
        @return True if a board is close enough to read.
        """
        if self.now() - self.last_clue_time < CLUE_COOLDOWN:
            return False
        return self.blue_fraction(frame) > BLUE_FRACTION

    def read_clue(self, frame):
        """!
        @brief Reads the clue text off the board in the image.
        @param frame BGR image with a clue board in view.
        @return The clue as a string (e.g. 'SIZE 0003'), or None if it can't be read.
        """
        # TODO Implement
        return None

    def send_clue(self, clue):
        """!
        @brief Sends a clue to the score tracker.
        @param clue The clue text.
        """
        self.clue_id += 1
        msg = String(data=f'{TEAM_NAME},{PASSWORD},{self.clue_id},{clue}')
        self.score_pub.publish(msg)
        self.get_logger().info(f'Sent clue {self.clue_id}: {clue}')

    # ========================================================
    # Debug window
    # ========================================================

    def show_debug(self, frame):
        """!
        @brief Shows the camera with the state, the blue and red amounts, the red
                line slope, the ROI line and the road center (blue dot).
        """
        image = frame.copy()
        height = image.shape[0]
        roi_top = int(height * ROI_FRACTION)
        road_x, mask = self.find_road_center(frame)
        cv2.line(image, (0, roi_top), (image.shape[1], roi_top), (0, 255, 255), 1)
        if road_x is not None:
            cv2.circle(image, (int(road_x), (roi_top + height) // 2), 10, (255, 0, 0), -1)
        slope = self.red_line_slope(frame)
        slope_text = 'none' if slope is None else f'{slope:.3f}'
        since_cross = 'n/a' if self.crosswalk_exit_time is None else f'{self.now() - self.crosswalk_exit_time:.1f} s'
        lines = [
            f'{self.state}  ({self.time_in_state():.1f} s)   since crossing: {since_cross} (look at {BOARD2_DELAY})',
            f'blue: {self.blue_fraction(frame):.3f} (stop at {BLUE_FRACTION})',
            f'red: {self.red_fraction(frame):.3f} (stop at {RED_FRACTION})',
            f'red slope: {slope_text} (square below {ALIGN_TOLERANCE})',
            f'motion: {self.motion:.4f} (moving above {MOTION_FRACTION})  seen ped: {self.saw_pedestrian}',
        ]
        for i, text in enumerate(lines):
            cv2.putText(image, text, (10, 30 + 30 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('camera', image)
        #cv2.imshow('road mask', mask)
        cv2.waitKey(1)


def main(args=None):
    """!
    @brief Starts the node and keeps it running until Ctrl+C.
    """
    rclpy.init(args=args)
    mcn = MyControllerNode()
    try:
        rclpy.spin(mcn)
    except KeyboardInterrupt:
        print("Shutting down")
    finally:
        mcn.stop()
        cv2.destroyAllWindows()
        mcn.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()