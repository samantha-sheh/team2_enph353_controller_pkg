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
from controller_pkg.clue_reader import ClueReader
from controller_pkg.respawn import respawn

# ===========================================================================================
# TEMPORARY TEST SWITCH
#   True  = skip the course: at the start, respawn to the pink line and go straight to clue board 7 and the mountain
#   False = normal full run from the start (this is the original behavior)
# ===========================================================================================
TEST_START_AT_BOARD7 = False

# Clue Reader Variables
MODEL_PATH = '//home/fizzer/2026_competition_ws/src/controller_pkg/controller_pkg/conv_model.tflite'     
CLUE_SETTLE_TIME = 0.5  # Wait time before reading clue

# Score tracker
TEAM_NAME = 'TeamName'
PASSWORD = 'password'
START_TIMER_MSG = String(data=f'{TEAM_NAME},{PASSWORD},0,NA')
END_TIMER_MSG = String(data=f'{TEAM_NAME},{PASSWORD},-1,NA')

# Road following
ROI_FRAC = 0.70                # Fraction of the image (from the top) that is cut off before looking for road
ROAD_LOWER = (0, 0, 50)        # HSV
ROAD_UPPER = (180, 40, 130)
KP = 3.20
KD = 0.55
SPEED = 0.65                   # m/s

# Clue boards
BLUE_LOWER = (110, 150, 50)    # HSV
BLUE_UPPER = (130, 255, 255)
BLUE_FRAC = 0.016              # Fraction of the whole image
CLUE_READ_TIME = 2.0           # s
CLUE_COOLDOWN = 5.0            # Ignore blue this long after reading a board (s)

# Red line before the crosswalk
RED_LOWER = (0, 150, 100)      # HSV
RED_UPPER = (10, 255, 255)
RED_FRAC = 0.100               # Fraction of the ROI only
ALIGN_KP = 13.0
ALIGN_TOLERANCE = 0.005        # Red line slope that counts as level

# Pedestrian and crossing
MOTION_FRAC = 0.001            # Fraction of the image that must change to count as movement
QUIET_TIME = 0.3               # Must be still this long after movement before we go (s)
CROSS_SPEED = 1.2              # m/s
CROSS_TIME = 2.0               # s

# Second clue board
BOARD2_DELAY = 4.2             # Seconds of PD after crossing before we look right
LOOK_TURN_SPEED = 0.4          # rad/s
BOARD2_LOOK_TIME = 2.2         # Right turn to face board 2 (s)

# Fork and truck
FORK_AFTER_BOARD = 3           # Count of boards read when we reach the one right before the fork
TRUCK_MOTION_FRAC = 0.01       # Higher than MOTION_FRAC so the truck far away doesn't count
TRUCK_QUIET_TIME = 0.5         # s
TRUCK_TIMEOUT = 16.0           # Just over one 15 s lap
FORK_APPROACH_TURN_SPEED = 1.0 # rad/s  
FORK_APPROACH_TURN_TIME = 0.3  # Right turn before driving forward (s)
FORK_APPROACH_TURN_BACK_TIME = 0.4   # Left turn after driving forward, before waiting for the truck (s)
FORK_FORWARD_SPEED = 0.65      # m/s
FORK_APPROACH_TIME = 3.4       # Driving straight before waiting for the truck (s)
FORK_TURN_SPEED = 1.0          # rad/s
FORK_TURN_TIME = 0.90

# Loop exit
EXIT_DELAY = 13.5              # Seconds of PD after the fork turn before we turn left out of the loop
EXIT_TURN_TIME = 0.75          # ~45 deg left turn at FORK_TURN_SPEED

# Fourth clue board
BOARD4_DELAY = 4.5             # Seconds of PD after the exit turn before we look right
BOARD4_LOOK_TIME = 2.20        # Right turn to face board 4 (s)

# Pink line before the grass
PINK_LOWER = (140, 100, 100)   # HSV
PINK_UPPER = (170, 255, 255)
PINK_FRAC = 0.120              # Fraction of the ROI only
PINK_FORWARD_SPEED = 1.00      # m/s
PINK_FORWARD_TURN_SPEED = -0.04
PINK_FORWARD_TIME = 6.5        # s
PINK_TURN_SPEED = 2.0          # rad/s
PINK_TURN_TIME = 1.90          # rad

# Lake path
LAKE_TURN_SPEED = 1.0          # rad/s
LAKE_TURN1_TIME = 0.96         # Right turn toward the start of the path (s), about 55 deg
LAKE_FORWARD_SPEED = 0.65      # m/s
LAKE_FORWARD_TIME = 3.8        # Drive toward the start of the path (s)
LAKE_TURN2_TIME = 0.96         # Second right turn to face along the path (s), about 35 deg
LAKE_ROI_FRAC = 0.90           # Fraction of the image (from the top) that is cut off before looking for the lake path
GRASS_LOWER = (15, 60, 90)     # HSV, green/brown path
GRASS_UPPER = (45, 255, 255)
LAKE_KP = 4.0
LAKE_KD = 0.0
LAKE_SPEED = 0.65              # m/s
LAKE_FOLLOW_TIME = 10.5        # PD along the lake path before turning to face the sign (s)
LAKE_LOOK_TURN_SPEED = 0.4     # rad/s
LAKE_LOOK_TIME = 1.2           # Right turn to get the whole sign in view (s)

# Leaving the lake board: (forward speed in m/s, turn rate in rad/s, duration in s). Positive turn rate = left.
LAKE_EXIT_MOVES = [
    (1.0, 0.0, 1.0),           # Forward a bit
    (0.0, 1.0, 0.9),           # Turn left
]

# Pink line before the off road portion
TUNNEL_PINK_FRAC = 0.05        # Fraction of the ROI only. Lower than PINK_FRAC because this line is short
TUNNEL_APPROACH_SPEED = 0.65   # m/s

# Run to the tunnel from the pink line
TUNNEL_MOVES = [
    (0.0, 1.0, 1.62),          # Turn left 90 deg
    (2.0, 0.0, 3.2),           # Forward into tunnel
]

# Clue board 7, read from the pink line before the mountain
BOARD7_TURN_SPEED = 1.0        # rad/s
BOARD7_TURN_TIME = 0.85        # Turn to face board 7 and back again, about 45 deg (s)
BOARD7_TURN_BACK_TIME = 0.77

MOUNTAIN_MOVES = [
    (1.0, 0.0, 9.46),      # West 1
    (0.0, 1.0, 1.60),      # Left 90 deg, now facing south
    (1.0, 0.0, 7.00),      # South down the west side, about 1 m, level with the board
    (0.0, 1.0, 1.60),      # Left 90 deg
    (1.0, 0.0, 4.80),
    (0.0, 1.0, 1.58),      # Left 90 deg
    (1.0, 0.0, 4.72),
    (0.0, 1.0, 1.58),      # Left 90 deg
    (1.0, 0.0, 1.10),
]

# Timing
ROUND_LENGTH = 235.0           # End before the 240 s round is over

# CLUE IDS
clues = {"SIZE": 1, "VICTIM": 2, "CRIME" : 3, "TIME" : 4, "PLACE" : 5, "MOTIVE": 6, "WEAPON": 7, "BANDIT": 8}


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
        self.crosswalk_done = False
        self.last_gray = None
        self.motion = 0.0
        self.saw_pedestrian = False
        self.last_motion_time = 0.0 

        # Second board memory
        self.crosswalk_exit_time = None
        self.board2_done = False
        self.look_time = 0.0
        self.look_duration = 0.0

        # Fork memory
        self.boards_read = 0
        self.saw_truck = False

        # Loop exit memory
        self.loop_start_time = None
        self.exit_done = False
        self.exit_turn_end_time = None

        # Fourth board memory
        self.board4_done = False

        # Pink line memory
        self.pink_done = False

        # Lake memory
        self.lake_started = False

        # Board 7 memory
        self.board7_started = False

        # Mountain memory
        self.mountain_done = False

        # Load the model
        self.reader = ClueReader(MODEL_PATH)

        # Start the round after a while so the publishers have time to connect
        self.start_timer = self.create_timer(3.0, self.start_round)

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
        if TEST_START_AT_BOARD7:
            self.do_respawn("line_3")
            self.stop()
            self.board7_started = True
            self.change_state('BOARD7_LOOK')
        else:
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

    def end_round(self):
        """!
        @brief Stops the robot, sends the end-timer message and finishes.
        """
        self.stop()
        self.score_pub.publish(END_TIMER_MSG)
        self.change_state('DONE')

    def run_moves(self, moves):
        """!
        @brief Drives a list of timed moves one after another, using the time in the current state.
        @param moves List of (forward speed, turn rate, duration) tuples.
        @return True once every move is finished (nothing is published then), otherwise False.
        """
        t = self.time_in_state()
        for speed, turn, duration in moves:
            if t < duration:                            # We are in this move
                twist = Twist()
                twist.linear.x = speed
                twist.angular.z = turn
                self.vel_pub.publish(twist)
                return False
            t -= duration                               # Already finished this move, look at the next one
        return True

    def do_respawn(self, name="line_1"):
        ok = respawn(name)
        self.get_logger().info(f"respawn {name}: {ok}")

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
            self.end_round()
            return

        if self.state == 'DRIVE':
            if self.sees_clue_board(frame):
                self.stop()
                self.change_state('READ_CLUE')
            elif not self.crosswalk_done and self.red_fraction(frame) > RED_FRAC:
                self.stop()
                self.change_state('SQUARE_UP')
            elif not self.pink_done and self.pink_fraction(frame) > PINK_FRAC:
                self.stop()
                self.pink_done = True
                self.change_state('PINK_FORWARD')
            elif self.time_to_look_for_board2():
                self.stop()
                self.board2_done = True
                self.look_duration = BOARD2_LOOK_TIME
                self.change_state('LOOK_RIGHT')
            elif self.time_to_exit_loop():
                self.stop()
                self.exit_done = True
                self.change_state('EXIT_TURN')
            elif self.time_to_look_for_board4():
                self.stop()
                self.board4_done = True
                self.look_duration = BOARD4_LOOK_TIME
                self.change_state('LOOK_RIGHT')
            else:
                self.follow_road(frame)
 
        elif self.state == 'READ_CLUE':
            self.stop()
            if self.time_in_state() > CLUE_READ_TIME:
                clue = self.read_clue(frame)
                if clue is not None:
                    self.send_clue(clue)
                else:
                    found = self.reader.find_board_quad(frame, 0.0)     # Board of any size
                    area = 'no full board in view' if found is None else f'board found, area {found[1]:.3f}, but no characters read'
                    self.get_logger().warn(f'Clue read failed (board {self.boards_read + 1}): {area}')
                self.last_clue_time = self.now()
                self.boards_read += 1
                if self.look_time > 0:
                    self.change_state('TURN_BACK')      # We turned to find this board
                elif self.mountain_done:
                    self.end_round()                    # This was the last board
                elif self.board7_started:
                    self.change_state('BOARD7_TURN_BACK')   # This was board 7, now turn back and start the mountain
                elif self.boards_read == FORK_AFTER_BOARD:
                    self.change_state('FORK_APPROACH')  # This board is right before the fork
                elif self.lake_started:
                    self.change_state('LAKE_EXIT')      # This was the lake board, now head for the pink line before the tunnel
                elif self.pink_done:
                    self.lake_started = True
                    self.change_state('LAKE_SWERVE')    # This was the board after the pink line, now head for the lake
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
            if self.time_in_state() > self.look_duration:
                self.look_time = self.time_in_state()
                self.stop()
                self.change_state('READ_CLUE')

        elif self.state == 'TURN_BACK':
            twist = Twist()
            twist.angular.z = LOOK_TURN_SPEED       # positive = turn left, in place
            self.vel_pub.publish(twist)
            if self.time_in_state() > self.look_time:
                self.look_time = 0.0
                self.stop()
                self.change_state('DRIVE')

        elif self.state == 'FORK_APPROACH':
            t = self.time_in_state()
            twist = Twist()
            if t < FORK_APPROACH_TURN_TIME:
                twist.angular.z = -FORK_APPROACH_TURN_SPEED     # negative = turn right, in place
            elif t < FORK_APPROACH_TURN_TIME + FORK_APPROACH_TIME:
                twist.linear.x = FORK_FORWARD_SPEED
            elif t < FORK_APPROACH_TURN_TIME + FORK_APPROACH_TIME + FORK_APPROACH_TURN_BACK_TIME:
                twist.angular.z = FORK_APPROACH_TURN_SPEED      # positive = turn left, in place
            else:
                self.last_gray = None                           # forget old frames from before we moved
                self.change_state('WAIT_FOR_TRUCK')             # twist stays zero, so the robot stops
            self.vel_pub.publish(twist)

        elif self.state == 'WAIT_FOR_TRUCK':
            self.stop()
            if self.truck_just_passed(frame) or self.time_in_state() > TRUCK_TIMEOUT:
                self.change_state('FORK_TURN')

        elif self.state == 'FORK_TURN':
            twist = Twist()
            twist.angular.z = FORK_TURN_SPEED       # positive = turn left, in place
            self.vel_pub.publish(twist)
            if self.time_in_state() > FORK_TURN_TIME:
                self.stop()
                self.loop_start_time = self.now()
                self.change_state('DRIVE')

        elif self.state == 'EXIT_TURN':
            twist = Twist()
            twist.angular.z = FORK_TURN_SPEED       # positive = turn left, in place
            self.vel_pub.publish(twist)
            if self.time_in_state() > EXIT_TURN_TIME:
                self.stop()
                self.exit_turn_end_time = self.now()
                self.change_state('DRIVE')

        elif self.state == 'PINK_FORWARD':
            twist = Twist()
            twist.linear.x = PINK_FORWARD_SPEED     # Straight ahead
            twist.angular.z = PINK_FORWARD_TURN_SPEED  # Slightly right
            self.vel_pub.publish(twist)
            if self.time_in_state() > PINK_FORWARD_TIME:
                self.stop()
                self.change_state('PINK_TURN')

        elif self.state == 'PINK_TURN':
            twist = Twist()
            twist.angular.z = PINK_TURN_SPEED       # positive = turn left, in place
            self.vel_pub.publish(twist)
            if self.time_in_state() > PINK_TURN_TIME:
                self.stop()
                self.change_state('READ_CLUE')

        elif self.state == 'LAKE_SWERVE':
            t = self.time_in_state()
            twist = Twist()
            if t < LAKE_TURN1_TIME:
                twist.angular.z = -LAKE_TURN_SPEED      # negative = turn right, in place
            elif t < LAKE_TURN1_TIME + LAKE_FORWARD_TIME:
                twist.linear.x = LAKE_FORWARD_SPEED
            elif t < LAKE_TURN1_TIME + LAKE_FORWARD_TIME + LAKE_TURN2_TIME:
                twist.angular.z = -LAKE_TURN_SPEED      # negative = turn right, in place
            else:
                self.change_state('LAKE_FOLLOW')        # twist stays zero for this one frame
            self.vel_pub.publish(twist)

        elif self.state == 'LAKE_FOLLOW':
            if self.time_in_state() > LAKE_FOLLOW_TIME:
                self.stop()
                self.change_state('LAKE_LOOK')
            else:
                self.follow_lake(frame)

        elif self.state == 'LAKE_LOOK':
            twist = Twist()
            twist.angular.z = -LAKE_LOOK_TURN_SPEED     # negative = turn right, in place
            self.vel_pub.publish(twist)
            if self.time_in_state() > LAKE_LOOK_TIME:
                self.stop()
                self.change_state('READ_CLUE')          # lake_started is set, so the tunnel run follows this read

        elif self.state == 'LAKE_EXIT':
            if self.run_moves(LAKE_EXIT_MOVES):
                self.change_state('TUNNEL_APPROACH')

        elif self.state == 'TUNNEL_APPROACH':
            if self.pink_fraction(frame) > TUNNEL_PINK_FRAC:
                self.stop()
                self.change_state('TUNNEL_SQUARE_UP')
            else:
                twist = Twist()
                twist.linear.x = TUNNEL_APPROACH_SPEED  # Straight ahead until we see the pink line
                self.vel_pub.publish(twist)

        elif self.state == 'TUNNEL_SQUARE_UP':
            if self.square_up_to_pink(frame):
                self.stop()
                self.change_state('TUNNEL_RUN')

        elif self.state == 'TUNNEL_RUN':
            if self.run_moves(TUNNEL_MOVES):
                self.do_respawn("line_3")
                self.stop()                             # Don't keep the last move's speed after the respawn
                self.board7_started = True
                self.change_state('BOARD7_LOOK')

        elif self.state == 'BOARD7_LOOK':
            twist = Twist()
            twist.angular.z = BOARD7_TURN_SPEED         # positive = turn left, in place
            self.vel_pub.publish(twist)
            if self.time_in_state() > BOARD7_TURN_TIME:
                self.stop()
                self.change_state('READ_CLUE')

        elif self.state == 'BOARD7_TURN_BACK':
            twist = Twist()
            twist.angular.z = -BOARD7_TURN_SPEED        # negative = turn right, in place
            self.vel_pub.publish(twist)
            if self.time_in_state() > BOARD7_TURN_BACK_TIME:
                self.stop()
                self.change_state('MOUNTAIN_RUN')

        elif self.state == 'MOUNTAIN_RUN':
            if self.run_moves(MOUNTAIN_MOVES):
                self.stop()
                self.mountain_done = True
                self.change_state('READ_CLUE')          # Read the last board, then the round ends
        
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
        roi = frame[int(height * ROI_FRAC):, :]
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
    # Lake path
    # ========================================================

    def find_grass_center(self, frame):
        """!
        @brief Finds the x position of the center of the grass path.
        @param frame BGR image.
        @return (center_x, mask). center_x is None if no grass is visible.
        """
        height = frame.shape[0]
        roi = frame[int(height * LAKE_ROI_FRAC):, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, GRASS_LOWER, GRASS_UPPER)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))   # remove specks

        M = cv2.moments(mask)
        if M['m00'] == 0:
            return None, mask
        center_x = M['m10'] / M['m00']
        return center_x, mask

    def follow_lake(self, frame):
        """!
        @brief Steers toward the grass center using a PD controller, same as follow_road
               but with the lake gains and speed. The lakes on both sides of the path
               keep the grass center in the middle of the image when we are centered.
        @param frame BGR image.
        """
        grass_x, mask = self.find_grass_center(frame)

        if grass_x is None:
            self.get_logger().warn('No grass found, keeping last command')
            return

        # Positive error = grass is left of the image center = turn left
        image_center = frame.shape[1] / 2
        error = (image_center - grass_x) / image_center

        now = self.now()
        dt = now - self.last_time if self.last_time is not None else 0.0
        self.last_time = now

        p_term = LAKE_KP * error
        d_term = LAKE_KD * (error - self.last_error) / dt if dt > 0 else 0.0
        self.last_error = error

        twist = Twist()
        twist.linear.x = LAKE_SPEED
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
        roi = frame[int(height * ROI_FRAC):, :]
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
    # Pink line
    # ========================================================

    def pink_mask(self, frame):
        """!
        @brief Finds the pink line in the bottom of the image.
        @param frame BGR image.
        @return Black/white mask of the ROI (white = pink).
        """
        height = frame.shape[0]
        roi = frame[int(height * ROI_FRAC):, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, PINK_LOWER, PINK_UPPER)

    def pink_fraction(self, frame):
        """!
        @brief Measures how much of the ROI is pink.
        @param frame BGR image.
        @return Fraction of ROI pixels that are pink (0 to 1).
        """
        mask = self.pink_mask(frame)
        return np.count_nonzero(mask) / mask.size

    def pink_line_slope(self, frame):
        """!
        @brief Measures how tilted the pink line looks, same as red_line_slope.
        @param frame BGR image.
        @return Slope of the line (0 = level). None if there isn't enough pink to tell.
        """
        ys, xs = np.nonzero(self.pink_mask(frame))
        if len(xs) < 50:
            return None

        slope, b = np.polyfit(xs, ys, 1)
        return slope

    def square_up_to_pink(self, frame):
        """!
        @brief Turns in place so the robot faces straight across the pink line.
        @param frame BGR image.
        @return True once the line is level (or can't be seen).
        """
        slope = self.pink_line_slope(frame)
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
 
        if self.motion > MOTION_FRAC:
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
    # Fork and truck
    # ========================================================

    def truck_just_passed(self, frame):
        """!
        @brief Decides when the truck has just gone past in front of us. Same idea
               as the pedestrian, but with a bigger motion threshold so the truck
               far away on the other side of the loop doesn't count.
        @param frame BGR image.
        @return True once we've seen big movement and then TRUCK_QUIET_TIME of stillness.
        """
        self.motion = self.measure_motion(frame)

        if self.motion > TRUCK_MOTION_FRAC:
            self.saw_truck = True
            self.last_motion_time = self.now()
            return False

        still_for = self.now() - self.last_motion_time
        return self.saw_truck and still_for > TRUCK_QUIET_TIME

    # ========================================================
    # Loop exit
    # ========================================================

    def time_to_exit_loop(self):
        """!
        @brief Checks whether we've driven long enough on the loop to be at the exit.
        @return True once EXIT_DELAY seconds have passed since the fork turn (only once).
        """
        if self.exit_done or self.loop_start_time is None:
            return False
        return self.now() - self.loop_start_time > EXIT_DELAY

    # ========================================================
    # Fourth clue board
    # ========================================================

    def time_to_look_for_board4(self):
        """!
        @brief Checks whether we've driven long enough after the exit turn to be
               next to the fourth clue board.
        @return True once BOARD4_DELAY seconds have passed since the exit turn
                (only once).
        """
        if self.board4_done or self.exit_turn_end_time is None:
            return False
        return self.now() - self.exit_turn_end_time > BOARD4_DELAY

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
        return self.blue_fraction(frame) > BLUE_FRAC

    def read_clue(self, frame):
        """!
        @brief Reads the clue text off the board in the image.
        @param frame BGR image with a clue board in view.
        @return (top, bottom) as two strings, e.g. ('SIZE', '10'), or None if it can't be read.
        """
        return self.reader.read(frame)
 
    def send_clue(self, clue):
        """!
        @brief Sends a clue to the score tracker. Only the bottom line (the value) is sent.
        @param clue (top, bottom) text of the board.
        """
        top, bottom = clue
        if top in clues:
            self.clue_id += 1
            msg = String(data=f'{TEAM_NAME},{PASSWORD},{clues[top]},{bottom}')
            self.score_pub.publish(msg)
            self.get_logger().info(f'Sent clue {clues[top]}: {bottom} (top read: {top})')

    # ========================================================
    # Debug window
    # ========================================================

    def show_debug(self, frame):
        """!
        @brief Shows the camera with the state, the blue and red amounts, the red
               line slope, the ROI line and the road center (blue dot). In LAKE_FOLLOW the
               ROI line and the blue dot are for the grass path instead.
        """
        image = frame.copy()
        height = image.shape[0]
        if self.state == 'LAKE_FOLLOW':
            roi_top = int(height * LAKE_ROI_FRAC)
            center_x, mask = self.find_grass_center(frame)
        else:
            roi_top = int(height * ROI_FRAC)
            center_x, mask = self.find_road_center(frame)
 
        cv2.line(image, (0, roi_top), (image.shape[1], roi_top), (0, 255, 255), 1)
        if center_x is not None:
            cv2.circle(image, (int(center_x), (roi_top + height) // 2), 10, (255, 0, 0), -1)
 
        slope = self.red_line_slope(frame)
        slope_text = 'none' if slope is None else f'{slope:.3f}'
 
        since_cross = 'n/a' if self.crosswalk_exit_time is None else f'{self.now() - self.crosswalk_exit_time:.1f} s'
        on_loop = 'n/a' if self.loop_start_time is None else f'{self.now() - self.loop_start_time:.1f} s'
        since_exit = 'n/a' if self.exit_turn_end_time is None else f'{self.now() - self.exit_turn_end_time:.1f} s'
        lines = [
            f'{self.state}  ({self.time_in_state():.1f} s)   since crossing: {since_cross} (look at {BOARD2_DELAY})',
            f'blue: {self.blue_fraction(frame):.3f} (stop at {BLUE_FRAC})',
            f'pink: {self.pink_fraction(frame):.3f} (stop at {TUNNEL_PINK_FRAC if self.lake_started else PINK_FRAC})',
            #f'red: {self.red_fraction(frame):.3f} (stop at {RED_FRAC})',
            #f'red slope: {slope_text} (square below {ALIGN_TOLERANCE})',
            #f'motion: {self.motion:.4f} (ped above {MOTION_FRAC}, truck above {TRUCK_MOTION_FRAC})',
            f'seen ped: {self.saw_pedestrian}  seen truck: {self.saw_truck}',
            f'boards read: {self.boards_read}',
            #f'on loop: {on_loop} (exit at {EXIT_DELAY})',
            #f'since exit turn: {since_exit} (look at {BOARD4_DELAY})',
        ]
        for i, text in enumerate(lines):
            cv2.putText(image, text, (10, 30 + 30 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
 
        cv2.imshow('camera', image)
        #cv2.imshow('mask', mask)               # road mask, or the grass mask in LAKE_FOLLOW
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