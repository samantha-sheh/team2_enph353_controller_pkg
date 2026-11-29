#!/usr/bin/env python3
"""!
@file my_controller.py
@brief Drives the robot along the road with a PD controller.

The robot steers toward the center of the gray road. When it sees enough
blue (a clue board) it stops to read the clue and sends it to the score
tracker. At the loop it aims a bit left of the road center so it takes the
left branch.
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
ROI_FRACTION = 0.80            # Only look at the bottom 20% of the image
ROAD_LOWER = (0, 0, 50)        # HSV range for the gray road    TUNE
ROAD_UPPER = (180, 40, 130)
KP = 1.9                       # TUNE
KD = 0.55                      # TUNE
SPEED = 0.75                   # m/s    TUNE

# Loop TODO this doesn't really work well fixxxxx
LOOP_ENTRY_TIME = 24.0         # Seconds after start when we reach the loop    TUNE
LEFT_BIAS = 150                # Pixels left of the road center to aim for    TUNE
LEFT_TURN_TIME = 6.0           # How long to keep the left bias    TUNE

# Clue boards
BLUE_LOWER = (110, 150, 50)    # HSV range for the blue board border    TUNE
BLUE_UPPER = (130, 255, 255)
BLUE_FRACTION = 0.02           # Fraction of the image that must be blue    TUNE
CLUE_READ_TIME = 5.0           # How long to stop at a board (s)    TUNE
CLUE_COOLDOWN = 5.0            # Ignore blue this long after reading a board (s)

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

        self.vel_pub = self.create_publisher(msg_type=Twist, topic='/cmd_vel', qos_profile=1)
        self.score_pub = self.create_publisher(msg_type=String, topic='/score_tracker', qos_profile=1)
        self.image_sub = self.create_subscription(Image, '/camera/image_raw', self.callback, 1)

        # States: WAITING, DRIVE, TURN_LEFT, READ_CLUE, DONE
        self.state = 'WAITING'
        self.state_start_time = 0.0
        self.round_start_time = 0.0
        self.loop_done = False

        # PD memory
        self.last_error = 0.0
        self.last_time = None

        # Clue memory
        self.clue_id = 0
        self.last_clue_time = -100.0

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
            elif not self.loop_done and self.at_loop_entry():
                self.change_state('TURN_LEFT')
            else:
                self.follow_road(frame, bias=0)

        elif self.state == 'TURN_LEFT':
            self.follow_road(frame, bias=LEFT_BIAS)
            if self.time_in_state() > LEFT_TURN_TIME:
                self.loop_done = True
                self.change_state('DRIVE')

        elif self.state == 'READ_CLUE':
            self.stop()
            if self.time_in_state() > CLUE_READ_TIME:
                clue = self.read_clue(frame)
                if clue is not None:
                    self.send_clue(clue)
                self.last_clue_time = self.now()
                self.change_state('DRIVE')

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

    def follow_road(self, frame, bias):
        """!
        @brief Steers toward the road center using a PD controller.
        @param frame BGR image.
        @param bias Pixels to aim left of the road center (0 = drive down the middle).
        """
        road_x, mask = self.find_road_center(frame)

        if road_x is None:
            self.get_logger().warn('No road found, keeping last command')
            return

        target_x = road_x - bias
        self.show_debug(frame, mask, road_x, target_x)

        # Positive error = target is left of the image center = turn left
        image_center = frame.shape[1] / 2
        error = (image_center - target_x) / image_center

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

    def at_loop_entry(self):
        """!
        @brief Checks whether the robot has reached the loop.
        @return True once LOOP_ENTRY_TIME seconds have passed since the start.
        @todo Replace with something the camera sees (e.g. a landmark).
        """
        return self.now() - self.round_start_time > LOOP_ENTRY_TIME

    # ========================================================
    # Clue boards
    # ========================================================

    def sees_clue_board(self, frame):
        """!
        @brief Checks whether enough blue is in view to be a clue board.
        @param frame BGR image.
        @return True if a board is close enough to read.
        """
        if self.now() - self.last_clue_time < CLUE_COOLDOWN:
            return False

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER)
        blue_fraction = np.count_nonzero(mask) / mask.size
        return blue_fraction > BLUE_FRACTION

    def read_clue(self, frame):
        """!
        @brief Reads the clue text off the board in the image.
        @param frame BGR image with a clue board in view.
        @return The clue as a string (e.g. 'SIZE 0003'), or None if it can't be read.
        @todo 1. Find the board (largest blue contour) and crop it.
              2. Straighten it with a perspective transform.
              3. Cut out each character.
              4. Classify each character with your CNN.
        """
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

    def show_debug(self, frame, mask, road_x, target_x):
        """!
        @brief Shows the camera with the road center (blue) and target (green),
               plus the road mask (white = road).
        """
        image = frame.copy()
        height = image.shape[0]
        roi_top = int(height * ROI_FRACTION)
        y = (roi_top + height) // 2

        cv2.line(image, (0, roi_top), (image.shape[1], roi_top), (0, 255, 255), 1)
        cv2.circle(image, (int(road_x), y), 10, (255, 0, 0), -1)
        cv2.circle(image, (int(target_x), y), 10, (0, 255, 0), -1)
        cv2.putText(image, self.state, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        cv2.imshow('camera', image)
        cv2.imshow('road mask', mask)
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