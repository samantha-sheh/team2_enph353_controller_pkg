#!/usr/bin/env python3

import rclpy
import time
import cv2
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge, CvBridgeError
from std_msgs.msg import String

class MyControllerNode(Node):
    def __init__(self):
        super().__init__(node_name='my_controller_node')
        self.bridge = CvBridge()

        # Publishers
        self.vel_pub = self.create_publisher(msg_type=Twist, topic='/cmd_vel', qos_profile=1)
        self.score_pub = self.create_publisher(msg_type=String, topic='/score_tracker', qos_profile=1)

        # Subcriptions
        self.image_sub = self.create_subscription(Image, '/camera/image_raw', self.callback, 1)

        # Wait before sending messages
        time.sleep(1.0)
        self.score_pub.publish(String(data='TeamName,password,0,NA'))

        # Move forward and stop
        time.sleep(0.2)
        self.move = Twist()
        self.move.linear.x = 0.5
        self.move.angular.z = 0.0
        self.vel_pub.publish(msg=self.move)
        time.sleep(2.0)

        self.vel_pub.publish(Twist())
        time.sleep(0.2)
        self.score_pub.publish(String(data='TeamName,password,-1,NA'))

    def callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(str(e))
            return

def main(args=None):
    rclpy.init(args=args)
    mcn = MyControllerNode()
    try:
        rclpy.spin(mcn)
    except KeyboardInterrupt:
        print("Shutting down")
        pass
    finally:
        cv2.destroyAllWindows()
        mcn.destroy_node()
        rclpy.shutdown()

if __name__== '__main__':
    main()