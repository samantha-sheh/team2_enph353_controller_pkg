import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from std_msgs.msg import String
#if we want to use openCV
import cv2
from cv_bridge import CvBridge, CvBridgeError

TEAM_ID = 'Team2'      
PASSWORD = 'team2'     

DRIVE_SPEED = 0.3     

class Controller(Node):
    def __init__(self):
        super().__init__(
            'controller',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        
        self.bridge = CvBridge()

        #subscribe to camera topic
        self.image_sub = self.create_subscription(Image, '/camera/image_raw',
                                                  self.callback, 1)

        #publishers
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.score_pub = self.create_publisher(String, '/score_tracker', 1)

        #set state to WAIT first, so that we give ROS and Gazebo some time to start before moving the robot
        self.state = 'WAIT'
        #Don't know if the clock has started at first, so set it to None at first
        self.time_state = None
        #execute the self.tick method every 0.1 seconds - makes sure we don't overwrite things in the queue?
        self.create_timer(0.1, self.tick)  

    #Every time the camera publishes a new image, this callback function is called
    def callback(self, msg):
        pass

    #returns the current time in seconds (not ns). This is sim time, becayse we did 'use_sim_tine'.
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # we know that to start/stop the time, we have to publish a message on the /score_tracker topic
    # with the format str('TeamName,password,ID,NA')
    def send_score(self, clue_id, value):
        msg = String()
        msg.data = f'{TEAM_ID},{PASSWORD},{clue_id},{value}'
        self.score_pub.publish(msg)
        self.get_logger().info(f'Sent: {msg.data}')

    def drive(self, v, w=0.0):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.cmd_vel_pub.publish(cmd)

    def set_state(self, s):
        self.state = s
        self.time_state = self.now()

    def tick(self):
        t = self.now()
        if t == 0.0:          # /clock has not arrived yet
            return
        if self.time_state is None:
            self.time_state = t

        elapsed = t - self.time_state

        if self.state == 'WAIT':
            if elapsed >= 1.0:
                #After waiting for ROS and Gazebo to start up, we can start the timer
                self.send_score(0, 'NA')     
                self.set_state('DRIVE')

        elif self.state == 'DRIVE':
            self.drive(DRIVE_SPEED)
            #to drive for one meter, we drive for 1/DRIVE_SPEED seconds. Add a factor of 2 in case?
            if elapsed >= 2*(1/DRIVE_SPEED):
                self.set_state('STOP')

        elif self.state == 'STOP':
            self.drive(0.0)
            if elapsed >= 1.0:                # let the robot settle
                self.send_score(-1, 'NA')     
                self.set_state('DONE')

        elif self.state == 'DONE':
            self.drive(0.0)


def main(args=None):
    rclpy.init(args=args)
    ctrl = Controller()
    try:
        rclpy.spin(ctrl)
    except KeyboardInterrupt:
        print("Shutting down")
        pass
    finally:
        cv2.destroyAllWindows()
        ctrl.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()