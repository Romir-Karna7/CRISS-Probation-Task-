#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from aruco_msgs.msg import MarkerArray  # for aruco detection message type 
from geometry_msgs.msg import PoseStamped # as tf2 do transform pose requires geometry msg type 
from nav2_msgs.action import NavigateToPose #nav2 being the action server - contains the goal message type

from tf2_ros import Buffer, TransformListener
import tf2_geometry_msgs

NAV_STANDOFF = 0.5 # declaring how far before the marker to stop 


class ArucoNavigation(Node):
    def __init__(self):
        super().__init__('aruco_navigation')

        self.declare_parameter('max_attempts_per_marker', 3)
        self.max_attempts_per_marker = self.get_parameter(
            'max_attempts_per_marker'
        ).value

        self.tf_buffer = Buffer()  # to store transforms of last 10 seconds 
        self.tf_listener = TransformListener(self.tf_buffer, self) # start listening to transforms immediately

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose') #setting up the action client 

        self.subscription = self.create_subscription(
            MarkerArray, '/aruco/detected_markers', self.aruco_callback, 10) # subscribing to aruco detection topic

        self.known_marker_goals: dict[int, PoseStamped] = {} # dictionary storing id and pose of aruco markers detected

        self.visited_ids: set[int] = set() # list of visited ids so as to not go back to them (set instead of list to prevent duplicates) 
        self.skipped_ids: set[int] = set() # list of skippted ids 
        self.attempt_counts: dict[int, int] = {} # to store id, attempt no

        self.is_navigating = False # in order to track if navigating is going on or not, to decide when to look for markers
        self.current_target_id = None
        self.last_target_id = float('inf') # large no so that anything is smaller to it

        self.get_logger().info(
            f"Aruco Navigation ready. Max attempts per marker before skip: "
            f"{self.max_attempts_per_marker}. Waiting to detect markers..."
        )

    def aruco_callback(self, msg):
        for m in msg.markers:
            self.update_known_marker(m) # adding marker to detected markers

        if self.is_navigating: # if navigating - prevent navigation to another marker
            return

        self.try_navigate_to_next_marker()

    def update_known_marker(self, m):
        try: #added to avoid error when TF2 math or network fails, which was happening when the robot was moving and the transform from base_camera to map was not available for a short time
            transform = self.tf_buffer.lookup_transform(
                'map',
                m.header.frame_id,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=1.5)
            ) # Transform from camera to map (WAIT up to 1.5 seconds for it to exist)
        except Exception as e:
            self.get_logger().warn(f"TF failed while storing marker {m.id}: {e}")
            return

        raw_pose = PoseStamped()
        raw_pose.header = m.header
        raw_pose.pose = m.pose.pose

        standoff = NAV_STANDOFF
        if raw_pose.pose.position.z > (standoff + 0.2): # if marker is further away then 0.7 then stop at 0.5 m from it, z is straight in front, x  is left right and y is up down
            raw_pose.pose.position.z -= standoff
        else:
            raw_pose.pose.position.z = max(0.0, raw_pose.pose.position.z - 0.4) # if marker is closer than 0.7 m , stop at 0.4 from it

        global_pose = tf2_geometry_msgs.do_transform_pose(raw_pose.pose, transform) # calculates transform of aruco marker wrt map

        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.pose.position = global_pose.position
        goal.pose.orientation.x = 0.0 # setting orientation to make it stay in whatever direction it was facing early (no rotation)
        goal.pose.orientation.y = 0.0
        goal.pose.orientation.z = 0.0
        goal.pose.orientation.w = 1.0

        self.known_marker_goals[m.id] = goal # adding to known marker goals dictionary pose to the detected id

    def try_navigate_to_next_marker(self):
        candidates = [
            m for m in self.known_marker_goals
            if m < self.last_target_id
            and m not in self.visited_ids
            and m not in self.skipped_ids
        ]  # filter out visited markers  + with ids lower than already visited ids
        if not candidates:
            return 

        target_id = max(candidates)  # strictly descending: next lower ID 
        self.current_target_id = target_id
        self.attempt_counts[target_id] = self.attempt_counts.get(target_id, 0) + 1 #increasing numberof attempts to the target marker
        attempt_no = self.attempt_counts[target_id]

        self.get_logger().info(
            f"Targeting marker {target_id} "
            f"(attempt {attempt_no}/{self.max_attempts_per_marker})."
        )

        self.is_navigating = True
        self.send_goal(target_id)

    def send_goal(self, target_id):
        goal_pose = self.known_marker_goals.get(target_id) # get pose for target id
        if goal_pose is None:
            self.get_logger().error(f"No stored pose for marker {target_id}; aborting.")  
            self.is_navigating = False
            return

        if not self.nav_client.server_is_ready():
            self.get_logger().warn("Nav2 Action Server not ready! Aborting goal.") # needed to add this check as nav2 sometimes didnt start due to errors (when we were changing its parameter files)
            self.is_navigating = False
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose = goal_pose.pose

        self.send_goal_future = self.nav_client.send_goal_async(goal_msg)
        self.send_goal_future.add_done_callback(self.goal_response_callback) 

    def goal_response_callback(self, future):
        goal_handle = future.result() # the result recieved from nav2 action server
        if not goal_handle.accepted:
            self.get_logger().error(f'Nav2 rejected the goal for marker {self.current_target_id}!') 
            self.handle_goal_failure() # if rejected 
            return

        self.get_logger().info('Nav2 accepted the goal, driving towards it')
        self.get_result_future = goal_handle.get_result_async() # wait for result 
        self.get_result_future.add_done_callback(self.get_result_callback) # when done driving 

    def get_result_callback(self, future):
        status = future.result().status
        target_id = self.current_target_id

        if status == GoalStatus.STATUS_SUCCEEDED: 
            self.get_logger().info(f"Reached marker {target_id}.")
            self.visited_ids.add(target_id) # if suceeded add to visited ids
            self.last_target_id = target_id
            self.attempt_counts.pop(target_id, None)
            self.is_navigating = False
            self.current_target_id = None
        else:
            self.get_logger().warn(
                f"Failed to reach marker {target_id} (Nav2 status={status})."
            )
            self.handle_goal_failure()

    def handle_goal_failure(self):
        target_id = self.current_target_id
        attempts = self.attempt_counts.get(target_id, 0)

        if attempts >= self.max_attempts_per_marker:
            self.get_logger().warn(
                f"Marker {target_id} unreachable after {attempts} attempts; "
                f"skipping permanently and moving to next lower marker."
            )
            self.skipped_ids.add(target_id) # if attempts are greater than 3 (which we kept at max attempts) add to skipped ids
            self.attempt_counts.pop(target_id, None)
        else: # try again if not reached max attempts
            self.get_logger().warn(
                f"Will retry marker {target_id} "
                f"({attempts}/{self.max_attempts_per_marker} attempts used)."
            )

        self.is_navigating = False
        self.current_target_id = None


def main(args=None):
    rclpy.init(args=args)
    node = ArucoNavigation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
