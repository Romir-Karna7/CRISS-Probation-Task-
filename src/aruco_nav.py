#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus
from aruco_msgs.msg import MarkerArray
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose

from tf2_ros import Buffer, TransformListener
import tf2_geometry_msgs

NAV_STANDOFF_M = 1.0


class ArucoNavigation(Node):
    def __init__(self):
        super().__init__('aruco_navigation')

        self.declare_parameter('max_attempts_per_marker', 3)
        self.max_attempts_per_marker = self.get_parameter(
            'max_attempts_per_marker'
        ).value

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        self.subscription = self.create_subscription(
            MarkerArray, '/aruco/detected_markers', self.aruco_callback, 10)

        self.known_marker_goals: dict[int, PoseStamped] = {}

        self.visited_ids: set[int] = set()
        self.skipped_ids: set[int] = set()
        self.attempt_counts: dict[int, int] = {}

        self.is_navigating = False
        self.current_target_id = None
        self.last_target_id = float('inf')

        self.get_logger().info(
            f"Aruco Navigation ready. Max attempts per marker before skip: "
            f"{self.max_attempts_per_marker}. Waiting to detect markers..."
        )

    def aruco_callback(self, msg):
        for m in msg.markers:
            self._update_known_marker(m)

        if self.is_navigating:
            return

        self._try_navigate_to_next_marker()

    def _update_known_marker(self, m):
        try:
            transform = self.tf_buffer.lookup_transform(
                'map',
                m.header.frame_id,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=1.5)
            )
        except Exception as e:
            self.get_logger().warn(f"TF failed while storing marker {m.id}: {e}")
            return

        raw_pose = PoseStamped()
        raw_pose.header = m.header
        raw_pose.pose = m.pose.pose

        standoff = NAV_STANDOFF_M
        if raw_pose.pose.position.z > (standoff + 0.2):
            raw_pose.pose.position.z -= standoff
        else:
            raw_pose.pose.position.z = max(0.0, raw_pose.pose.position.z - 0.4)

        global_pose = tf2_geometry_msgs.do_transform_pose(raw_pose.pose, transform)

        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.pose.position = global_pose.position
        goal.pose.orientation.x = 0.0
        goal.pose.orientation.y = 0.0
        goal.pose.orientation.z = 0.0
        goal.pose.orientation.w = 1.0

        self.known_marker_goals[m.id] = goal

    def _try_navigate_to_next_marker(self):
        candidates = [
            mid for mid in self.known_marker_goals
            if mid < self.last_target_id
            and mid not in self.visited_ids
            and mid not in self.skipped_ids
        ]
        if not candidates:
            return 

        target_id = max(candidates)  # strictly descending: next lower ID
        self.current_target_id = target_id
        self.attempt_counts[target_id] = self.attempt_counts.get(target_id, 0) + 1
        attempt_no = self.attempt_counts[target_id]

        self.get_logger().info(
            f"Targeting marker {target_id} "
            f"(attempt {attempt_no}/{self.max_attempts_per_marker})."
        )

        self.is_navigating = True
        self.send_goal(target_id)

    def send_goal(self, target_id):
        goal_pose = self.known_marker_goals.get(target_id)
        if goal_pose is None:
            self.get_logger().error(f"No stored pose for marker {target_id}; aborting.")
            self.is_navigating = False
            return

        if not self.nav_client.server_is_ready():
            self.get_logger().warn("Nav2 Action Server not ready! Aborting goal.")
            self.is_navigating = False
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose = goal_pose.pose

        self.send_goal_future = self.nav_client.send_goal_async(goal_msg)
        self.send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error(f'Nav2 rejected the goal for marker {self.current_target_id}!')
            self._handle_goal_failure()
            return

        self.get_logger().info('Nav2 accepted the goal, driving towards it')
        self.get_result_future = goal_handle.get_result_async()
        self.get_result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        status = future.result().status
        target_id = self.current_target_id

        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info(f"Reached marker {target_id}.")
            self.visited_ids.add(target_id)
            self.last_target_id = target_id
            self.attempt_counts.pop(target_id, None)
            self.is_navigating = False
            self.current_target_id = None
        else:
            self.get_logger().warn(
                f"Failed to reach marker {target_id} (Nav2 status={status})."
            )
            self._handle_goal_failure()

    def _handle_goal_failure(self):
        target_id = self.current_target_id
        attempts = self.attempt_counts.get(target_id, 0)

        if attempts >= self.max_attempts_per_marker:
            self.get_logger().warn(
                f"Marker {target_id} unreachable after {attempts} attempts; "
                f"skipping permanently and moving to next lower marker."
            )
            self.skipped_ids.add(target_id)
            self.attempt_counts.pop(target_id, None)
        else:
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