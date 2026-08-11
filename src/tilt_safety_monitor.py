#!/usr/bin/env python3
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Imu
from geometry_msgs.msg import Twist
from action_msgs.srv import CancelGoal
from action_msgs.msg import GoalInfo


class TiltSafetyMonitor(Node):
    def __init__(self):
        super().__init__('tilt_safety_monitor')

        self.declare_parameter('imu_topic', '/imu/data')
        self.declare_parameter('cmd_vel_in_topic', 'cmd_vel_unsafe')
        self.declare_parameter('cmd_vel_out_topic', 'cmd_vel')
        self.declare_parameter('tilt_trip_deg', 10.0)
        self.declare_parameter('tilt_release_deg', 5.0)
        self.declare_parameter('trip_sustain_sec', 0.3)
        self.declare_parameter('release_sustain_sec', 1.0)
        self.declare_parameter('estop_publish_rate_hz', 20.0)
        self.declare_parameter('nav_action_names', ['navigate_to_pose', 'navigate_through_poses'])

        self.tilt_trip = self.get_parameter('tilt_trip_deg').value
        self.tilt_release = self.get_parameter('tilt_release_deg').value
        self.trip_sustain = self.get_parameter('trip_sustain_sec').value
        self.release_sustain = self.get_parameter('release_sustain_sec').value

        self.tripped = False
        self._above_since = None
        self._below_since = None
        self._current_tilt_deg = 0.0

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                          history=HistoryPolicy.KEEP_LAST)

        self.imu_sub = self.create_subscription(
            Imu, self.get_parameter('imu_topic').value, self.imu_cb, qos)

        self.cmd_in_sub = self.create_subscription(
            Twist, self.get_parameter('cmd_vel_in_topic').value, self.cmd_relay_cb, 10)

        self.cmd_out_pub = self.create_publisher(
            Twist, self.get_parameter('cmd_vel_out_topic').value, 10)

        rate = self.get_parameter('estop_publish_rate_hz').value
        self.estop_timer = self.create_timer(1.0 / rate, self.estop_publish_cb)

        # Cancel-goal service clients -- generic cancel (empty GoalInfo cancels all
        # active goals on that action server) rather than tracking goal handles.
        self._cancel_clients = {}
        for action_name in self.get_parameter('nav_action_names').value:
            self._cancel_clients[action_name] = self.create_client(
                CancelGoal, f'/{action_name}/_action/cancel_goal')

        self.get_logger().info(
            f'Tilt safety monitor up. Trip={self.tilt_trip} deg, '
            f'release={self.tilt_release} deg, sustain={self.trip_sustain}s')

    def imu_cb(self, msg: Imu):
        q = msg.orientation
        roll, pitch = self._quat_to_roll_pitch(q.x, q.y, q.z, q.w)
        tilt_deg = max(abs(math.degrees(roll)), abs(math.degrees(pitch)))
        self._current_tilt_deg = tilt_deg
        now = time.monotonic()

        if not self.tripped:
            if tilt_deg >= self.tilt_trip:
                self._above_since = self._above_since or now
                if now - self._above_since >= self.trip_sustain:
                    self._trip(tilt_deg)
            else:
                self._above_since = None
        else:
            if tilt_deg <= self.tilt_release:
                self._below_since = self._below_since or now
                if now - self._below_since >= self.release_sustain:
                    self._release()
            else:
                self._below_since = None

    def _trip(self, tilt_deg):
        self.tripped = True
        self.get_logger().warn(
            f'TILT SAFETY TRIPPED: {tilt_deg:.1f} deg >= {self.tilt_trip} deg. '
            f'Forcing stop and cancelling active nav goals.')
        for name, client in self._cancel_clients.items():
            if not client.service_is_ready():
                self.get_logger().warn(f'Cancel service for {name} not available yet.')
                continue
            req = CancelGoal.Request()
            req.goal_info = GoalInfo()  # empty -> cancel all goals on this server
            client.call_async(req)

    def _release(self):
        self.tripped = False
        self.get_logger().info(
            f'Tilt safety released: tilt back under {self.tilt_release} deg. '
            f'Resuming normal cmd_vel passthrough. Goal was already cancelled -- '
            f'send a new one to resume navigation.')

    def cmd_relay_cb(self, msg: Twist):
        if not self.tripped:
            self.cmd_out_pub.publish(msg)
        # while tripped, incoming commands are dropped -- estop_publish_cb owns the output

    def estop_publish_cb(self):
        if self.tripped:
            self.cmd_out_pub.publish(Twist())  # all-zero

    @staticmethod
    def _quat_to_roll_pitch(x, y, z, w):
        # standard quaternion -> roll/pitch (ignore yaw, not needed for tilt)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2 * (w * y - z * x)
        sinp = max(-1.0, min(1.0, sinp))
        pitch = math.asin(sinp)
        return roll, pitch


def main():
    rclpy.init()
    node = TiltSafetyMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
