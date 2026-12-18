#!/usr/bin/env python3

import copy

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import JointState


class JointStateMerger(Node):

    def __init__(self):
        super().__init__('joint_state_merger')

        self.outer_topic = (
            '/world/iris_runway/model/iris_with_gimbal/joint_state'
        )

        self.gimbal_topic = (
            '/world/iris_runway/model/iris_with_gimbal/model/gimbal/joint_state'
        )

        self.qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.latest_outer = None
        self.latest_gimbal = None

        self.joints = {}

        # ros2 topic echo /joint_states
        self.publisher = self.create_publisher(
            JointState,
            '/joint_states',
            self.qos
        )

        self.outer_subscriber = self.create_subscription(
            JointState,
            self.outer_topic,
            self.outer_callback,
            self.qos
        )

        self.gimbal_subscriber = self.create_subscription(
            JointState,
            self.gimbal_topic,
            self.gimbal_callback,
            self.qos
        )

        self.joint_order = [
            'gimbal_joint',
            'yaw_joint',
            'roll_joint',
            'pitch_joint'
        ]

        self.get_logger().info('Joint State Merger started.')
        self.get_logger().info(f'Outer input: {self.outer_topic}')
        self.get_logger().info(f'Gimbal input: {self.gimbal_topic}')
        self.get_logger().info('Output: /joint_states')

    def update_joint_data(self, msg):
        for i, name in enumerate(msg.name):
            if i >= len(msg.position):
                self.get_logger().warning(
                    f'No position value received for joint: {name}'
                )
                continue

            velocity = (
                msg.velocity[i]
                if i < len(msg.velocity)
                else None
            )

            effort = (
                msg.effort[i]
                if i < len(msg.effort)
                else None
            )

            self.joints[name] = {
                'position': msg.position[i],
                'velocity': velocity,
                'effort': effort
            }

    def outer_callback(self, msg):
        self.latest_outer = msg
        self.update_joint_data(msg)
        self.publish_merged_state()

    def gimbal_callback(self, msg):
        self.latest_gimbal = msg
        self.update_joint_data(msg)
        self.publish_merged_state()

    def publish_merged_state(self):

        # Wait until both Gazebo sources have published.
        if self.latest_outer is None or self.latest_gimbal is None:
            return

        # Require all four actual joint positions.
        if not all(name in self.joints for name in self.joint_order):
            return

        output = JointState()

        # Use the newer of the two simulation timestamps.
        outer_stamp = self.latest_outer.header.stamp
        gimbal_stamp = self.latest_gimbal.header.stamp

        outer_time = (
            outer_stamp.sec * 1_000_000_000
            + outer_stamp.nanosec
        )

        gimbal_time = (
            gimbal_stamp.sec * 1_000_000_000
            + gimbal_stamp.nanosec
        )

        if outer_time >= gimbal_time:
            output.header.stamp = copy.deepcopy(outer_stamp)
        else:
            output.header.stamp = copy.deepcopy(gimbal_stamp)

        output.name = self.joint_order

        output.position = [
            self.joints[name]['position']
            for name in self.joint_order
        ]

        # Publish velocity only when all four values are available.
        if all(
            self.joints[name]['velocity'] is not None
            for name in self.joint_order
        ):
            output.velocity = [
                self.joints[name]['velocity']
                for name in self.joint_order
            ]

        # Publish effort only when all four values are available.
        if all(
            self.joints[name]['effort'] is not None
            for name in self.joint_order
        ):
            output.effort = [
                self.joints[name]['effort']
                for name in self.joint_order
            ]

        #robot_state_publisher가 통합된 Joint State를 받아서 TF를 계산합니다.
        self.publisher.publish(output)


def main(args=None):
    rclpy.init(args=args)

    node = JointStateMerger()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
