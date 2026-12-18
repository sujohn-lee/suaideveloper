#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

from tf2_ros import Buffer, TransformListener, TransformException


class LandingTargetTransformer(Node):

    def __init__(self):
        super().__init__('landing_target_transformer')

        self.declare_parameter('target_frame', 'base_link')
        self.declare_parameter('marker_frame', 'aruco_marker_1')
        self.declare_parameter('update_rate', 20.0)

        self.target_frame = self.get_parameter(
            'target_frame'
        ).value

        self.marker_frame = self.get_parameter(
            'marker_frame'
        ).value

        update_rate = float(
            self.get_parameter('update_rate').value
        )

        if update_rate <= 0.0:
            raise ValueError('update_rate must be greater than zero')

        # TF2 listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        # Publishers
        self.target_pub = self.create_publisher(
            PoseStamped,
            '/simtofly_auto_landing/target_pose',
            10
        )

        self.status_pub = self.create_publisher(
            String,
            '/simtofly_auto_landing/target_status',
            10
        )

        # Periodic transformation
        self.timer = self.create_timer(
            1.0 / update_rate,
            self.transform_target
        )

        self.get_logger().info(
            'Landing Target Transformer started'
        )

        self.get_logger().info(
            f'Target frame: {self.target_frame}'
        )

        self.get_logger().info(
            f'Marker frame: {self.marker_frame}'
        )

    def publish_status(self, message):
        status = String()
        status.data = message
        self.status_pub.publish(status)

    def transform_target(self):

        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame,
                self.marker_frame,
                Time()
            )

            target = PoseStamped()

            # The resulting pose is expressed in target_frame.
            target.header = transform.header

            target.pose.position.x = (
                transform.transform.translation.x
            )

            target.pose.position.y = (
                transform.transform.translation.y
            )

            target.pose.position.z = (
                transform.transform.translation.z
            )

            target.pose.orientation = (
                transform.transform.rotation
            )

            self.target_pub.publish(target)

            self.publish_status(
                f'TARGET_VISIBLE: {self.marker_frame} -> '
                f'{self.target_frame}'
            )

        except TransformException as error:
            self.publish_status(
                f'WAITING_FOR_TF: {error}'
            )

        except Exception as error:
            self.get_logger().error(
                f'Target transformation error: {error}'
            )


def main(args=None):
    rclpy.init(args=args)

    node = LandingTargetTransformer()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
