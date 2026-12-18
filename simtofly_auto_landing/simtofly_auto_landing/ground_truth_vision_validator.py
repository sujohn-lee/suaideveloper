#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener, TransformException


def q_multiply(q1, q2):
    """Quaternion multiplication. Quaternion format: (x, y, z, w)."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    return (
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    )


def q_rotate(q, v):
    """Rotate vector v using quaternion q."""
    qv = (v[0], v[1], v[2], 0.0)
    qc = (-q[0], -q[1], -q[2], q[3])

    result = q_multiply(q_multiply(q, qv), qc)
    return result[:3]


def compose_transform(t1, q1, t2, q2):
    """Compose T_parent_child = T_parent_intermediate * T_intermediate_child."""
    rotated = q_rotate(q1, t2)

    translation = (
        t1[0] + rotated[0],
        t1[1] + rotated[1],
        t1[2] + rotated[2]
    )

    rotation = q_multiply(q1, q2)

    return translation, rotation


def transform_to_tuple(transform):
    t = transform.translation
    q = transform.rotation

    return (
        (t.x, t.y, t.z),
        (q.x, q.y, q.z, q.w)
    )


class GroundTruthVisionValidator(Node):

    def __init__(self):
        super().__init__('ground_truth_vision_validator')

        # Gazebo Pose_V -> TFMessage ordering observed in this SIMTOFLY world.
        self.declare_parameter('drone_pose_index', 0)
        self.declare_parameter('base_link_pose_index', 3)

        # ArUco visual plane center in Gazebo world coordinates.
        self.declare_parameter('pad_x', 0.0)
        self.declare_parameter('pad_y', 0.0)
        self.declare_parameter('pad_z', 0.031)

        self.declare_parameter('output_rate', 2.0)

        self.drone_index = int(
            self.get_parameter('drone_pose_index').value
        )
        self.base_index = int(
            self.get_parameter('base_link_pose_index').value
        )

        self.pad_position = (
            float(self.get_parameter('pad_x').value),
            float(self.get_parameter('pad_y').value),
            float(self.get_parameter('pad_z').value)
        )

        self.gazebo_transforms = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        self.gazebo_sub = self.create_subscription(
            TFMessage,
            '/gazebo_ground_truth/tf',
            self.gazebo_callback,
            10
        )

        rate = float(self.get_parameter('output_rate').value)
        self.timer = self.create_timer(1.0 / max(rate, 0.1), self.validate)

        self.get_logger().info(
            'Ground Truth vs ArUco Vision Validator started.'
        )
        self.get_logger().info(
            'Ground-truth source: /gazebo_ground_truth/tf'
        )
        self.get_logger().info(
            f'Drone pose index: {self.drone_index}'
        )
        self.get_logger().info(
            f'Aircraft base_link pose index: {self.base_index}'
        )
        self.get_logger().info(
            f'Expected ArUco visual center: {self.pad_position}'
        )
        self.get_logger().warn(
            'Transform indices are based on the observed Gazebo message '
            'ordering. Verify them before trusting the error measurements.'
        )

    def gazebo_callback(self, msg):
        self.gazebo_transforms = msg.transforms

    def validate(self):

        if self.gazebo_transforms is None:
            self.get_logger().warn(
                'Waiting for Gazebo ground-truth transforms...',
                throttle_duration_sec=5.0
            )
            return

        required_index = max(self.drone_index, self.base_index)

        if len(self.gazebo_transforms) <= required_index:
            self.get_logger().error(
                f'Not enough Gazebo transforms: received '
                f'{len(self.gazebo_transforms)}, required index '
                f'{required_index}.'
            )
            return

        try:
            # ---------------------------------------------------------
            # 1. Gazebo world -> drone model
            # ---------------------------------------------------------

            drone_gt = self.gazebo_transforms[self.drone_index].transform
            drone_t, drone_q = transform_to_tuple(drone_gt)

            # ---------------------------------------------------------
            # 2. Drone model -> aircraft base_link
            # ---------------------------------------------------------

            base_gt = self.gazebo_transforms[self.base_index].transform
            base_t, base_q = transform_to_tuple(base_gt)

            # ---------------------------------------------------------
            # 3. TF2: aircraft base_link -> camera_optical_frame
            # ---------------------------------------------------------

            base_camera_tf = self.tf_buffer.lookup_transform(
                'base_link',
                'camera_optical_frame',
                Time()
            )

            base_camera_t, base_camera_q = transform_to_tuple(
                base_camera_tf.transform
            )

            # ---------------------------------------------------------
            # 4. TF2: camera_optical_frame -> aruco_marker_1
            # ---------------------------------------------------------

            camera_marker_tf = self.tf_buffer.lookup_transform(
                'camera_optical_frame',
                'aruco_marker_1',
                Time()
            )

            camera_marker_t, camera_marker_q = transform_to_tuple(
                camera_marker_tf.transform
            )

            # ---------------------------------------------------------
            # 5. Compose all transformations
            #
            # T_world_marker =
            # T_world_drone *
            # T_drone_base *
            # T_base_camera *
            # T_camera_marker
            # ---------------------------------------------------------

            world_base_t, world_base_q = compose_transform(
                drone_t, drone_q,
                base_t, base_q
            )

            world_camera_t, world_camera_q = compose_transform(
                world_base_t, world_base_q,
                base_camera_t, base_camera_q
            )

            world_marker_t, world_marker_q = compose_transform(
                world_camera_t, world_camera_q,
                camera_marker_t, camera_marker_q
            )

            # ---------------------------------------------------------
            # 6. Compare vision marker position against Gazebo pad
            # ---------------------------------------------------------

            error_x = world_marker_t[0] - self.pad_position[0]
            error_y = world_marker_t[1] - self.pad_position[1]
            error_z = world_marker_t[2] - self.pad_position[2]

            error_distance = math.sqrt(
                error_x**2 + error_y**2 + error_z**2
            )

            drone_height = drone_t[2]

            output = f"""
========== GAZEBO vs ARUCO VALIDATION ==========
[GAZEBO DRONE MODEL]
X: {drone_t[0]: .4f} m
Y: {drone_t[1]: .4f} m
Z: {drone_t[2]: .4f} m

[GAZEBO AIRCRAFT BASE LINK LOCAL POSITION]
X: {base_t[0]: .4f} m
Y: {base_t[1]: .4f} m
Z: {base_t[2]: .4f} m

[CAMERA -> ARUCO MARKER]
X: {camera_marker_t[0]: .4f} m
Y: {camera_marker_t[1]: .4f} m
Z: {camera_marker_t[2]: .4f} m

[TRANSFORMED ARUCO WORLD POSITION]
X: {world_marker_t[0]: .4f} m
Y: {world_marker_t[1]: .4f} m
Z: {world_marker_t[2]: .4f} m

[EXPECTED GAZEBO ARUCO VISUAL CENTER]
X: {self.pad_position[0]: .4f} m
Y: {self.pad_position[1]: .4f} m
Z: {self.pad_position[2]: .4f} m

[POSITION ERROR: VISION - GAZEBO]
Error X: {error_x: .4f} m
Error Y: {error_y: .4f} m
Error Z: {error_z: .4f} m

TOTAL POSITION ERROR: {error_distance:.4f} m
DRONE MODEL HEIGHT: {drone_height:.4f} m
================================================
"""

            self.get_logger().info(output)

        except TransformException as exc:
            self.get_logger().warn(
                f'Waiting for required TF transforms: {exc}',
                throttle_duration_sec=5.0
            )
        except Exception as exc:
            self.get_logger().error(
                f'Validation error: {type(exc).__name__}: {exc}'
            )


def main(args=None):
    rclpy.init(args=args)

    node = GroundTruthVisionValidator()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
