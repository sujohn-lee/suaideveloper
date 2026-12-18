
import json

import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String

from .pose_filter import PoseFilter

import os
from datetime import datetime
from pathlib import Path

from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from tf_transformations import quaternion_from_matrix

class ArucoDetectorNode(Node):

    def __init__(self):
        super().__init__("simtofly_auto_landing")

        self.declare_parameter(
            "image_topic",
            "/world/iris_runway/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image"
        )

        self.declare_parameter(
            "camera_info_topic",
            "/world/iris_runway/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/camera_info"
        )

        self.declare_parameter(
            "dictionary_id",
            cv2.aruco.DICT_4X4_50
        )




        self.marker_size = 0.50
        self.camera_matrix = None
        self.dist_coeffs = None

        # Stage 3A: 3D pose filtering
        self.pose_filter = PoseFilter(alpha=0.35)
        self.filtered_marker_ids = set()

        image_topic = self.get_parameter("image_topic").value
        camera_info_topic = self.get_parameter("camera_info_topic").value
        dictionary_id = self.get_parameter("dictionary_id").value

        # ArUco detector
        self.dictionary = cv2.aruco.getPredefinedDictionary(
            int(dictionary_id)
        )

        self.parameters = cv2.aruco.DetectorParameters()

        if hasattr(cv2.aruco, "ArucoDetector"):
            self.detector = cv2.aruco.ArucoDetector(
                self.dictionary,
                self.parameters
            )
        else:
            self.detector = None

        # Publishers
        self.image_pub = self.create_publisher(
            Image,
            "/simtofly_auto_landing/annotated",
            qos_profile_sensor_data
        )

        self.detection_pub = self.create_publisher(
            String,
            "/simtofly_auto_landing/detections",
            10
        )

        # Camera image subscriber
        self.image_sub = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            qos_profile_sensor_data
        )

        # Camera calibration subscriber
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            camera_info_topic,
            self.camera_info_callback,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            "SIMTOFLY ArUco 3D detector started"
        )

        self.get_logger().info(
            f"Camera image: {image_topic}"
        )

        self.get_logger().info(
            f"Camera info: {camera_info_topic}"
        )


        # Detection data logging
        self.declare_parameter(
            "log_directory",
            "~/SIMTOFLY/logs/aruco"
        )

        self.log_directory = Path(
            os.path.expanduser(
                self.get_parameter("log_directory").value
            )
        )

        self.log_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        # Generate a unique filename for each run
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.log_file_path = (
            self.log_directory /
            f"aruco_detections_{timestamp}.jsonl"
        )

        self.log_file = open(
            self.log_file_path,
            "a",
            buffering=1
        )

        self.get_logger().info(
            f"ArUco detection logging enabled: {self.log_file_path}"
        )

        # TF2 broadcaster
        self.tf_broadcaster = TransformBroadcaster(self)

        # Camera optical frame
        self.camera_optical_frame = "camera_optical_frame"

        self.get_logger().info(
            "SIMTOFLY TF2 broadcaster initialized"
        )

    def broadcast_marker_tf(self, marker_id, rvec, tvec, stamp):

        # Convert Rodrigues rotation vector to rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rvec)

        # Construct homogeneous transformation matrix
        transform_matrix = np.eye(4)

        transform_matrix[:3, :3] = rotation_matrix

        # Convert rotation matrix to quaternion
        quaternion = quaternion_from_matrix(transform_matrix)

        # Create TransformStamped message
        transform = TransformStamped()

        transform.header.stamp = stamp

        transform.header.frame_id = self.camera_optical_frame

        transform.child_frame_id = f"aruco_marker_{marker_id}"

        # Translation
        transform.transform.translation.x = float(tvec[0][0])
        transform.transform.translation.y = float(tvec[1][0])
        transform.transform.translation.z = float(tvec[2][0])

        # Rotation
        transform.transform.rotation.x = float(quaternion[0])
        transform.transform.rotation.y = float(quaternion[1])
        transform.transform.rotation.z = float(quaternion[2])
        transform.transform.rotation.w = float(quaternion[3])

        # Publish TF
        self.tf_broadcaster.sendTransform(transform)

    def save_detection_data(self, msg, detections):
        try:

            record = {
                "timestamp": datetime.now().isoformat(),

                "ros_timestamp": {
                    "sec": msg.header.stamp.sec,
                    "nanosec": msg.header.stamp.nanosec
                },

                "frame_id": msg.header.frame_id,

                "image": {
                    "width": msg.width,
                    "height": msg.height
                },

                "detections": detections
            }

            self.log_file.write(
                json.dumps(record) + "\n"
            )

            self.log_file.flush()

        except Exception as error:

            self.get_logger().error(
                f"Failed to save detection data: {error}"
            )

    def camera_info_callback(self, msg):

        self.camera_matrix = np.array(
            msg.k,
            dtype=np.float64
        ).reshape(3, 3)

        self.dist_coeffs = np.array(
            msg.d,
            dtype=np.float64
        ).reshape(-1, 1)

        self.get_logger().info(
            f"Camera calibration received: "
            f"{msg.width}x{msg.height}",
            throttle_duration_sec=5.0
        )

    def image_to_bgr(self, msg):

        encoding = msg.encoding.lower()

        formats = {
            "bgr8": (3, "bgr"),
            "rgb8": (3, "rgb"),
            "bgra8": (4, "bgra"),
            "rgba8": (4, "rgba"),
            "mono8": (1, "mono"),
        }

        if encoding not in formats:
            raise ValueError(
                f"Unsupported image encoding: {encoding}"
            )

        channels, image_format = formats[encoding]

        raw = np.frombuffer(msg.data, dtype=np.uint8)

        image = raw.reshape(msg.height, msg.step)
        image = image[:, :msg.width * channels]

        if channels == 1:
            image = image.reshape(msg.height, msg.width)
            return cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR
            )

        image = image.reshape(
            msg.height,
            msg.width,
            channels
        )

        if image_format == "bgr":
            return image.copy()

        if image_format == "rgb":
            return cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

        if image_format == "bgra":
            return cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2BGR
            )

        if image_format == "rgba":
            return cv2.cvtColor(
                image,
                cv2.COLOR_RGBA2BGR
            )

    def image_callback(self, msg):

        try:

            frame = self.image_to_bgr(msg)

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            if self.detector is not None:
                corners, ids, rejected = (
                    self.detector.detectMarkers(gray)
                )
            else:
                corners, ids, rejected = (
                    cv2.aruco.detectMarkers(
                        gray,
                        self.dictionary,
                        parameters=self.parameters
                    )
                )

            detections = []
            current_valid_marker_ids = set()

            if ids is not None:

                cv2.aruco.drawDetectedMarkers(
                    frame,
                    corners,
                    ids
                )

                for i, marker_id in enumerate(ids.flatten()):

                    points = corners[i][0]

                    center_x = float(
                        np.mean(points[:, 0])
                    )

                    center_y = float(
                        np.mean(points[:, 1])
                    )

                    detection = {
                        "id": int(marker_id),
                        "center": {
                            "x": center_x,
                            "y": center_y
                        },
                        "corners": points.tolist()
                    }

                    # 3D position estimation
                    if (
                        self.camera_matrix is not None
                        and self.dist_coeffs is not None
                    ):

                        half_size = self.marker_size / 2.0

                        object_points = np.array([
                            [-half_size, half_size, 0.0],
                            [half_size, half_size, 0.0],
                            [half_size, -half_size, 0.0],
                            [-half_size, -half_size, 0.0]
                        ], dtype=np.float64)

                        image_points = points.astype(
                            np.float64
                        )

                        success, rvec, tvec = cv2.solvePnP(
                            object_points,
                            image_points,
                            self.camera_matrix,
                            self.dist_coeffs,
                            flags=cv2.SOLVEPNP_IPPE_SQUARE
                        )

                        if success:

                            x = float(tvec[0][0])
                            y = float(tvec[1][0])
                            z = float(tvec[2][0])

                         
                            
                            detection["position_camera"] = {
                                "x": x,
                                "y": y,
                                "z": z,
                                "unit": "meters",
                                "frame": "camera_optical_frame"
                            }

                            # Stage 3A: filter the 3D position
                            raw_position = (x, y, z)
                            filtered_position = self.pose_filter.update(
                                int(marker_id), raw_position
                            )

                            if filtered_position is not None:
                                current_valid_marker_ids.add(
                                    int(marker_id)
                                )

                                detection["position_camera_filtered"] = {
                                    "x": filtered_position[0],
                                    "y": filtered_position[1],
                                    "z": filtered_position[2],
                                    "unit": "meters",
                                    "frame": "camera_optical_frame"
                                }
                                
                                # Broadcast FILTERED translation
                                filtered_tvec = np.array(
                                    [
                                        [filtered_position[0]],
                                        [filtered_position[1]],
                                        [filtered_position[2]]
                                    ],
                                    dtype=np.float64
                                )

                                self.broadcast_marker_tf(
                                    int(marker_id),
                                    rvec,
                                    filtered_tvec,
                                    msg.header.stamp
                                )

                            detection["rotation_vector"] = (
                                rvec.flatten().tolist()
                            )

                            cv2.drawFrameAxes(
                                frame,
                                self.camera_matrix,
                                self.dist_coeffs,
                                rvec,
                                tvec,
                                self.marker_size * 0.5
                            )




                            self.get_logger().info(
                                f"ARUCO 3D | ID: {int(marker_id)} | "
                                f"X: {x:.3f} m | "
                                f"Y: {y:.3f} m | "
                                f"Z: {z:.3f} m",
                                throttle_duration_sec=1.0
                            )

                    detections.append(detection)

                    cv2.putText(
                        frame,
                        f"ArUco ID: {marker_id}",
                        (int(center_x), int(center_y) - 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

            # Reset filter history for markers without a valid
            # 3D measurement in the current image frame.
            lost_marker_ids = (
                self.filtered_marker_ids - current_valid_marker_ids
            )

            for lost_id in lost_marker_ids:
                self.pose_filter.reset(lost_id)

            self.filtered_marker_ids = current_valid_marker_ids.copy()

            # Publish detection information
            detection_msg = String()
            detection_msg.data = json.dumps(detections)
            self.detection_pub.publish(detection_msg)

            # Print detection results in terminal
            if detections:
                
                self.save_detection_data(msg, detections) # Save detection results to JSONL

                for detection in detections:

                    marker_id = detection["id"]

                    center_x = detection["center"]["x"]
                    center_y = detection["center"]["y"]

                    self.get_logger().info(
                        f"\n========== ARUCO DETECTION ==========\n"
                        f"Marker ID : {marker_id}\n"
                        f"Center    : ({center_x:.1f}, {center_y:.1f})"
                    )

                    # 1. Raw 3D position
                    if "position_camera" in detection:

                        pos = detection["position_camera"]

                        self.get_logger().info(
                            f"[RAW 3D POSITION]\n"
                            f"X={pos['x']:.3f} m | "
                            f"Y={pos['y']:.3f} m | "
                            f"Z={pos['z']:.3f} m"
                        )

                    # 2. Filtered 3D position
                    if "position_camera_filtered" in detection:

                        filtered = detection["position_camera_filtered"]

                        self.get_logger().info(
                            f"[FILTERED 3D POSITION]\n"
                            f"X={filtered['x']:.3f} m | "
                            f"Y={filtered['y']:.3f} m | "
                            f"Z={filtered['z']:.3f} m"
                        )

                    self.get_logger().info(
                        "===================================="
                    )


                    
            # Publish annotated image
            output = Image()
            output.header = msg.header
            output.height = frame.shape[0]
            output.width = frame.shape[1]
            output.encoding = "bgr8"
            output.is_bigendian = 0
            output.step = frame.shape[1] * 3
            output.data = frame.tobytes()

            self.image_pub.publish(output)

        except Exception as error:

            self.get_logger().error(
                f"ArUco detection error: {error}"
            )


def main(args=None):

    rclpy.init(args=args)

    node = ArucoDetectorNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        node.get_logger().info(
            "Stopping ArUco detector..."
        )

    finally:

        if hasattr(node, "log_file"):
            node.log_file.flush()
            node.log_file.close()

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
