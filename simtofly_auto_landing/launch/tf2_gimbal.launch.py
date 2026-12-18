from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    package_share = Path(
        get_package_share_directory("simtofly_auto_landing")
    )

    urdf_file = package_share / "urdf" / "simtofly_gimbal.urdf"
    robot_description = urdf_file.read_text()

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="simtofly_robot_state_publisher",
        output="screen",
        parameters=[{
            "robot_description": robot_description,
            "use_sim_time": True,
        }],
    )

    return LaunchDescription([
        robot_state_publisher,
    ])
