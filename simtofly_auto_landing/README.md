# tower_yolo
ROS 2 Humble real-time transmission tower detection using TIC `tic_small.pt`.

- Default camera topic: Gazebo gimbal camera image topic in the SITL workspace.
- Default detected class: `Tower` (the model also has `Insulator` and `Conductors`).
- Annotated image: `/tower_yolo/annotated`
- JSON detections: `/tower_yolo/detections`

Run with:
```bash
source /opt/ros/humble/setup.bash
source ~/gz_ws/install/setup.bash
source ~/ros2-ardupilot-sitl-hardware/install/setup.bash
ros2 launch tower_yolo tower_detector.launch.py
```
Set `publish_all_classes:=true` to publish all three TIC classes.
