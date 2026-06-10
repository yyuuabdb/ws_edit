#!/bin/bash
COMMON="source ~/.bashrc && source /opt/ros/humble/setup.bash && cd ~/ros2_ws && source ./install/local_setup.bash"
MODEL_PATH="/home/laptop_jhp/ros2_ws/parking_best.pt"

echo "=== 시스템 권한 획득 및 colcon 빌드를 시작합니다 ==="
cd ~/ros2_ws
colcon build --symlink-install
sudo chmod a+rw /dev/ttyACM0
sudo chmod a+rw /dev/ttyUSB0
colcon build --symlink-install

echo "=== 빌드 완료! Terminator를 7분할 화면으로 실행합니다 ==="

CMD1="${COMMON} && ros2 run camera_perception_pkg image_publisher_node; bash"
CMD2="${COMMON} && ros2 run camera_perception_pkg yolov8_node --ros-args -p model:=${MODEL_PATH} -p device:=cuda; bash"
CMD3="${COMMON} && ros2 run camera_perception_pkg parking_line_extractor_node; bash"
CMD4="${COMMON} && ros2 run lidar_perception_pkg lidar_publisher_node; bash"
CMD5="${COMMON} && ros2 run lidar_perception_pkg lidar_processor_node; bash"
CMD6="${COMMON} && ros2 run decision_making_pkg parking_node; bash"
CMD7="${COMMON} && until [ -r /dev/ttyACM0 ] && [ -w /dev/ttyACM0 ]; do sleep 10; done && ros2 run serial_communication_pkg serial_sender_node; bash"
CMD8="${COMMON}"

terminator -u -g <(cat <<EOF
[global_config]
[keybindings]
[profiles]
 [[default]]
[layouts]
 [[ros2_layout]]
   [[[window0]]]
     type = Window
     parent = ""
   [[[paned_main]]]
     type = VPaned
     parent = window0
     order = 0
   [[[paned_top]]]
     type = HPaned
     parent = paned_main
     order = 0
   [[[paned_top_left]]]
     type = HPaned
     parent = paned_top
     order = 0
   [[[paned_mid_bot]]]
     type = VPaned
     parent = paned_main
     order = 1
   [[[paned_mid]]]
     type = HPaned
     parent = paned_mid_bot
     order = 0
   [[[paned_mid_left]]]
     type = HPaned
     parent = paned_mid
     order = 0
   [[[paned_bottom]]]
     type = HPaned
     parent = paned_mid_bot
     order = 1
   [[[terminal1]]]
     type = Terminal
     parent = paned_top_left
     order = 0
     command = "$CMD1"
   [[[terminal2]]]
     type = Terminal
     parent = paned_top_left
     order = 1
     command = "$CMD2"
   [[[terminal3]]]
     type = Terminal
     parent = paned_top
     order = 1
     command = "$CMD3"
   [[[terminal4]]]
     type = Terminal
     parent = paned_mid_left
     order = 0
     command = "$CMD4"
   [[[terminal5]]]
     type = Terminal
     parent = paned_mid_left
     order = 1
     command = "$CMD5"
   [[[terminal6]]]
     type = Terminal
     parent = paned_mid
     order = 1
     command = "$CMD6"
   [[[terminal7]]]
     type = Terminal
     parent = paned_bottom
     order = 0
     command = "$CMD7"
   [[[terminal8]]]
     type = Terminal
     parent = paned_bottom
     order = 1
     command = "$CMD8"
EOF
) -l ros2_layout


