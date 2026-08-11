#!/bin/bash

cleanup() {
    echo -e "\n[INFO] Ctrl+C detected. Shutting down all ROS 2 nodes..."
    kill 0
    exit
}
trap cleanup SIGINT SIGTERM

echo "[INFO] Starting Husarion UGV Gazebo Simulation..."
ros2 launch husarion_ugv_gazebo simulation.launch.py use_sim_time:=true &
sleep 5
ros2 service call /hardware/e_stop_reset std_srvs/srv/Trigger &
sleep 10

echo "[INFO] Starting Twist Stamper..."
ros2 run twist_stamper twist_stamper --ros-args -r cmd_vel_in:=cmd_vel_unstamped -r cmd_vel_out:=cmd_vel -p use_sim_time:=true &
sleep 5

echo "[INFO] Starting SLAM..."
ros2 launch slam slam_launch.py use_sim_time:=true &
sleep 10 


gnome-terminal -- bash -c "ros2 launch slam nav_launch.py use_sim_time:=true; exec bash" # to open a new terminal to display nav2 
echo "[INFO] Starting Navigation..."

sleep 10


echo "[INFO] Starting Cameras..."
ros2 launch slam all_cam_launch.py use_sim_time:=true &

sleep 10

gnome-terminal -- bash -c "ros2 run slam aruco_nav.py --ros-args -p use_sim_time:=true -p max_attempts_per_marker:=1; exec bash" # to open new terminal to display aruco

echo "[INFO] Main stack launched successfully!"
echo "[INFO] Press Ctrl+C in this terminal to shut down Gazebo and Nav2."
echo "[INFO] Note: You will need to close the ArUco terminal separately."

wait
