#!/bin/bash

# Function to cleanly kill all background processes when Ctrl+C is pressed
cleanup() {
    echo -e "\n[INFO] Ctrl+C detected. Shutting down all ROS 2 nodes..."
    kill 0
    exit
}

# Trap the SIGINT (Ctrl+C) and SIGTERM signals and route them to the cleanup function
trap cleanup SIGINT SIGTERM

echo "[INFO] Starting Husarion UGV Gazebo Simulation..."
ros2 launch husarion_ugv_gazebo simulation.launch.py &
sleep 5 # Wait for Gazebo to spin up

echo "[INFO] Starting SLAM..."
ros2 launch slam slam_launch.py use_sim_time:=true &
sleep 5 # <--- Increased to 5 seconds gap here

echo "[INFO] Starting Navigation..."
ros2 launch slam nav_launch.py use_sim_time:=true &
sleep 2

echo "[INFO] Starting Twist Stamper..."
ros2 run twist_stamper twist_stamper --ros-args -r cmd_vel_in:=cmd_vel_unstamped -r cmd_vel_out:=cmd_vel -p use_sim_time:=true &

echo "[INFO] Starting Cameras..."
ros2 launch slam all_cam_launch.py use_sim_time:=true &

echo "[INFO] Starting Aruco Navigation..."
ros2 run slam aruco_nav.py --ros-args -p use_sim_time:=true &

echo "[INFO] All nodes launched successfully!"
echo "[INFO] Press Ctrl+C at any time to shut everything down cleanly."

# Keep the script running and wait for background processes
wait