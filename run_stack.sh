#!/bin/bash

# Function to cleanly kill all background processes when Ctrl+C is pressed
cleanup() {
    echo -e "\n[INFO] Ctrl+C detected. Shutting down all ROS 2 nodes in this terminal..."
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
sleep 5

echo "[INFO] Starting Navigation..."
ros2 launch slam nav_launch.py use_sim_time:=true &
sleep 2

echo "[INFO] Starting Twist Stamper..."
ros2 run twist_stamper twist_stamper --ros-args -r cmd_vel_in:=cmd_vel_unstamped -r cmd_vel_out:=cmd_vel -p use_sim_time:=true &

echo "[INFO] Starting Cameras..."
ros2 launch slam all_cam_launch.py use_sim_time:=true &

echo "[INFO] Starting Aruco Navigation in a NEW terminal..."
# Launching in a new GNOME terminal. 
# 'exec bash' ensures the window stays open after you stop the node so you can read the final logs.
gnome-terminal -- bash -c "ros2 run slam aruco_nav.py --ros-args -p use_sim_time:=true; exec bash"

echo "[INFO] Main stack launched successfully!"
echo "[INFO] Press Ctrl+C in this terminal to shut down Gazebo and Nav2."
echo "[INFO] Note: You will need to close the ArUco terminal separately."

# Keep the script running and wait for background processes
wait
