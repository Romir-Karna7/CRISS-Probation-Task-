#!/bin/bash

end_simulation() {
    echo -e "\n Shutting down all ROS 2 nodes"
    kill 0 # to ensure all proceses launched die with the script
    exit
}
trap end_simulation SIGINT SIGTERM # sigint - signal interuppt when you press ctrl+c , sigterm - signal termination 

echo "Starting Husarion Gazebo Simulation"
ros2 launch husarion_ugv_gazebo simulation.launch.py use_sim_time:=true &
sleep 5
ros2 service call /hardware/e_stop_reset std_srvs/srv/Trigger &
sleep 10

echo "]Starting Twist Stamper"
ros2 run twist_stamper twist_stamper --ros-args -r cmd_vel_in:=cmd_vel_unstamped -r cmd_vel_out:=cmd_vel -p use_sim_time:=true &
sleep 5

echo "Starting SLAM"
ros2 launch slam slam_launch.py use_sim_time:=true &
sleep 10 


gnome-terminal -- bash -c "ros2 launch slam nav_launch.py use_sim_time:=true; exec bash" # to open a new terminal to display nav2 
echo "Starting Navigation"

sleep 10


echo "Starting Cameras"
ros2 launch slam all_cam_launch.py use_sim_time:=true &

sleep 10

gnome-terminal -- bash -c "ros2 run slam aruco_nav.py --ros-args -p use_sim_time:=true -p max_attempts_per_marker:=1; exec bash" # (gnome-terminal) to open new terminal to display aruco

wait 
