from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')
    clear_on_start = LaunchConfiguration('clear_on_start')

    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation (Gazebo) clock if true'
    )

    declare_clear_on_start = DeclareLaunchArgument(
        'clear_on_start',
        default_value='false',
        description='Wipe all previous mission data on startup if true'
    )

    detection_node = Node(
        package='slam',
        executable='landmark_detection_node.py',
        name='landmark_detection_node',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}]
    )

    localization_node = Node(
        package='slam',
        executable='landmark_localization_node.py',
        name='landmark_localization_node',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}]
    )

    logger_node = Node(
        package='slam',
        executable='landmark_logger_node.py',
        name='landmark_logger_node',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'clear_on_start': clear_on_start
        }]
    )

    return LaunchDescription([
        declare_use_sim_time,
        declare_clear_on_start,
        detection_node,
        localization_node,
        logger_node,
    ])
