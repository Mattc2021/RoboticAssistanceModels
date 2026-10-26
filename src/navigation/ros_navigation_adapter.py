"""ROS2/Nav2 reference adapter.

Keeps ROS-specific message conversion separate from localization and decision
logic. This is a reference interface and does not claim physical-rover
validation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from navigation.navigation_goal import NavigationGoal


@dataclass(frozen=True)
class PoseGoalData:
    frame_id: str
    x: float
    y: float
    qz: float
    qw: float


def navigation_goal_to_pose_data(goal: NavigationGoal) -> PoseGoalData:
    """Convert NavigationGoal into the fields required by PoseStamped."""
    half_yaw = goal.yaw / 2.0
    return PoseGoalData(
        frame_id=goal.frame_id,
        x=goal.x,
        y=goal.y,
        qz=math.sin(half_yaw),
        qw=math.cos(half_yaw),
    )


def to_ros_pose_stamped(goal: NavigationGoal, node):
    """Convert a NavigationGoal to geometry_msgs/PoseStamped."""
    try:
        from geometry_msgs.msg import PoseStamped
    except ImportError as exc:
        raise RuntimeError(
            "ROS2 geometry_msgs is required for ROS goal conversion"
        ) from exc

    data = navigation_goal_to_pose_data(goal)
    message = PoseStamped()
    message.header.frame_id = data.frame_id
    message.header.stamp = node.get_clock().now().to_msg()
    message.pose.position.x = data.x
    message.pose.position.y = data.y
    message.pose.position.z = 0.0
    message.pose.orientation.x = 0.0
    message.pose.orientation.y = 0.0
    message.pose.orientation.z = data.qz
    message.pose.orientation.w = data.qw
    return message
