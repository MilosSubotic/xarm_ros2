/* Copyright 2021 UFACTORY Inc. All Rights Reserved.
 *
 * Software License Agreement (BSD License)
 *
 * Author: Vinman <vinman.cub@gmail.com>
 ============================================================================*/

#ifndef __XARM_PLANNER_H__
#define __XARM_PLANNER_H__

#include <signal.h>
#include <limits>
#include <rclcpp/rclcpp.hpp>

#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.hpp>

#include <moveit_msgs/msg/display_robot_state.hpp>
#include <moveit_msgs/msg/display_trajectory.hpp>
#include <moveit_msgs/srv/get_position_ik.hpp>
// #include <moveit_visual_tools/moveit_visual_tools.h>

#include <std_msgs/msg/bool.hpp>
#include <xarm_msgs/srv/plan_pose.hpp>
#include <xarm_msgs/srv/plan_joint.hpp>
#include <xarm_msgs/srv/plan_exec.hpp>
#include <xarm_msgs/srv/plan_single_straight.hpp>


namespace xarm_planner
{
    class XArmPlanner
    {
    public:
        XArmPlanner(const rclcpp::Node::SharedPtr& node, const std::string& group_name);
        XArmPlanner(const std::string& group_name);
        ~XArmPlanner() {};

        bool planJointTarget(const std::vector<double>& joint_target);
        bool planPositionTarget(double x, double y, double z);
        bool planRPYTarget(double roll, double pitch, double yaw);
        bool planPoseTarget(const geometry_msgs::msg::Pose& pose_target);
        bool planPoseTargets(const std::vector<geometry_msgs::msg::Pose>& pose_target_vector);
        // Straight line; fails if incomplete, if a joint jumps or if it passes near a singularity
        bool planCartesianPath(const std::vector<geometry_msgs::msg::Pose>& pose_target_vector);
        // Joint-space move to the closest collision-free IK solution that is not near a singularity.
        // Fails if every such solution needs a joint to move more than max_joint_move [rad].
        bool planNearestJointTarget(const geometry_msgs::msg::Pose& pose_target,
                                    double max_joint_move = std::numeric_limits<double>::infinity());
        // Straight line if it is safe, otherwise a joint-space move to the last waypoint
        bool planSafePath(const std::vector<geometry_msgs::msg::Pose>& pose_target_vector);

        bool executePath(bool wait = true);
    private:
        void init(const std::string& group_name);
        bool checkCartesianTrajectory();
        double conditionNumber(const std::vector<std::string>& joint_names, const std::vector<double>& positions);
        bool computeIK(const geometry_msgs::msg::Pose& pose, const std::vector<double>& seed, std::vector<double>& solution);

        rclcpp::Node::SharedPtr ik_node_;
        rclcpp::Client<moveit_msgs::srv::GetPositionIK>::SharedPtr ik_client_;

        rclcpp::Node::SharedPtr node_;
        std::shared_ptr<moveit::planning_interface::MoveGroupInterface> move_group_;
        moveit::planning_interface::MoveGroupInterface::Plan xarm_plan_;
        moveit_msgs::msg::RobotTrajectory trajectory_;
        bool is_trajectory_;
    };
}

#endif // __XARM_PLANNER_H__
