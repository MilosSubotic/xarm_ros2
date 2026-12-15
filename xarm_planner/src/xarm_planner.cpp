/* Copyright 2021 UFACTORY Inc. All Rights Reserved.
 *
 * Software License Agreement (BSD License)
 *
 * Author: Vinman <vinman.cub@gmail.com>
 ============================================================================*/
 
#include "xarm_planner/xarm_planner.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <sstream>
#include <Eigen/SVD>
#include <moveit/robot_state/robot_state.hpp>

namespace xarm_planner
{
const double jump_threshold = 0.0;
const double eef_step = 0.005;
// --- singularity avoidance ---
const double min_fraction = 0.999;      // straight line must be complete (was 0.9)
const double max_joint_step = 0.1;      // [rad] max joint change between two straight-line points (eef_step apart)
const double singularity_stop = 30.0;   // = hard_stop_singularity_threshold of MoveIt Servo
const int ik_attempts = 10;             // IK tries for the joint-space move (1st seeded with current joints)
const int plan_attempts = 3;            // joint-space plans tried (closest IK solutions first)
const double ik_timeout = 0.05;         // [s]
const double max_velocity_scaling_factor = 0.3;  // [move_group_interface] default is 0.1
const double max_acceleration_scaling_factor = 0.1;  // [move_group_interface] default is 0.1

XArmPlanner::XArmPlanner(const rclcpp::Node::SharedPtr& node, const std::string& group_name)
    : node_(node)
{
    init(group_name);
}

XArmPlanner::XArmPlanner(const std::string& group_name)
{
    node_ = rclcpp::Node::make_shared("xarm_planner_move_group_node");
    init(group_name);
}

void XArmPlanner::init(const std::string& group_name) 
{
    is_trajectory_ = false;
    move_group_ = std::make_shared<moveit::planning_interface::MoveGroupInterface>(node_, group_name);
    RCLCPP_INFO(node_->get_logger(), "Planning frame: %s", move_group_->getPlanningFrame().c_str());
    RCLCPP_INFO(node_->get_logger(), "End effector link: %s", move_group_->getEndEffectorLink().c_str());
    RCLCPP_INFO(node_->get_logger(), "Available Planning Groups:");
    std::copy(move_group_->getJointModelGroupNames().begin(), move_group_->getJointModelGroupNames().end(), std::ostream_iterator<std::string>(std::cout, ", "));
    move_group_->setMaxVelocityScalingFactor(max_velocity_scaling_factor);
    move_group_->setMaxAccelerationScalingFactor(max_acceleration_scaling_factor);
}

bool XArmPlanner::planJointTarget(const std::vector<double>& joint_target)
{
    bool success = move_group_->setJointValueTarget(joint_target);
    if (!success)
        RCLCPP_WARN(node_->get_logger(), "setJointValueTarget: out of bounds");
    success = (move_group_->plan(xarm_plan_) == moveit::core::MoveItErrorCode::SUCCESS);
    if (!success)
        RCLCPP_ERROR(node_->get_logger(), "planJointTarget: plan failed");
    is_trajectory_ = false;
    return success;
}

bool XArmPlanner::planPositionTarget(double x, double y, double z)
{
    bool success = move_group_-> setPositionTarget(x, y, z);
    if (!success)
        RCLCPP_WARN(node_->get_logger(), " setPositionTarget: out of bounds");
    success = (move_group_->plan(xarm_plan_) == moveit::core::MoveItErrorCode::SUCCESS);
    if (!success)
        RCLCPP_ERROR(node_->get_logger(), "planPositionTarget: plan failed");
    is_trajectory_ = false;
    return success;
}
bool XArmPlanner::planRPYTarget(double roll, double pitch, double yaw)
{
    bool success = move_group_->setRPYTarget(roll, pitch, yaw);
    if (!success)
        RCLCPP_WARN(node_->get_logger(), "setRPYTarget: out of bounds");
    success = (move_group_->plan(xarm_plan_) == moveit::core::MoveItErrorCode::SUCCESS);
    if (!success)
        RCLCPP_ERROR(node_->get_logger(), "planRPYTarget: plan failed");
    is_trajectory_ = false;
    return success;
}

bool XArmPlanner::planPoseTarget(const geometry_msgs::msg::Pose& pose_target)
{
    bool success = move_group_->setPoseTarget(pose_target);
    if (!success)
        RCLCPP_WARN(node_->get_logger(), "setPoseTarget: out of bounds");
    success = (move_group_->plan(xarm_plan_) == moveit::core::MoveItErrorCode::SUCCESS);
    if (!success)
        RCLCPP_ERROR(node_->get_logger(), "planPoseTarget: plan failed");
    is_trajectory_ = false;
    return success;
}

bool XArmPlanner::planPoseTargets(const std::vector<geometry_msgs::msg::Pose>& pose_target_vector)
{
    bool success = move_group_->setPoseTargets(pose_target_vector);
    if (!success)
        RCLCPP_WARN(node_->get_logger(), "setPoseTargets: out of bounds");
    success = (move_group_->plan(xarm_plan_) == moveit::core::MoveItErrorCode::SUCCESS);
    if (!success)
        RCLCPP_ERROR(node_->get_logger(), "planPoseTargets: plan failed");
    is_trajectory_ = false;
    return success;
}

bool XArmPlanner::planCartesianPath(const std::vector<geometry_msgs::msg::Pose>& pose_target_vector)
{
    // moveit_msgs::msg::RobotTrajectory trajectory;

    is_trajectory_ = false;
    // double fraction = move_group_->computeCartesianPath(pose_target_vector, eef_step, jump_threshold, trajectory_);
    double fraction = move_group_->computeCartesianPath(pose_target_vector, eef_step, trajectory_);
    if(fraction < min_fraction) {
        RCLCPP_ERROR(node_->get_logger(), "planCartesianPath: plan failed, fraction=%lf", fraction);
        return false;
    }
    // A straight line through (or close to) a singularity makes some joints jump or spin: reject it
    if (!checkCartesianTrajectory())
        return false;
    is_trajectory_ = true;
    // https://github.com/ros-planning/moveit2/commit/8bfe782d6254997d185644fa3eb358d2b79d69b2
    // (struct Plan) trajectory_ => trajectory
    // xarm_plan_.trajectory_ = trajectory;
    return true;
}

double XArmPlanner::conditionNumber(const std::vector<std::string>& joint_names, const std::vector<double>& positions)
{
    // Jacobian condition number, computed exactly like MoveIt Servo does (Servo stops at 30)
    moveit::core::RobotState state(move_group_->getRobotModel());
    state.setToDefaultValues();
    state.setVariablePositions(joint_names, positions);
    state.update();
    const auto* jmg = state.getJointModelGroup(move_group_->getName());
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(state.getJacobian(jmg));
    const Eigen::VectorXd& s = svd.singularValues();
    return s(0) / s(s.size() - 1);
}

bool XArmPlanner::checkCartesianTrajectory()
{
    const auto& jt = trajectory_.joint_trajectory;
    const size_t n = jt.points.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& q = jt.points[i].positions;
        if (i > 0) {
            const auto& p = jt.points[i - 1].positions;
            for (size_t j = 0; j < q.size(); ++j) {
                double step = std::fabs(q[j] - p[j]);
                if (step > max_joint_step) {
                    RCLCPP_WARN(node_->get_logger(), "planCartesianPath: %s jumps %.1f deg at point %zu/%zu",
                        jt.joint_names[j].c_str(), step * 180.0 / M_PI, i, n);
                    return false;
                }
            }
        }
        double cond = conditionNumber(jt.joint_names, q);
        if (cond >= singularity_stop) {
            RCLCPP_WARN(node_->get_logger(), "planCartesianPath: singularity (cond=%.1f) at point %zu/%zu", cond, i, n);
            return false;
        }
    }
    return true;
}

bool XArmPlanner::computeIK(const geometry_msgs::msg::Pose& pose, const std::vector<double>& seed, std::vector<double>& solution)
{
    // Collision-checked IK from move_group (/compute_ik), on a private node so it works from any thread
    if (!ik_client_) {
        static std::atomic<int> count{0};
        ik_node_ = rclcpp::Node::make_shared(std::string(node_->get_name()) + "_ik_client_" + std::to_string(count++),
                                             rclcpp::NodeOptions().use_global_arguments(false));
        ik_client_ = ik_node_->create_client<moveit_msgs::srv::GetPositionIK>("/compute_ik");
    }
    if (!ik_client_->wait_for_service(std::chrono::seconds(2))) {
        RCLCPP_ERROR(node_->get_logger(), "computeIK: /compute_ik not available");
        return false;
    }
    const auto* jmg = move_group_->getRobotModel()->getJointModelGroup(move_group_->getName());
    const auto& names = jmg->getVariableNames();
    auto req = std::make_shared<moveit_msgs::srv::GetPositionIK::Request>();
    auto& r = req->ik_request;
    r.group_name = move_group_->getName();
    r.ik_link_name = move_group_->getEndEffectorLink();
    r.avoid_collisions = true;
    r.timeout = rclcpp::Duration::from_seconds(ik_timeout);
    r.robot_state.is_diff = true;
    r.robot_state.joint_state.name = names;
    r.robot_state.joint_state.position = seed;
    r.pose_stamped.header.frame_id = move_group_->getPoseReferenceFrame();
    r.pose_stamped.pose = pose;
    auto future = ik_client_->async_send_request(req);
    if (rclcpp::spin_until_future_complete(ik_node_, future, std::chrono::seconds(2)) != rclcpp::FutureReturnCode::SUCCESS)
        return false;
    auto res = future.get();
    if (res->error_code.val != moveit_msgs::msg::MoveItErrorCodes::SUCCESS)
        return false;
    const auto& js = res->solution.joint_state;
    solution.clear();
    for (const auto& name : names) {
        auto it = std::find(js.name.begin(), js.name.end(), name);
        if (it == js.name.end())
            return false;
        solution.push_back(js.position[it - js.name.begin()]);
    }
    return true;
}

bool XArmPlanner::planNearestJointTarget(const geometry_msgs::msg::Pose& pose_target, double max_joint_move)
{
    auto current = move_group_->getCurrentState(2.0);
    if (!current) {
        RCLCPP_ERROR(node_->get_logger(), "planNearestJointTarget: no current robot state");
        return false;
    }
    const auto* jmg = current->getJointModelGroup(move_group_->getName());
    const auto& names = jmg->getVariableNames();
    std::vector<double> q0;
    current->copyJointGroupPositions(jmg, q0);

    // IK solutions at the target: 1st seeded with the current joints (closest arm configuration), then random seeds.
    // Keep only solutions that are not near a singularity, so Servo / straight lines can continue from there.
    std::vector<std::pair<double, std::vector<double>>> candidates;   // (largest joint move, joints)
    moveit::core::RobotState random_state(*current);
    for (int i = 0; i < ik_attempts; ++i) {
        std::vector<double> seed = q0, q;
        if (i > 0) {
            random_state.setToRandomPositions(jmg);
            random_state.copyJointGroupPositions(jmg, seed);
        }
        if (!computeIK(pose_target, seed, q) || conditionNumber(names, q) >= singularity_stop)
            continue;
        double move = 0.0;
        for (size_t j = 0; j < q.size(); ++j)
            move = std::max(move, std::fabs(q[j] - q0[j]));
        candidates.emplace_back(move, q);
    }
    if (candidates.empty()) {
        RCLCPP_ERROR(node_->get_logger(), "planNearestJointTarget: no collision-free IK solution away from singularities");
        return false;
    }
    std::sort(candidates.begin(), candidates.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; });
    if (candidates.front().first > max_joint_move) {
        RCLCPP_WARN(node_->get_logger(), "planNearestJointTarget: closest solution needs a %.0f deg joint move (limit %.0f deg)",
            candidates.front().first * 180.0 / M_PI, max_joint_move * 180.0 / M_PI);
        return false;
    }
    for (size_t k = 0; k < candidates.size() && k < (size_t)plan_attempts && candidates[k].first <= max_joint_move; ++k) {
        std::ostringstream moves;
        for (size_t j = 0; j < q0.size(); ++j)
            moves << (j ? ", " : "") << std::lround((candidates[k].second[j] - q0[j]) * 180.0 / M_PI);
        RCLCPP_INFO(node_->get_logger(), "planNearestJointTarget: joint-space move, largest joint move %.0f deg, per joint [%s] deg",
            candidates[k].first * 180.0 / M_PI, moves.str().c_str());
        if (planJointTarget(candidates[k].second))
            return true;
    }
    return false;
}

bool XArmPlanner::planSafePath(const std::vector<geometry_msgs::msg::Pose>& pose_target_vector)
{
    if (pose_target_vector.empty())
        return false;
    if (planCartesianPath(pose_target_vector))
        return true;
    RCLCPP_WARN(node_->get_logger(), "planSafePath: straight line not safe, using a joint-space move instead");
    return planNearestJointTarget(pose_target_vector.back());
}

bool XArmPlanner::executePath(bool wait)
{
    moveit::core::MoveItErrorCode code;
    if (wait)
        code = is_trajectory_ ? move_group_->execute(trajectory_) : move_group_->execute(xarm_plan_);
    else
        code =  is_trajectory_ ? move_group_->asyncExecute(trajectory_) : move_group_->asyncExecute(xarm_plan_);
    bool success = (code == moveit::core::MoveItErrorCode::SUCCESS);
    if (!success)
        RCLCPP_ERROR(node_->get_logger(), "executePath: execute failed, wait=%d, MoveItErrorCode=%d", wait, code.val);
    return success;
}
}
