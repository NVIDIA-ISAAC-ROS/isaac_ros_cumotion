// SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "isaac_ros_cumotion_controllers/bimanual_ik_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <optional>
#include <string_view>

#include "cumotion/rotation3.h"
#include "isaac_ros_deploy_ros2_control/utils/gain_utils.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace nvidia
{
namespace isaac_ros
{
namespace cumotion_controllers
{

constexpr std::string_view kLeftTargetName = "left";
constexpr std::string_view kRightTargetName = "right";

std::optional<geometry_msgs::msg::Pose> FindValidNamedTarget(
  const teleop_ros2_interfaces::msg::NamedPoseArray & msg,
  std::string_view target_name)
{
  if (msg.name.size() != msg.pose.size() || msg.name.size() != msg.is_valid.size()) {
    return std::nullopt;
  }
  for (size_t i = 0; i < msg.name.size(); ++i) {
    if (std::string_view(msg.name[i]) != target_name) {
      continue;
    }
    if (!msg.is_valid[i] || !IsReferencePoseValid(msg.pose[i])) {
      return std::nullopt;
    }
    return msg.pose[i];
  }
  return std::nullopt;
}

controller_interface::CallbackReturn BimanualIkController::DeclareSubclassParameters()
{
  left_ee_frame_name_in_ = auto_declare<std::string>(
    "left_end_effector_frame", "left_hand_palm_link");
  right_ee_frame_name_in_ = auto_declare<std::string>(
    "right_end_effector_frame", "right_hand_palm_link");
  left_ee_command_frame_name_ = auto_declare<std::string>(
    "left_ee_command_frame", left_ee_frame_name_in_);
  right_ee_command_frame_name_ = auto_declare<std::string>(
    "right_ee_command_frame", right_ee_frame_name_in_);
  drift_reset_threshold_ = auto_declare<double>("drift_reset_threshold", 0.5);
  const double reference_timeout = auto_declare<double>("reference_timeout", 0.0);
  const auto partial_reference_policy = auto_declare<std::string>(
    "partial_reference_policy", "legacy");

  // Per-joint gains + v_cmd=0 match the GR00T safety_controller chaining contract.
  try {
    SetJointCommandPolicy(
      isaac_ros_deploy_ros2_control::utils::resolve_gains_from_params(
        *get_node(), "kp", GetJointNames(), 20.0),
      isaac_ros_deploy_ros2_control::utils::resolve_gains_from_params(
        *get_node(), "kd", GetJointNames(), 1.0), true);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_node()->get_logger(), "Failed to resolve per-joint gains: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }

  if (!std::isfinite(drift_reset_threshold_) || drift_reset_threshold_ <= 0.0) {
    RCLCPP_ERROR(get_node()->get_logger(),
      "drift_reset_threshold must be positive and finite (got %f)", drift_reset_threshold_);
    return controller_interface::CallbackReturn::ERROR;
  }
  if (!std::isfinite(reference_timeout) || reference_timeout < 0.0) {
    RCLCPP_ERROR(get_node()->get_logger(),
      "reference_timeout must be finite and non-negative (got %f)", reference_timeout);
    return controller_interface::CallbackReturn::ERROR;
  }
  if (partial_reference_policy != "legacy" && partial_reference_policy != "hold" &&
    partial_reference_policy != "retain")
  {
    RCLCPP_ERROR(get_node()->get_logger(),
      "partial_reference_policy must be legacy, hold, or retain (got %s)",
      partial_reference_policy.c_str());
    return controller_interface::CallbackReturn::ERROR;
  }
  reference_timeout_ = std::chrono::duration<double>(reference_timeout);
  hold_on_partial_reference_ = partial_reference_policy == "hold" ||
    (partial_reference_policy == "legacy" && reference_timeout > 0.0);
  return controller_interface::CallbackReturn::SUCCESS;
}

void BimanualIkController::ConfigureEndEffectors()
{
  left_ee_frame_handle_ = GetKinematics().frame(left_ee_frame_name_in_);
  right_ee_frame_handle_ = GetKinematics().frame(right_ee_frame_name_in_);
  left_ee_frame_name_ = GetKinematics().frameName(left_ee_frame_handle_);
  right_ee_frame_name_ = GetKinematics().frameName(right_ee_frame_handle_);
  GetRmpFlow()->addTargetFrame(left_ee_frame_name_);
  GetRmpFlow()->addTargetFrame(right_ee_frame_name_);
  // cuMotion can silently substitute a parent link for a non-kinematics frame.
  RCLCPP_INFO(get_node()->get_logger(),
    "BimanualIkController EE frames: left '%s' -> '%s', right '%s' -> '%s'",
    left_ee_frame_name_in_.c_str(), left_ee_frame_name_.c_str(),
    right_ee_frame_name_in_.c_str(), right_ee_frame_name_.c_str());
}

void BimanualIkController::SubscribeToReferencePose(
  rclcpp_lifecycle::LifecycleNode & node, const std::string & pose_topic)
{
  pose_sub_ = node.create_subscription<teleop_ros2_interfaces::msg::NamedPoseArray>(
    pose_topic, rclcpp::SensorDataQoS().keep_last(1),
    [this](teleop_ros2_interfaces::msg::NamedPoseArray::SharedPtr msg) {
      if (msg->name.size() != msg->pose.size() || msg->name.size() != msg->is_valid.size()) {
        RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
          "Malformed NamedPoseArray reference: name=%zu pose=%zu is_valid=%zu — ignoring",
          msg->name.size(), msg->pose.size(), msg->is_valid.size());
        return;
      }

      const auto left_pose = FindValidNamedTarget(*msg, kLeftTargetName);
      const auto right_pose = FindValidNamedTarget(*msg, kRightTargetName);
      if (!left_pose || !right_pose) {
        RCLCPP_DEBUG_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
          "Reference pose name rejected or unset: left_valid=%d right_valid=%d",
          static_cast<int>(left_pose.has_value()), static_cast<int>(right_pose.has_value()));
      }

      PoseTargets targets;
      targets.sequence = ++reference_sequence_;
      targets.left = left_pose ? ExtractAndTransformPose(
        msg->header, *left_pose, left_ee_command_frame_name_, left_ee_frame_name_) :
      std::nullopt;
      targets.right = right_pose ? ExtractAndTransformPose(
        msg->header, *right_pose, right_ee_command_frame_name_, right_ee_frame_name_) :
      std::nullopt;
      pose_targets_buffer_.writeFromNonRT(targets);
    });
}

void BimanualIkController::OnSubclassActivate()
{
  GetRmpFlow()->setPoseTarget(left_ee_frame_name_,
    GetKinematics().pose(GetIntegratedPosition(), left_ee_frame_handle_));
  GetRmpFlow()->setPoseTarget(right_ee_frame_name_,
    GetKinematics().pose(GetIntegratedPosition(), right_ee_frame_handle_));
  // Seed the null-space objective from the live state so activation holds the
  // robot still until a reference pose arrives.
  GetRmpFlow()->setCSpaceAttractor(GetIntegratedPosition());
  pose_targets_buffer_.writeFromNonRT(PoseTargets{});
  reference_age_ = std::chrono::duration<double>::zero();
  last_seen_sequence_.reset();
}

void BimanualIkController::OnSubclassDeactivate()
{
  if (GetRmpFlow()) {
    GetRmpFlow()->clearPoseTarget(left_ee_frame_name_);
    GetRmpFlow()->clearPoseTarget(right_ee_frame_name_);
  }
}

void BimanualIkController::OnSubclassCleanup()
{
  // Drop the live NamedPoseArray subscriber BEFORE the base nulls tf_buffer_ —
  // otherwise a message arriving during cleanup would dereference the null
  // tf_buffer_ inside ExtractAndTransformPose.
  pose_sub_.reset();
  pose_targets_buffer_.writeFromNonRT(PoseTargets{});
}

bool BimanualIkController::ApplyPoseTargetsToRmpflow(double dt)
{
  const auto targets = *pose_targets_buffer_.readFromRT();
  if (!targets.sequence) {
    return false;
  }
  if (targets.sequence != last_seen_sequence_) {
    last_seen_sequence_ = targets.sequence;
    reference_age_ = std::chrono::duration<double>::zero();
  } else {
    reference_age_ += std::chrono::duration<double>(std::max(0.0, dt));
  }
  if (reference_timeout_ > std::chrono::duration<double>::zero() &&
    reference_age_ > reference_timeout_)
  {
    return false;
  }
  const bool right_valid = targets.right && IsPoseDataFinite(*targets.right);
  const bool left_valid = targets.left && IsPoseDataFinite(*targets.left);
  if (hold_on_partial_reference_ && (!right_valid || !left_valid)) {
    return false;
  }
  bool has_active_target = false;
  if (right_valid) {
    GetRmpFlow()->setPoseTarget(right_ee_frame_name_,
      cumotion::Pose3(cumotion::Rotation3(targets.right->second), targets.right->first));
    has_active_target = true;
  }
  if (left_valid) {
    GetRmpFlow()->setPoseTarget(left_ee_frame_name_,
      cumotion::Pose3(cumotion::Rotation3(targets.left->second), targets.left->first));
    has_active_target = true;
  }
  // Preserve the command-space position across stream handoffs. Snapping to
  // measured position here would turn a normal impedance tracking offset into
  // a command step. Activation already seeds measured state; subsequent drift
  // is handled by the existing drift threshold in SyncIntegratorToHardware.
  return has_active_target;
}

void BimanualIkController::SyncIntegratorToHardware([[maybe_unused]] double dt)
{
  // Episodic hard-snap on the worst individual joint drift; the integrator
  // runs open-loop otherwise. An L2 norm would scale with the number of
  // controlled joints and spuriously reset when several joints each have a
  // small, acceptable tracking error.
  const double drift = GetMaxJointDrift();
  if (drift > drift_reset_threshold_) {
    RCLCPP_WARN_THROTTLE(get_node()->get_logger(), *get_node()->get_clock(), 1000,
      "Maximum joint integrator drift %.3f rad exceeds threshold %.3f — "
      "resetting to hardware state",
      drift, drift_reset_threshold_);
    ResetIntegratorToHardware();
  }
}

}  // namespace cumotion_controllers
}  // namespace isaac_ros
}  // namespace nvidia

PLUGINLIB_EXPORT_CLASS(
  nvidia::isaac_ros::cumotion_controllers::BimanualIkController,
  controller_interface::ControllerInterface)
