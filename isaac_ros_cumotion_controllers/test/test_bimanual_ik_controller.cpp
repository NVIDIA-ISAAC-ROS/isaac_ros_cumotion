// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "ament_index_cpp/get_package_share_path.hpp"
#include "controller_interface/controller_interface_params.hpp"
#include "hardware_interface/handle.hpp"
#include "hardware_interface/loaned_command_interface.hpp"
#include "hardware_interface/loaned_state_interface.hpp"
#include "isaac_ros_cumotion_controllers/bimanual_ik_controller.hpp"
#include "rclcpp/rclcpp.hpp"

using nvidia::isaac_ros::cumotion_controllers::BimanualIkController;
using nvidia::isaac_ros::cumotion_controllers::PoseData;
using nvidia::isaac_ros::cumotion_controllers::PoseTargets;
using controller_interface::CallbackReturn;

namespace nvidia::isaac_ros::cumotion_controllers
{

class InspectableIk : public BimanualIkController
{
public:
  const auto & joints() const {return GetJointNames();}

  void set_target(const PoseTargets & target) {pose_targets_buffer_.writeFromNonRT(target);}

  auto reference_sequence() {return pose_targets_buffer_.readFromNonRT()->sequence;}

  PoseData left_pose()
  {
    const auto pose = kinematics_->pose(
      joint_position_integrated_, kinematics_->frame("left_arm"));
    return {pose.translation, Eigen::Quaterniond(pose.rotation.matrix())};
  }

  PoseData right_pose()
  {
    const auto pose = kinematics_->pose(
      joint_position_integrated_, kinematics_->frame("right_arm"));
    return {pose.translation, Eigen::Quaterniond(pose.rotation.matrix())};
  }

  void offset_integrator(double offset)
  {
    joint_position_integrated_ = joint_position_.array() + offset;
    joint_velocity_integrated_.setConstant(0.25);
  }

  void blend_integrator(double alpha) {BlendIntegratorToHardware(alpha);}

  const auto & integrated_position() const {return joint_position_integrated_;}
  const auto & measured_position() const {return joint_position_;}
  const auto & integrated_velocity() const {return joint_velocity_integrated_;}
  const auto & acceleration() const {return joint_accel_;}
};

std::vector<std::string> ArmJoints()
{
  return {"left_joint", "right_joint"};
}

class BimanualIkTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    // Respect explicit DDS settings from the caller; otherwise use isolated defaults.
    setenv("ROS_DOMAIN_ID", "88", 0);
    setenv("ROS_LOCALHOST_ONLY", "1", 0);
    rclcpp::init(0, nullptr);
  }
  void TearDown() override
  {
    // Wake the TF listener executor before destroying each controller.
    rclcpp::shutdown();
    if (controller) {controller->release_interfaces();}
    controller.reset();
  }

  CallbackReturn configure(
    std::vector<std::string> arms = ArmJoints(),
    const std::string & robot_base_frame = "base_link",
    std::optional<bool> enable_feedforward_effort = false,
    double reference_timeout = 0.5,
    const std::vector<std::string> & tracked_joints = {},
    const std::optional<std::string> & partial_reference_policy = std::nullopt)
  {
    const auto assets = (ament_index_cpp::get_package_share_path(
      "isaac_ros_cumotion_controllers") / "test/assets").string();
    rclcpp::NodeOptions options;
    options.parameter_overrides({
        rclcpp::Parameter("joints", arms),
        rclcpp::Parameter("tracked_joints", tracked_joints),
        rclcpp::Parameter("urdf_path", assets + "/bimanual.urdf"),
        rclcpp::Parameter("xrdf_path", assets + "/bimanual.xrdf"),
        rclcpp::Parameter("rmpflow_config_path", assets + "/bimanual_rmpflow.yaml"),
        rclcpp::Parameter("left_end_effector_frame", "left_arm"),
        rclcpp::Parameter("right_end_effector_frame", "right_arm"),
        rclcpp::Parameter("robot_base_frame", robot_base_frame),
        rclcpp::Parameter("reference_timeout", reference_timeout),
        rclcpp::Parameter("max_joint_velocity", 1.0)});
    if (enable_feedforward_effort.has_value()) {
      options.append_parameter_override("enable_feedforward_effort", *enable_feedforward_effort);
    }
    if (partial_reference_policy) {
      options.append_parameter_override("partial_reference_policy", *partial_reference_policy);
    }
    controller = std::make_unique<InspectableIk>();
    controller_interface::ControllerInterfaceParams params;
    params.controller_name = "bimanual_ik_test";
    params.controller_manager_update_rate = 200;
    params.update_rate = 200;
    params.node_options = options;
    EXPECT_EQ(controller->init(params), controller_interface::return_type::OK);
    return controller->on_configure(rclcpp_lifecycle::State());
  }

  void assign()
  {
    const auto & joints = controller->joints();
    values.assign(joints.size() * 2, 0.0);
    commands.assign(joints.size() * 5, 0.0);
    std::vector<hardware_interface::LoanedStateInterface> states;
    std::vector<hardware_interface::LoanedCommandInterface> outputs;
    for (size_t i = 0; i < joints.size(); ++i) {
      size_t j = 0;
      for (const auto * iface : {"position", "velocity"}) {
        state_handles.emplace_back(std::make_shared<hardware_interface::StateInterface>(
          joints[i], iface, &values[i * 2 + j++]));
      }
      j = 0;
      for (const auto * iface : {"position", "velocity", "effort", "kp", "kd"}) {
        command_handles.emplace_back(std::make_shared<hardware_interface::CommandInterface>(
          joints[i], iface, &commands[i * 5 + j++]));
      }
    }
    for (const auto & handle : state_handles) {
      states.emplace_back(std::const_pointer_cast<const hardware_interface::StateInterface>(
          handle));
    }
    for (const auto & handle : command_handles) {
      outputs.emplace_back(handle, [] {});
    }
    controller->assign_interfaces(std::move(outputs), std::move(states));
  }
  auto update(double dt = 0.005, const rclcpp::Time & time = rclcpp::Time(0))
  {
    return controller->update(time, rclcpp::Duration::from_seconds(dt));
  }

  PoseTargets moving_target()
  {
    PoseTargets target;
    target.left = controller->left_pose();
    target.right = controller->right_pose();
    target.left->second = Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitZ()) * target.left->second;
    target.right->second = Eigen::AngleAxisd(-0.1, Eigen::Vector3d::UnitZ()) * target.right->second;
    target.sequence = 1;
    return target;
  }

  void expect_hold(const std::vector<double> & previous_commands)
  {
    for (size_t joint_index = 0; joint_index < controller->joints().size(); ++joint_index) {
      EXPECT_DOUBLE_EQ(commands[joint_index * 5], previous_commands[joint_index * 5]);
      EXPECT_DOUBLE_EQ(commands[joint_index * 5 + 1], 0.0);
      EXPECT_DOUBLE_EQ(commands[joint_index * 5 + 2], 0.0);
    }
    EXPECT_TRUE(controller->integrated_velocity().isZero());
    EXPECT_TRUE(controller->acceleration().isZero());
  }

  std::unique_ptr<InspectableIk> controller;
  std::vector<double> values, commands;
  std::vector<hardware_interface::StateInterface::SharedPtr> state_handles;
  std::vector<hardware_interface::CommandInterface::SharedPtr> command_handles;
};

TEST_F(BimanualIkTest, RejectsWrongBaseFrame)
{
  EXPECT_EQ(configure(ArmJoints(), "world"), CallbackReturn::ERROR);
}

TEST_F(BimanualIkTest, RejectsPermutedCspaceJoints)
{
  auto arms = ArmJoints();
  std::swap(arms[0], arms[1]);
  EXPECT_EQ(configure(arms), CallbackReturn::ERROR);
}

TEST_F(BimanualIkTest, RejectsInvalidReferenceTimeout)
{
  EXPECT_EQ(configure(ArmJoints(), "base_link", false, -0.1), CallbackReturn::ERROR);
}

TEST_F(BimanualIkTest, RejectsInvalidPartialReferencePolicy)
{
  EXPECT_EQ(configure(ArmJoints(), "base_link", false, 0.5, {}, "invalid"),
    CallbackReturn::ERROR);
}

TEST_F(BimanualIkTest, RejectsUnknownTrackedJoint)
{
  EXPECT_EQ(configure(ArmJoints(), "base_link", false, 0.5, {"unknown_joint"}),
    CallbackReturn::ERROR);
}

TEST_F(BimanualIkTest, RejectsControlledTrackedJoint)
{
  EXPECT_EQ(configure(ArmJoints(), "base_link", false, 0.5, {"left_joint"}),
    CallbackReturn::ERROR);
}

TEST_F(BimanualIkTest, IntegratorBlendPreservesLowPassPolicy)
{
  ASSERT_EQ(configure(), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  controller->offset_integrator(0.1);
  controller->blend_integrator(0.25);
  const auto expected_position = (controller->measured_position().array() + 0.075).matrix();
  EXPECT_TRUE(controller->integrated_position().isApprox(expected_position));
  EXPECT_TRUE(controller->integrated_velocity().isConstant(0.1875));
}

TEST_F(BimanualIkTest, ActivationHoldsMeasuredStateWithEffortDisabled)
{
  ASSERT_EQ(configure(), CallbackReturn::SUCCESS);
  assign();
  for (size_t i = 0; i < controller->joints().size(); ++i) {
    values[i * 2] = 0.01 * static_cast<double>(i + 1);
  }
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  for (size_t i = 0; i < controller->joints().size(); ++i) {
    EXPECT_DOUBLE_EQ(commands[i * 5], values[i * 2]);
    EXPECT_DOUBLE_EQ(commands[i * 5 + 1], 0.0);
    EXPECT_DOUBLE_EQ(commands[i * 5 + 2], 0.0);
  }
}

class FeedforwardEffortTest : public BimanualIkTest,
  public ::testing::WithParamInterface<std::optional<bool>>
{};

TEST_P(FeedforwardEffortTest, WritesFullInverseDynamicsEffortOnlyWhenEnabled)
{
  ASSERT_EQ(configure(ArmJoints(), "base_link", GetParam()), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);

  PoseTargets target;
  target.left = controller->left_pose();
  target.right = controller->right_pose();
  target.sequence = 1;
  controller->set_target(target);
  controller->offset_integrator(0.2);
  ASSERT_EQ(update(), controller_interface::return_type::OK);

  for (size_t i = 0; i < controller->joints().size(); ++i) {
    const double acceleration = controller->acceleration()(i);
    ASSERT_GT(std::abs(acceleration), 1e-6);
    // Each independent Z-axis joint has Izz + m*r^2 = 0.01 + 1*0.2^2.
    // Gravity and Coriolis torque are zero for this fixture.
    const double expected_effort = GetParam().value_or(true) ? 0.05 * acceleration : 0.0;
    EXPECT_NEAR(commands[i * 5 + 2], expected_effort, 1e-9);
  }
}

INSTANTIATE_TEST_SUITE_P(
  DefaultEnabledAndExplicitSwitch, FeedforwardEffortTest,
  ::testing::Values(std::optional<bool>{}, std::optional<bool>{true}, std::optional<bool>{false}));

TEST_F(BimanualIkTest, ReferenceHandoffsPreserveCommandPosition)
{
  ASSERT_EQ(configure(), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);

  PoseTargets fresh;
  fresh.left = PoseData{Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity()};
  fresh.right = fresh.left;
  fresh.sequence = 1;
  controller->offset_integrator(0.2);
  controller->set_target(fresh);
  ASSERT_EQ(update(0.0), controller_interface::return_type::OK);
  EXPECT_TRUE(controller->integrated_position().isApprox(
      (controller->measured_position().array() + 0.2).matrix()));

  const auto held_commands = commands;
  ASSERT_EQ(update(1.0), controller_interface::return_type::OK);
  expect_hold(held_commands);

  ++*fresh.sequence;
  controller->offset_integrator(0.3);
  controller->set_target(fresh);
  ASSERT_EQ(update(0.0), controller_interface::return_type::OK);
  EXPECT_TRUE(controller->integrated_position().isApprox(
      (controller->measured_position().array() + 0.3).matrix()));
}
TEST_F(BimanualIkTest, DisabledTimeoutAcceptsLatchedReference)
{
  ASSERT_EQ(configure(ArmJoints(), "base_link", false, 0.0), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  PoseTargets target;
  target.left = PoseData{Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity()};
  target.sequence = 1;
  controller->offset_integrator(0.2);
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  const auto previous_commands = commands;
  for (int tick = 0; tick < 200; ++tick) {
    ASSERT_EQ(update(), controller_interface::return_type::OK);
  }
  EXPECT_NE(commands[0], previous_commands[0]);
  EXPECT_FALSE(controller->acceleration().isZero());
}
TEST_F(BimanualIkTest, UpdateHoldsOnTimeoutAndResumesWithoutPositionStep)
{
  ASSERT_EQ(configure(), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  PoseTargets target;
  target.left = controller->left_pose();
  target.right = controller->right_pose();
  target.sequence = 1;
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  const auto previous_commands = commands;

  // Simulate an impedance tracking offset below the existing drift threshold.
  for (size_t i = 0; i < controller->joints().size(); ++i) {
    values[i * 2] = previous_commands[i * 5] - 0.1;
  }
  // Expiry is driven by the update period, without waiting for ROS time.
  ASSERT_EQ(update(1.0), controller_interface::return_type::OK);
  for (int tick = 0; tick < 3; ++tick) {
    ASSERT_EQ(update(), controller_interface::return_type::OK);
    for (size_t i = 0; i < controller->joints().size(); ++i) {
      EXPECT_NEAR(commands[i * 5], previous_commands[i * 5], 1e-10);
      EXPECT_DOUBLE_EQ(commands[i * 5 + 1], 0.0);
      EXPECT_DOUBLE_EQ(commands[i * 5 + 2], 0.0);
    }
  }

  ++*target.sequence;
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  for (size_t i = 0; i < controller->joints().size(); ++i) {
    // This stationary target must not inject the measured 0.1 rad tracking offset.
    EXPECT_NEAR(commands[i * 5], previous_commands[i * 5], 0.01);
  }
}
TEST_F(BimanualIkTest, WatchdogAccumulatesPeriodsAndRequiresNewSequence)
{
  ASSERT_EQ(configure(), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  auto target = moving_target();
  for (int window = 0; window < 2; ++window) {
    SCOPED_TRACE(window);
    controller->set_target(target);
    ASSERT_EQ(update(0.5), controller_interface::return_type::OK);
    EXPECT_FALSE(controller->acceleration().isZero());
    for (const double period : {0.25, 0.0, -0.001, 0.25}) {
      ASSERT_EQ(update(period), controller_interface::return_type::OK);
      EXPECT_FALSE(controller->acceleration().isZero());
    }
    const auto held_commands = commands;
    for (const double period : {0.001, 0.0, -1.0}) {
      ASSERT_EQ(update(period), controller_interface::return_type::OK);
      expect_hold(held_commands);
    }
    ++*target.sequence;
  }
}

TEST_F(BimanualIkTest, UpdateWatchdogUsesPeriodNotRosTime)
{
  ASSERT_EQ(configure(), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  PoseTargets target;
  target.left = controller->left_pose();
  target.right = controller->right_pose();
  target.left->second = Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitZ()) * target.left->second;
  target.right->second = Eigen::AngleAxisd(-0.1, Eigen::Vector3d::UnitZ()) * target.right->second;
  target.sequence = 1;
  controller->set_target(target);
  ASSERT_EQ(update(0.005, rclcpp::Time(100, 0)), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->integrated_velocity().isZero());

  // Forward/backward jumps in update's ROS timestamp do not change reference age.
  ASSERT_EQ(update(0.005, rclcpp::Time(1000, 0)), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->integrated_velocity().isZero());
  ASSERT_EQ(update(0.005, rclcpp::Time(1, 0)), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->integrated_velocity().isZero());
  const auto held_commands = commands;

  // A large period expires the reference even when the timestamp does not advance.
  ASSERT_EQ(update(0.5, rclcpp::Time(1, 0)), controller_interface::return_type::OK);
  EXPECT_TRUE(controller->integrated_velocity().isZero());
  ASSERT_EQ(update(0.005, rclcpp::Time(0)), controller_interface::return_type::OK);
  for (size_t i = 0; i < controller->joints().size(); ++i) {
    EXPECT_DOUBLE_EQ(commands[i * 5], held_commands[i * 5]);
  }
  ++*target.sequence;
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->integrated_velocity().isZero());
}

TEST_F(BimanualIkTest, ActivationResetsWatchdogAge)
{
  ASSERT_EQ(configure(), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  const auto target = moving_target();
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  const auto held_commands = commands;
  ASSERT_EQ(update(1.0), controller_interface::return_type::OK);
  expect_hold(held_commands);
  ASSERT_EQ(controller->on_deactivate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->reference_sequence().has_value());
  EXPECT_DOUBLE_EQ(commands[0], values[0]);
  EXPECT_DOUBLE_EQ(commands[5], values[2]);
  EXPECT_TRUE(controller->acceleration().isZero());
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->acceleration().isZero());
  ASSERT_EQ(update(0.5), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->acceleration().isZero());
  const auto reactivated_commands = commands;
  ASSERT_EQ(update(0.001), controller_interface::return_type::OK);
  expect_hold(reactivated_commands);
}
TEST_F(BimanualIkTest, SubscriptionExpiresAndRearmsOnlyOnValidMessages)
{
  ASSERT_EQ(configure(ArmJoints(), "base_link", false, 0.1), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  auto producer = std::make_shared<rclcpp::Node>("ik_watchdog_test_producer");
  auto publisher = producer->create_publisher<teleop_ros2_interfaces::msg::NamedPoseArray>(
    "/bimanual_ik_test/reference_pose", rclcpp::SensorDataQoS());
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(controller->get_node()->get_node_base_interface());
  executor.add_node(producer);
  const auto wait_for = [&executor](auto predicate) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (std::chrono::steady_clock::now() < deadline) {
        executor.spin_some();
        if (predicate()) {return true;}
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      return false;
    };
  ASSERT_TRUE(wait_for([&publisher]() {return publisher->get_subscription_count() > 0;}));

  teleop_ros2_interfaces::msg::NamedPoseArray msg;
  msg.header.frame_id = "base_link";
  msg.name = {"left", "right"};
  msg.is_valid = {true, true};
  const auto target = moving_target();
  for (const auto & pose : {*target.left, *target.right}) {
    geometry_msgs::msg::Pose reference;
    reference.position.x = pose.first.x();
    reference.position.y = pose.first.y();
    reference.position.z = pose.first.z();
    reference.orientation.x = pose.second.x();
    reference.orientation.y = pose.second.y();
    reference.orientation.z = pose.second.z();
    reference.orientation.w = pose.second.w();
    msg.pose.push_back(reference);
  }
  publisher->publish(msg);
  ASSERT_TRUE(wait_for([this]() {return controller->reference_sequence() > 0;}));
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->integrated_velocity().isZero());
  const auto previous_commands = commands;

  // No more messages: update expires the actual buffer using its period, not wall time.
  ASSERT_EQ(update(0.11), controller_interface::return_type::OK);
  expect_hold(previous_commands);
  for (size_t i = 0; i < controller->joints().size(); ++i) {
    EXPECT_NEAR(commands[i * 5], previous_commands[i * 5], 1e-10);
    EXPECT_DOUBLE_EQ(commands[i * 5 + 1], 0.0);
  }

  auto malformed = msg;
  malformed.is_valid.clear();
  const auto previous_sequence = controller->reference_sequence();
  publisher->publish(malformed);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
  while (std::chrono::steady_clock::now() < deadline) {
    executor.spin_some();
    ASSERT_EQ(update(), controller_interface::return_type::OK);
    EXPECT_EQ(controller->reference_sequence(), previous_sequence);
    expect_hold(previous_commands);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  publisher->publish(msg);
  ASSERT_TRUE(wait_for([this, previous_sequence]() {
      return controller->reference_sequence() > previous_sequence;
    }));
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->integrated_velocity().isZero());
  EXPECT_NE(commands[0], previous_commands[0]);
  EXPECT_NE(commands[5], previous_commands[5]);

  for (const std::string invalid_kind : {"missing", "invalid", "nonfinite", "unset", "tf"}) {
    SCOPED_TRACE(invalid_kind);
    auto invalid = msg;
    if (invalid_kind == "missing") {
      invalid.name.pop_back();
      invalid.pose.pop_back();
      invalid.is_valid.pop_back();
    } else if (invalid_kind == "invalid") {
      invalid.is_valid[1] = false;
    } else if (invalid_kind == "nonfinite") {
      invalid.pose[1].position.x = std::numeric_limits<double>::quiet_NaN();
    } else if (invalid_kind == "unset") {
      invalid.pose[1] = geometry_msgs::msg::Pose();
      invalid.pose[1].orientation.w = 1.0;
    } else {
      invalid.header.frame_id = "unavailable_reference_frame";
    }
    const auto held_commands = commands;
    const auto valid_sequence = controller->reference_sequence();
    publisher->publish(invalid);
    ASSERT_TRUE(wait_for([this, valid_sequence]() {
        return controller->reference_sequence() > valid_sequence;
      }));
    ASSERT_EQ(update(), controller_interface::return_type::OK);
    expect_hold(held_commands);

    const auto invalid_sequence = controller->reference_sequence();
    publisher->publish(msg);
    ASSERT_TRUE(wait_for([this, invalid_sequence]() {
        return controller->reference_sequence() > invalid_sequence;
      }));
    ASSERT_EQ(update(), controller_interface::return_type::OK);
    EXPECT_FALSE(controller->integrated_velocity().isZero());
    EXPECT_NE(commands[0], held_commands[0]);
    EXPECT_NE(commands[5], held_commands[5]);
  }
}

TEST_F(BimanualIkTest, PartialReferencesHoldBothArmsAwayFromActivation)
{
  ASSERT_EQ(configure(), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);

  // Model arms that have moved away from their activation attractor, with a
  // nonzero integrated velocity and a tracking offset below the drift guard.
  controller->offset_integrator(0.2);
  PoseTargets target;
  target.left = controller->left_pose();
  target.right = controller->right_pose();
  target.sequence = 1;
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  const auto held_commands = commands;

  for (const bool lose_left : {false, true}) {
    for (const bool nonfinite : {false, true}) {
      SCOPED_TRACE(lose_left ? "left reference" : "right reference");
      SCOPED_TRACE(nonfinite ? "non-finite" : "missing");
      auto partial = target;
      auto & missing = lose_left ? partial.left : partial.right;
      if (nonfinite) {
        missing->first.x() = std::numeric_limits<double>::quiet_NaN();
      } else {
        missing.reset();
      }
      for (int tick = 0; tick < 20; ++tick) {
        // Keep the valid side streaming: message freshness must not enable a
        // solve with only one arm constrained.
        ++*partial.sequence;
        controller->set_target(partial);
        ASSERT_EQ(update(), controller_interface::return_type::OK);
        for (size_t i = 0; i < controller->joints().size(); ++i) {
          EXPECT_DOUBLE_EQ(commands[i * 5], held_commands[i * 5]);
          EXPECT_DOUBLE_EQ(commands[i * 5 + 1], 0.0);
          EXPECT_DOUBLE_EQ(commands[i * 5 + 2], 0.0);
        }
        EXPECT_TRUE(controller->integrated_velocity().isZero());
      }
    }
  }

  // A complete reference re-arms the solve without snapping the commanded
  // positions back to the measured/activation positions.
  target.left = controller->left_pose();
  target.right = controller->right_pose();
  target.left->second = Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitZ()) * target.left->second;
  target.right->second = Eigen::AngleAxisd(-0.1, Eigen::Vector3d::UnitZ()) * target.right->second;
  *target.sequence += 100;
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  for (size_t i = 0; i < controller->joints().size(); ++i) {
    EXPECT_NEAR(commands[i * 5], held_commands[i * 5], 0.01);
  }
  EXPECT_FALSE(controller->integrated_velocity().isZero());
}
TEST_F(BimanualIkTest, EmptyReferenceIsDistinctFromZeroSequence)
{
  ASSERT_EQ(configure(), CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  const auto initial_commands = commands;
  auto target = moving_target();
  target.sequence.reset();
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  expect_hold(initial_commands);
  target.sequence = 0;
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->integrated_velocity().isZero());
  EXPECT_NE(commands[0], initial_commands[0]);
}

class PartialReferencePolicyTest : public BimanualIkTest,
  public ::testing::WithParamInterface<std::pair<std::string, double>>
{};

TEST_P(PartialReferencePolicyTest, PolicyAndExpiryAreIndependent)
{
  const auto & [policy, timeout] = GetParam();
  ASSERT_EQ(configure(ArmJoints(), "base_link", false, timeout, {}, policy),
    CallbackReturn::SUCCESS);
  assign();
  ASSERT_EQ(controller->on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  auto target = moving_target();
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  const auto previous_commands = commands;
  target.right.reset();
  ++*target.sequence;
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  if (policy == "hold" || (policy == "legacy" && timeout > 0.0)) {
    expect_hold(previous_commands);
  } else {
    EXPECT_FALSE(controller->integrated_velocity().isZero());
    EXPECT_NE(commands[0], previous_commands[0]);
    EXPECT_NE(commands[5], previous_commands[5]);
  }
  if (timeout > 0.0) {
    const auto before_expiry = commands;
    ASSERT_EQ(update(timeout + 0.01), controller_interface::return_type::OK);
    expect_hold(before_expiry);
  }
  target = moving_target();
  target.sequence = 3;
  controller->set_target(target);
  ASSERT_EQ(update(), controller_interface::return_type::OK);
  EXPECT_FALSE(controller->integrated_velocity().isZero());
}

INSTANTIATE_TEST_SUITE_P(
  ExplicitPoliciesWithAndWithoutWatchdog, PartialReferencePolicyTest,
  ::testing::Values(
    std::make_pair(std::string("hold"), 0.0),
    std::make_pair(std::string("hold"), 0.1),
    std::make_pair(std::string("retain"), 0.0),
    std::make_pair(std::string("retain"), 0.1),
    std::make_pair(std::string("legacy"), 0.0),
    std::make_pair(std::string("legacy"), 0.1)));

}  // namespace nvidia::isaac_ros::cumotion_controllers
