#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>

#include <Eigen/Geometry>

#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "legged_vio/legged_ekf.hpp"

namespace legged_vio
{

/**
 * @brief ROS 2 node that runs the consistent EKF for legged-robot VIO.
 *
 * Subscriptions:
 *   - /imu           (sensor_msgs::msg::Imu)          — IMU @ SensorDataQoS
 *   - /joint_states  (sensor_msgs::msg::JointState)   — joints @ SensorDataQoS
 *   - /feature       (geometry_msgs::msg::PointStamped) — visual features
 *
 * Publishers:
 *   - /legged_vio/odom  (nav_msgs::msg::Odometry)  — estimated pose & velocity
 *
 * Output:
 *   - TUM-format trajectory file (for evo / rpg_trajectory_evaluation)
 */
class LeggedVioNode : public rclcpp::Node
{
public:
  explicit LeggedVioNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("legged_vio_node", options)
  {
    // ---- ROS 2 参数 -------------------------------------------------------
    this->declare_parameter<std::string>(
        "trajectory_save_path", "estimated_trajectory.txt");

    // ---- QoS --------------------------------------------------------------
    rclcpp::SensorDataQoS sensor_qos;
    rclcpp::QoS feature_qos(rclcpp::KeepLast(10));
    feature_qos.reliable();

    // ---- Subscribers ------------------------------------------------------
    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
      "imu", sensor_qos,
      std::bind(&LeggedVioNode::imuCallback, this, std::placeholders::_1));
    RCLCPP_INFO(this->get_logger(), "Subscribed to /imu");

    joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
      "joint_states", sensor_qos,
      std::bind(&LeggedVioNode::jointStateCallback, this, std::placeholders::_1));
    RCLCPP_INFO(this->get_logger(), "Subscribed to /joint_states");

    feature_sub_ = this->create_subscription<geometry_msgs::msg::PointStamped>(
      "feature", feature_qos,
      std::bind(&LeggedVioNode::featureCallback, this, std::placeholders::_1));
    RCLCPP_INFO(this->get_logger(), "Subscribed to /feature");

    // ---- Publisher: 里程计 -------------------------------------------------
    odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>(
        "legged_vio/odom", rclcpp::QoS(10));
    RCLCPP_INFO(this->get_logger(), "Publishing odometry on /legged_vio/odom");

    // ---- Prediction timer (200 Hz) ----------------------------------------
    const int prediction_hz = 200;
    prediction_timer_ = this->create_wall_timer(
      std::chrono::microseconds(1000000 / prediction_hz),
      std::bind(&LeggedVioNode::predictionTimerCallback, this));

    // ---- EKF initialisation -----------------------------------------------
    ekf_.setImuNoise(0.01, 0.1);
    ekf_.setVisualNoise(1.5);
    ekf_.setKinematicNoise(0.02);
    ekf_.initCovariance(0.1, 0.5, 1.0, 2.0, 0.05);

    last_imu_time_ = this->now();

    // ---- 轨迹文件 -----------------------------------------------------------
    std::string traj_path;
    this->get_parameter("trajectory_save_path", traj_path);
    traj_file_.open(traj_path, std::ios::out | std::ios::trunc);
    if (traj_file_.is_open()) {
      traj_file_ << std::fixed << std::setprecision(9);
      RCLCPP_INFO(this->get_logger(),
                  "Trajectory file opened: %s", traj_path.c_str());
    } else {
      RCLCPP_ERROR(this->get_logger(),
                   "Failed to open trajectory file: %s", traj_path.c_str());
    }

    RCLCPP_INFO(this->get_logger(),
                "LeggedVioNode initialised. State dim = %d", kStateDim);
  }

  ~LeggedVioNode() override
  {
    if (traj_file_.is_open()) {
      traj_file_.close();
      RCLCPP_INFO(this->get_logger(), "Trajectory file closed.");
    }
  }

private:
  // ====================================================================
  //  Odometry 发布  &  轨迹记录
  // ====================================================================

  /**
   * @brief Publish current EKF state as a nav_msgs/Odometry message and
   *        append one line to the TUM trajectory file.
   *
   * Called whenever the EKF state has been updated (prediction or
   * correction), so the output reflects the latest estimate.
   */
  void publishOdometryAndTrajectory(const rclcpp::Time & stamp)
  {
    const State & s = ekf_.state();

    // ---- 构造 Odometry 消息 ------------------------------------------------
    nav_msgs::msg::Odometry odom_msg;
    odom_msg.header.stamp    = stamp;
    odom_msg.header.frame_id = "world";       // 世界系
    odom_msg.child_frame_id  = "base_link";   // IMU / 本体

    // 位置
    odom_msg.pose.pose.position.x = s.p_I.x();
    odom_msg.pose.pose.position.y = s.p_I.y();
    odom_msg.pose.pose.position.z = s.p_I.z();

    // 姿态: rotation matrix → quaternion
    Eigen::Quaterniond q(s.R);
    odom_msg.pose.pose.orientation.w = q.w();
    odom_msg.pose.pose.orientation.x = q.x();
    odom_msg.pose.pose.orientation.y = q.y();
    odom_msg.pose.pose.orientation.z = q.z();

    // 线速度
    odom_msg.twist.twist.linear.x = s.v_I.x();
    odom_msg.twist.twist.linear.y = s.v_I.y();
    odom_msg.twist.twist.linear.z = s.v_I.z();
    // 角速度保持 0 (IMU 读数不在 nominal state 中) — 可后续扩展

    // 协方差占位 (未填充)
    // pose.covariance 和 twist.covariance 全部置零, 表示不确定

    odom_pub_->publish(odom_msg);

    // ---- 写入 TUM 格式轨迹行 -----------------------------------------------
    //  TUM format:  timestamp tx ty tz qx qy qz qw
    if (traj_file_.is_open()) {
      traj_file_ << std::fixed << std::setprecision(9)
                 << stamp.seconds() << " "
                 << s.p_I.x() << " "
                 << s.p_I.y() << " "
                 << s.p_I.z() << " "
                 << q.x() << " "
                 << q.y() << " "
                 << q.z() << " "
                 << q.w() << "\n";
    }
  }

  // ====================================================================
  //  IMU callback — 驱动 EKF 预测
  // ====================================================================
  void imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg)
  {
    rclcpp::Time t_now = msg->header.stamp;
    double dt = (t_now - last_imu_time_).seconds();

    if (dt <= 0.0 || dt > 0.1) {
      last_imu_time_ = t_now;
      return;
    }

    Eigen::Vector3d acc(
      msg->linear_acceleration.x,
      msg->linear_acceleration.y,
      msg->linear_acceleration.z);
    Eigen::Vector3d ang_vel(
      msg->angular_velocity.x,
      msg->angular_velocity.y,
      msg->angular_velocity.z);

    ekf_.predict(dt, ang_vel, acc);
    last_imu_time_ = t_now;

    // EKF 状态更新完成 → 发布 odometry & 记录轨迹
    publishOdometryAndTrajectory(t_now);
  }

  // ====================================================================
  //  JointState callback — 触发运动学更新 (公式 4)
  // ====================================================================
  void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    // TODO: 实际部署时替换为正运动学求解器，得到各足端的 z_c_measured。
    (void)msg;

    // 示例 — 仅展示接口调用方式:
    //   Eigen::Vector3d foot_pos = forwardKinematics(leg_id, joint_angles);
    //   ekf_.updateKinematics(leg_id, foot_pos);
    //   publishOdometryAndTrajectory(msg->header.stamp);
  }

  // ====================================================================
  //  Feature callback — 触发视觉更新 (公式 3)
  // ====================================================================
  void featureCallback(const geometry_msgs::msg::PointStamped::SharedPtr msg)
  {
    // TODO: 实际部署时从自定义消息中提取 feature_id 和像素坐标 (u,v)。
    (void)msg;

    // 示例 — 仅展示接口调用方式:
    //   std::vector<std::pair<int, Eigen::Vector2d>> measurements;
    //   measurements.emplace_back(feature_id, Eigen::Vector2d(u, v));
    //   ekf_.updateVisual(measurements);
    //   publishOdometryAndTrajectory(msg->header.stamp);
  }

  // ====================================================================
  //  预测定时器回调 (备用)
  // ====================================================================
  void predictionTimerCallback()
  {
    // 异常检测 / 超时处理。正常运行时 IMU 回调已驱动预测。
  }

  // ====================================================================
  //  成员变量
  // ====================================================================
  LeggedEKF ekf_;

  // Subscribers
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr feature_sub_;

  // Publisher
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;

  // Timer
  rclcpp::TimerBase::SharedPtr prediction_timer_;
  rclcpp::Time last_imu_time_;

  // Trajectory file
  std::ofstream traj_file_;
};

}  // namespace legged_vio

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<legged_vio::LeggedVioNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
