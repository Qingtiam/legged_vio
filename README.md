# Legged VIO — Consistent EKF for Quadruped Robot State Estimation

基于**一致性扩展卡尔曼滤波（Consistent EKF / FEJ-EKF）**的四足机器人视觉-惯性-运动学里程计（Visual-Inertial-Kinematic Odometry）状态估计器。本项目为论文研究的 ROS 2 实现，可对接 Gazebo 仿真环境。

## 系统架构

```
┌─────────────┐  ┌──────────────┐  ┌──────────────┐
│  IMU (ω, a) │  │ Joint States │  │   Features   │
│  200 Hz     │  │  100 Hz      │  │   30 Hz      │
└──────┬──────┘  └──────┬───────┘  └──────┬───────┘
       │                │                 │
       ▼                ▼                 ▼
┌──────────────────────────────────────────────────┐
│              LeggedEKF (FEJ-EKF)                  │
│                                                    │
│  State x = (R, p_I, v_I, p_f₁…₂₀, p_c₁…₄)        │
│  Error-state dim = 81                              │
│                                                    │
│  ┌──────────┐  ┌───────────┐  ┌──────────────┐   │
│  │ predict  │  │ updateKin │  │ updateVisual │   │
│  │ (IMU)    │  │ (公式 4)   │  │  (公式 3)    │   │
│  └──────────┘  └───────────┘  └──────────────┘   │
│                                                    │
│  ★ FEJ: 雅可比在首次估计线性化点求导                 │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
              ┌─────────────────┐
              │ /legged_vio/odom │
              │ estimated_traj   │
              │     .txt (TUM)   │
              └─────────────────┘
```

## 状态向量

| 分量 | 符号 | 流形 | 维度 | 说明 |
|------|------|------|------|------|
| IMU 旋转 | **R** | SO(3) | 3×3 | 世界系下 IMU 姿态 |
| IMU 位置 | **p**_I | ℝ³ | 3 | 世界系下 IMU 位置 |
| IMU 速度 | **v**_I | ℝ³ | 3 | 世界系下 IMU 速度 |
| 视觉特征点 | **p**_f | ℝ³×20 | 60 | 静态特征点位置 |
| 足端接触点 | **p**_c | ℝ³×4 | 12 | 四足接触点位置 |

误差状态维度：**81** (3 + 3 + 3 + 60 + 12)

## 运动与观测模型

### 预测 (公式 2) — IMU 运动学

- **Ṙ** = R [ω]×
- **ṗ**_I = **v**_I
- **v̇**_I = R · **a** + **g**

### 视觉更新 (公式 3) — 针孔相机投影

**z**_f = π( **R**_c_in_I · **R**ᵀ · (**p**_f − **p**_I) − **p**_c_in_I ) + **n**_f

### 运动学更新 (公式 4) — 足端接触

**z**_c = **R**ᵀ · (**p**_c − **p**_I) + **n**_c

## 核心创新：Consistent EKF (FEJ)

标准 EKF 在融合足端运动学后，因**状态转移矩阵 Fₖ 与观测雅可比 H 在不同线性化点求导**，会对不可观子空间（全局位置、Yaw）注入虚假信息，导致协方差异常收缩与发散。

本项目采用 **First-Estimates Jacobian (FEJ)** 技术：

| 矩阵 | 标准 EKF | Consistent EKF |
|------|---------|---------------|
| Fₖ 中 **R** | `R_new` (传播后) | `R_prev` (传播前) |
| H_vis 中 **(R, p_I)** | 最新名义值 | `R_fej, p_I_fej` (本步统一) |
| H_vis 中 **p_f** | 最新名义值 | `p_f_fej` (首次估计) |
| H_kin 中 **(R, p_I)** | 最新名义值 | `R_fej, p_I_fej` (本步统一) |
| H_kin 中 **p_c** | 最新名义值 | `p_c_fej` (首次估计) |
| 残差 **z − h(x̂)** | 最新名义值 | **最新名义值 (不变)** |

协方差更新采用 **Joseph 稳定形式**，保证 P 的对称正定性。

## 编译 & 运行

### 前置依赖

- ROS 2 (Humble / Iron / Rolling)
- Eigen3
- colcon

### 编译

```bash
cd ~/ros2_ws
colcon build --symlink-install --packages-select legged_vio
source install/setup.bash
```

### 运行节点

```bash
# 默认保存到 estimated_trajectory.txt
ros2 run legged_vio legged_vio_node

# 自定义轨迹保存路径
ros2 run legged_vio legged_vio_node --ros-args -p trajectory_save_path:=/tmp/my_traj.txt
```

### 话题接口

| 话题 | 类型 | QoS | 方向 |
|------|------|-----|------|
| `/imu` | `sensor_msgs/Imu` | SensorDataQoS | 订阅 |
| `/joint_states` | `sensor_msgs/JointState` | SensorDataQoS | 订阅 |
| `/feature` | `geometry_msgs/PointStamped` | Reliable (10) | 订阅 |
| `/legged_vio/odom` | `nav_msgs/Odometry` | Reliable (10) | 发布 |

## 精度评估

本节点输出 **TUM 格式**轨迹文件 (`timestamp tx ty tz qx qy qz qw`)，可直接用 [evo](https://github.com/MichaelGrupp/evo) 与 Gazebo 真值对比：

```bash
# 绝对轨迹误差 (ATE)
evo_ape tum groundtruth.txt estimated_trajectory.txt --plot --align

# 相对位姿误差 (RPE)
evo_rpe tum groundtruth.txt estimated_trajectory.txt --plot --delta 1.0
```

## 文件结构

```
src/legged_vio/
├── CMakeLists.txt                       # 编译配置
├── package.xml                          # 包依赖 (rclcpp, Eigen3, nav_msgs…)
├── .gitignore
├── README.md
├── include/legged_vio/
│   └── legged_ekf.hpp                   # 状态定义 + Consistent EKF 类声明
└── src/
    ├── legged_ekf.cpp                   # EKF: predict / updateVisual / updateKinematics + FEJ
    └── legged_vio_node.cpp              # ROS 2 节点: 订阅/发布/轨迹保存
```

## 参考文献

- Huang, G. P., Mourikis, A. I., & Roumeliotis, S. I. (2008). *A First-Estimates Jacobian EKF for Improving SLAM Consistency.*
- Hesch, J. A., Kottas, D. G., Bowman, S. L., & Roumeliotis, S. I. (2014). *Consistency Analysis and Improvement of Vision-aided Inertial Navigation.*
- Solà, J. (2017). *Quaternion kinematics for the error-state Kalman filter.*
