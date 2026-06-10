#include "legged_vio/legged_ekf.hpp"

#include <cmath>
#include <iostream>

namespace legged_vio
{

// ============================================================================
//  Math helpers
// ============================================================================

Eigen::Matrix3d LeggedEKF::skew(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d S;
  // clang-format off
  S <<    0.0, -v.z(),  v.y(),
        v.z(),    0.0, -v.x(),
       -v.y(),  v.x(),    0.0;
  // clang-format on
  return S;
}

Eigen::Matrix3d LeggedEKF::expSO3(const Eigen::Vector3d & phi)
{
  const double angle = phi.norm();
  if (angle < 1e-12) {
    return Eigen::Matrix3d::Identity() + skew(phi);
  }
  const Eigen::Vector3d axis = phi / angle;
  const double sin_a = std::sin(angle);
  const double cos_a = std::cos(angle);
  const Eigen::Matrix3d S = skew(axis);
  return Eigen::Matrix3d::Identity() + sin_a * S + (1.0 - cos_a) * S * S;
}

// ============================================================================
//  Pinhole projection & Jacobian
// ============================================================================

Eigen::Vector2d LeggedEKF::project(const Eigen::Vector3d & p_cam) const
{
  const double inv_z = 1.0 / p_cam.z();
  return Eigen::Vector2d(
      fx_ * p_cam.x() * inv_z + cx_,
      fy_ * p_cam.y() * inv_z + cy_);
}

Eigen::Matrix<double, 2, 3> LeggedEKF::projectionJacobian(
    const Eigen::Vector3d & p_cam) const
{
  const double X = p_cam.x(), Y = p_cam.y(), Z = p_cam.z();
  const double inv_z  = 1.0 / Z;
  const double inv_z2 = inv_z * inv_z;

  Eigen::Matrix<double, 2, 3> J;
  J << fx_ * inv_z,     0.0,        -fx_ * X * inv_z2,
            0.0,    fy_ * inv_z,    -fy_ * Y * inv_z2;
  return J;
}

// ============================================================================
//  Constructor & configuration
// ============================================================================

LeggedEKF::LeggedEKF()
{
  P_.setIdentity();
  P_ *= 0.01;

  // FEJ 存储初始化为零矩阵 / 未设置状态
  p_f_fej_.setZero();
  p_c_fej_.setZero();
  fej_feature_set_.reset();
  fej_contact_set_.reset();
}

void LeggedEKF::setImuNoise(double sigma_gyro, double sigma_accel)
{
  sigma_gyro_  = sigma_gyro;
  sigma_accel_ = sigma_accel;
}

void LeggedEKF::setVisualNoise(double sigma_px)
{
  sigma_visual_ = sigma_px;
}

void LeggedEKF::setKinematicNoise(double sigma_kin)
{
  sigma_kinematic_ = sigma_kin;
}

void LeggedEKF::setCameraIntrinsics(double fx, double fy, double cx, double cy)
{
  fx_ = fx;  fy_ = fy;  cx_ = cx;  cy_ = cy;
}

void LeggedEKF::setCameraExtrinsics(const Eigen::Matrix3d & R_c_in_I,
                                    const Eigen::Vector3d & p_c_in_I)
{
  R_c_in_I_ = R_c_in_I;
  p_c_in_I_ = p_c_in_I;
}

void LeggedEKF::initCovariance(double sigma_r, double sigma_p, double sigma_v,
                               double sigma_f, double sigma_c)
{
  P_.setZero();
  P_.block<kDimR, kDimR>(0, 0) = Eigen::Matrix3d::Identity() * sigma_r * sigma_r;
  P_.block<kDimP, kDimP>(kDimR, kDimR) =
      Eigen::Matrix3d::Identity() * sigma_p * sigma_p;
  P_.block<kDimV, kDimV>(kDimR + kDimP, kDimR + kDimP) =
      Eigen::Matrix3d::Identity() * sigma_v * sigma_v;
  for (int i = 0; i < kMaxFeatures; ++i) {
    int idx = featureIndex(i);
    P_.block<3, 3>(idx, idx) = Eigen::Matrix3d::Identity() * sigma_f * sigma_f;
  }
  for (int i = 0; i < kNumFeet; ++i) {
    int idx = contactIndex(i);
    P_.block<3, 3>(idx, idx) = Eigen::Matrix3d::Identity() * sigma_c * sigma_c;
  }
}

// ============================================================================
//  FEJ linearisation-point management (Consistent EKF 核心)
// ============================================================================

void LeggedEKF::commitFejPose()
{
  // 在当前时间步内，将所有更新的 H 矩阵统一在此线性化点求导
  R_fej_   = state_.R;
  p_I_fej_ = state_.p_I;
}

bool LeggedEKF::ensureFejFeature(int feat_id)
{
  if (fej_feature_set_[feat_id]) {
    return false;   // 已有 FEJ 值，无需重复设置
  }
  // 首次观测到此特征 → 记录其 "first estimate"
  p_f_fej_.col(feat_id) = state_.p_f.col(feat_id);
  fej_feature_set_.set(feat_id);
  return true;
}

bool LeggedEKF::ensureFejContact(int leg_id)
{
  if (fej_contact_set_[leg_id]) {
    return false;   // 已有 FEJ 值
  }
  // 首次检测到接触 → 记录其 "first estimate"
  p_c_fej_.col(leg_id) = state_.p_c.col(leg_id);
  fej_contact_set_.set(leg_id);
  return true;
}

// ============================================================================
//  boxplus — 将误差状态修正量 ⊞ 到名义状态上
// ============================================================================

void LeggedEKF::boxplus(const Eigen::Matrix<double, kStateDim, 1> & dx)
{
  // δθ → SO(3) 流形更新:  R ← R · Exp(δθ)
  const Eigen::Vector3d dtheta = dx.segment<kDimR>(0);
  state_.R = state_.R * expSO3(dtheta);

  // δp, δv → 向量加法
  state_.p_I += dx.segment<kDimP>(kDimR);
  state_.v_I += dx.segment<kDimV>(kDimR + kDimP);

  // δp_f 逐特征更新 (仅已激活特征)
  for (int i = 0; i < kMaxFeatures; ++i) {
    if (state_.feature_active[i]) {
      state_.p_f.col(i) += dx.segment<3>(featureIndex(i));
    }
  }

  // δp_c 逐接触点更新 (仅处于接触状态的腿)
  for (int i = 0; i < kNumFeet; ++i) {
    if (state_.contact_active[i]) {
      state_.p_c.col(i) += dx.segment<3>(contactIndex(i));
    }
  }
}

// ============================================================================
//  EKF prediction — 公式 (2), 含 Consistent EKF (FEJ) 修正
//
//  FEJ 要点: F_k 必须在传播前的名义状态 x̂_{k|k} 处求导，
//           即使用 R_prev (而非传播后的 state_.R)。
// ============================================================================

void LeggedEKF::predict(double dt, const Eigen::Vector3d & ang_vel,
                        const Eigen::Vector3d & linear_acc)
{
  // ---- 1. 名义状态递推 ---------------------------------------------------
  // 保存传播前的状态，用于下面的 F_k (FEJ) 计算
  const Eigen::Matrix3d R_prev = state_.R;
  const Eigen::Vector3d p_prev = state_.p_I;
  const Eigen::Vector3d v_prev = state_.v_I;

  const Eigen::Vector3d acc_w = R_prev * linear_acc + g_;

  state_.R   = state_.R * expSO3(ang_vel * dt);
  state_.v_I += acc_w * dt;
  state_.p_I += state_.v_I * dt + 0.5 * acc_w * dt * dt;
  // p_f, p_c 静态，名义值不变

  // ---- 2. Consistent EKF: 锁定本时间步的观测 FEJ 位姿 -------------------
  //     后续所有 updateVisual / updateKinematics 中的 H 矩阵，
  //     其机器人位姿部分统一在此线性化点 (传播后、更新前) 求导。
  commitFejPose();

  // ---- 3. 误差状态协方差递推 (F_k 使用 FEJ 线性化点 = R_prev) -----------
  const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();

  // F_k 中的 [ω]× 使用 IMU 测量值，不涉及状态量，无需 FEJ 修正
  const Eigen::Matrix3d skew_omega = skew(ang_vel);

  // ★ Consistent EKF (FEJ) Adjustment:
  //   ∂(δv̇)/∂(δθ) = −R · [a]×  中的 R 必须使用传播前的名义值 R_prev，
  //   而不能使用传播后的 state_.R。这样 F_k 的线性化点与 P_k 的定义点
  //   保持一致，避免在不可观子空间 (yaw, 全局位置) 注入虚假信息。
  const Eigen::Matrix3d R_feja = R_prev * skew(linear_acc);

  // F_k = I₈₁ + F_c · dt
  Eigen::Matrix<double, kStateDim, kStateDim> F_k;
  F_k.setIdentity();

  // 核心 IMU 块 (9×9) — 全部在 x̂_{k|k} (即 R_prev, p_prev, v_prev) 求导
  F_k.block<3, 3>(0, 0) = I3 - skew_omega * dt;    // ∂δθ_{k+1}/∂δθ_k
  F_k.block<3, 3>(3, 6) = I3 * dt;                  // ∂δp_{k+1}/∂δv_k
  F_k.block<3, 3>(6, 0) = -R_feja * dt;             // ∂δv_{k+1}/∂δθ_k
  // 特征 / 接触对角块保持 I (已在 setIdentity 中)，非对角块为零

  // Q_d: 连续噪声离散化
  const double sg2_dt = sigma_gyro_  * sigma_gyro_  * dt;
  const double sa2_dt = sigma_accel_ * sigma_accel_ * dt;
  const double eps_dt = 1e-8 * dt;

  Eigen::Matrix<double, kStateDim, kStateDim> Q_d;
  Q_d.setZero();
  Q_d.block<3, 3>(0, 0) = I3 * sg2_dt;   // 陀螺仪噪声 → δθ
  Q_d.block<3, 3>(6, 6) = I3 * sa2_dt;   // 加速度计噪声 → δv
  for (int i = 0; i < kMaxFeatures; ++i) {
    Q_d.block<3, 3>(featureIndex(i), featureIndex(i)) = I3 * eps_dt;
  }
  for (int i = 0; i < kNumFeet; ++i) {
    Q_d.block<3, 3>(contactIndex(i), contactIndex(i)) = I3 * eps_dt;
  }

  // P = F_k · P · F_kᵀ + Q_d
  P_ = F_k * P_ * F_k.transpose() + Q_d;

  // 抑制未使用变量的编译器警告 (p_prev, v_prev 在当前 F_k 中未直接引用，
  // 但保留以备今后高阶离散化使用)
  (void)p_prev;
  (void)v_prev;
}

// ============================================================================
//  applyUpdate — 通用 EKF 更新 (Joseph 稳定形式)
// ============================================================================

void LeggedEKF::applyUpdate(const Eigen::MatrixXd & H,
                            const Eigen::VectorXd & r,
                            const Eigen::MatrixXd & R_noise)
{
  // 1. Innovation covariance  S = H·P·Hᵀ + R_noise
  Eigen::MatrixXd S = H * P_ * H.transpose() + R_noise;

  // 2. Kalman gain  K = P·Hᵀ · S⁻¹
  Eigen::MatrixXd K = P_ * H.transpose() * S.inverse();

  // 3. Error-state correction  dx = K · r
  Eigen::Matrix<double, kStateDim, 1> dx = K * r;

  // 4. Covariance update — Joseph stabilised form
  Eigen::Matrix<double, kStateDim, kStateDim> I_kh =
      Eigen::Matrix<double, kStateDim, kStateDim>::Identity() - K * H;
  P_ = I_kh * P_ * I_kh.transpose() + K * R_noise * K.transpose();

  // 5. Nominal-state update (⊞)
  boxplus(dx);
}

// ============================================================================
//  Visual feature update — 公式 (3)  +  Consistent EKF (FEJ) Adjustment
//
//  观测模型:  z_f = π( R_c_in_I · R^T · (p_f − p_I) − p_c_in_I ) + n_f
//
//  ★ FEJ: 观测预测 z_pred 使用「最新名义状态」，保证残差精度；
//         雅可比 H   使用「FEJ 线性化点」  ，保证一致性。
//         两者采用的 R, p_I, p_f 不同，详见下方注释。
// ============================================================================

void LeggedEKF::updateVisual(
    const std::vector<std::pair<int, Eigen::Vector2d>> & measurements)
{
  if (measurements.empty()) return;

  // ---- 位姿的 FEJ 线性化点 (本时间步统一) --------------------------------
  const Eigen::Matrix3d R_T_fej   = R_fej_.transpose();       // (R_fej)^T
  const Eigen::Matrix3d R_cam_fej = R_c_in_I_ * R_T_fej;      // R_cI · (R_fej)^T

  // ---- 位姿的最新名义值 (用于残差预测) ----------------------------------
  const Eigen::Matrix3d R_T_cur = state_.R.transpose();
  const Eigen::Matrix3d R_cam_cur = R_c_in_I_ * R_T_cur;

  // 视觉噪声 R_vis = σ_px² · I₂
  const double var_vis = sigma_visual_ * sigma_visual_;
  Eigen::Matrix2d R_vis = Eigen::Matrix2d::Identity() * var_vis;

  for (const auto & [feat_id, uv_meas] : measurements)
  {
    if (feat_id < 0 || feat_id >= kMaxFeatures) continue;

    // ====================================================================
    //  (a) 观测预测 — 使用最新名义状态 (state_.R, state_.p_I, state_.p_f)
    // ====================================================================
    const Eigen::Vector3d p_f_w = state_.p_f.col(feat_id);
    const Eigen::Vector3d p_f_cam =
        R_cam_cur * (p_f_w - state_.p_I) - p_c_in_I_;

    if (p_f_cam.z() <= 1e-6) continue;   // 深度检验

    const Eigen::Vector2d uv_pred = project(p_f_cam);
    Eigen::Vector2d r = uv_meas - uv_pred;   // 观测残差

    // ====================================================================
    //  (b) 雅可比 H — 使用 FEJ 线性化点 (R_fej, p_I_fej, p_f_fej)
    //
    //      ★ Consistent EKF (FEJ) Adjustment:
    //        这里涉及的旋转 R、特征 p_f 均替换为它们的 first estimate，
    //        保证观测雅可比与状态转移矩阵 F_k 的线性化点完全一致，
    //        从而保持不可观子空间的维度不变。
    // ====================================================================

    // 确保该特征具备 FEJ 值（首次观测时 snapshots 当前名义值）
    ensureFejFeature(feat_id);
    const Eigen::Vector3d p_f_fej_w = p_f_fej_.col(feat_id);

    // 计算 FEJ 线性化点下的相机系坐标，用于构造雅可比中的中间变量
    const Eigen::Vector3d p_f_cam_fej =
        R_cam_fej * (p_f_fej_w - p_I_fej_) - p_c_in_I_;

    if (p_f_cam_fej.z() <= 1e-6) continue;

    // J_proj = ∂π/∂p_cam  在 FEJ 点求导
    const Eigen::Matrix<double, 2, 3> J_proj =
        projectionJacobian(p_f_cam_fej);

    // v_imu = R^T · (p_f − p_I)  ← 使用 FEJ 值
    const Eigen::Vector3d v_imu_fej = R_T_fej * (p_f_fej_w - p_I_fej_);

    // H_θ = J_proj · R_c_in_I · [v_imu_fej]×
    const Eigen::Matrix<double, 2, 3> H_theta =
        J_proj * R_c_in_I_ * skew(v_imu_fej);

    // H_p = J_proj · (−R_c_in_I · R_fej^T) = −J_proj · R_cam_fej
    const Eigen::Matrix<double, 2, 3> H_p = -J_proj * R_cam_fej;

    // H_f = J_proj · R_c_in_I · R_fej^T = J_proj · R_cam_fej
    const Eigen::Matrix<double, 2, 3> H_f = J_proj * R_cam_fej;

    // ---- 组装 H (2×81) --------------------------------------------------
    Eigen::Matrix<double, 2, kStateDim> H;
    H.setZero();
    H.block<2, 3>(0, 0) = H_theta;
    H.block<2, 3>(0, 3) = H_p;
    // ∂z/∂δv = 0
    H.block<2, 3>(0, featureIndex(feat_id)) = H_f;
    // ∂z/∂δp_c = 0

    // ---- 执行 EKF 更新 --------------------------------------------------
    applyUpdate(H, r, R_vis);
    state_.feature_active.set(feat_id);
  }
}

// ============================================================================
//  腿部运动学接触更新 — 公式 (4)  +  Consistent EKF (FEJ) Adjustment
//
//  观测模型:  z_c = R^T · (p_c − p_I) + n_c
//
//  ★ FEJ: 与视觉更新相同策略 — 残差用最新态，雅可比用 FEJ 线性化点。
// ============================================================================

void LeggedEKF::updateKinematics(int leg_id, const Eigen::Vector3d & z_c_measured)
{
  if (leg_id < 0 || leg_id >= kNumFeet) return;

  // ---- 位姿的 FEJ 线性化点 (本时间步统一) --------------------------------
  const Eigen::Matrix3d R_T_fej = R_fej_.transpose();

  // ---- 位姿的最新名义值 (用于残差预测) ----------------------------------
  const Eigen::Matrix3d R_T_cur = state_.R.transpose();

  // ====================================================================
  //  (a) 观测预测 — 使用最新名义状态 (state_.R, state_.p_I, state_.p_c)
  // ====================================================================
  const Eigen::Vector3d p_c_w = state_.p_c.col(leg_id);
  const Eigen::Vector3d z_c_pred = R_T_cur * (p_c_w - state_.p_I);
  Eigen::Vector3d r = z_c_measured - z_c_pred;

  // ====================================================================
  //  (b) 雅可比 H — 使用 FEJ 线性化点 (R_fej, p_I_fej, p_c_fej)
  //
  //      ★ Consistent EKF (FEJ) Adjustment:
  //        R 和 p_c 均使用各自的 first estimate，保证观测雅可比与
  //        状态转移矩阵 F_k 采用一致线性化点，防止滤波器不一致。
  // ====================================================================

  // 确保该接触点具备 FEJ 值（首次检测到接触时 snapshots 当前名义值）
  ensureFejContact(leg_id);
  const Eigen::Vector3d p_c_fej_w = p_c_fej_.col(leg_id);

  // z_c 预测值在 FEJ 点的表示 (用于 H_θ 计算)
  const Eigen::Vector3d z_c_fej = R_T_fej * (p_c_fej_w - p_I_fej_);

  // H_θ = [R_fej^T · (p_c_fej − p_I_fej)]× = [z_c_fej]×
  const Eigen::Matrix3d H_theta = skew(z_c_fej);

  // H_p = −R_fej^T
  const Eigen::Matrix3d H_p = -R_T_fej;

  // H_c = R_fej^T
  const Eigen::Matrix3d H_c = R_T_fej;

  // ---- 组装 H (3×81) ----------------------------------------------------
  Eigen::Matrix<double, 3, kStateDim> H;
  H.setZero();
  H.block<3, 3>(0, 0) = H_theta;
  H.block<3, 3>(0, 3) = H_p;
  // ∂z/∂δv = 0
  // ∂z/∂δp_f = 0
  H.block<3, 3>(0, contactIndex(leg_id)) = H_c;

  // ---- 运动学噪声协方差 R_kin = σ_kin² · I₃ ----------------------------
  const double var_kin = sigma_kinematic_ * sigma_kinematic_;
  Eigen::Matrix3d R_kin = Eigen::Matrix3d::Identity() * var_kin;

  // ---- 执行 EKF 更新 ----------------------------------------------------
  applyUpdate(H, r, R_kin);
  state_.contact_active.set(leg_id);
}

}  // namespace legged_vio
