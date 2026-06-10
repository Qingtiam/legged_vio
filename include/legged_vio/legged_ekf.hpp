#ifndef LEGGED_VIO__LEGGED_EKF_HPP_
#define LEGGED_VIO__LEGGED_EKF_HPP_

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <bitset>
#include <cstdint>
#include <utility>
#include <vector>

namespace legged_vio
{

/// Maximum number of feature points tracked in the state vector.
constexpr int kMaxFeatures = 20;
/// Number of feet / contact points (quadruped).
constexpr int kNumFeet = 4;

/// Error-state dimension constants.
constexpr int kDimR = 3;                    ///< Rotation error δθ ∈ so(3)
constexpr int kDimP = 3;                    ///< Position error δp
constexpr int kDimV = 3;                    ///< Velocity error δv
constexpr int kDimF = 3 * kMaxFeatures;     ///< Feature point errors  (3×20=60)
constexpr int kDimC = 3 * kNumFeet;         ///< Contact point errors  (3×4=12)
constexpr int kStateDim = kDimR + kDimP + kDimV + kDimF + kDimC;  // = 81

constexpr int kCoreDim = kDimR + kDimP + kDimV;   // = 9
constexpr int kFeatureStart = kCoreDim;            // = 9
constexpr int kContactStart = kCoreDim + kDimF;    // = 69

/// Convenience: map feature / contact id → error-state index.
inline int featureIndex(int id) { return kFeatureStart + 3 * id; }
inline int contactIndex(int id) { return kContactStart + 3 * id; }

/**
 * @brief Nominal state of the legged VIO estimator.
 */
struct State
{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Matrix3d R   = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_I = Eigen::Vector3d::Zero();
  Eigen::Vector3d v_I = Eigen::Vector3d::Zero();

  Eigen::Matrix<double, 3, kMaxFeatures> p_f;
  std::bitset<kMaxFeatures> feature_active;

  Eigen::Matrix<double, 3, kNumFeet> p_c;
  std::bitset<kNumFeet> contact_active;

  State() { p_f.setZero(); p_c.setZero(); }
};

/**
 * @brief Consistent EKF estimator with First-Estimates Jacobian (FEJ).
 *
 * The standard EKF produces inconsistency when the same state variable
 * (e.g. R, p_f, p_c) is used at different linearisation points in F_k
 * and H.  This artificially injects information into the unobservable
 * subspace (global position & yaw), causing covariance shrinkage and
 * state drift.
 *
 * **FEJ strategy** (Huang et al. 2008; Hesch et al. 2014):
 *   - F_k is evaluated at x̂_{k|k} (pre-propagation state).
 *   - H for ALL updates within one time step shares the SAME robot-pose
 *     linearisation point x̂_{k+1|k} (post-propagation, pre-update).
 *   - Each feature / contact uses its own FIRST estimate — the position
 *     stored when it was first activated — and never updates it.
 *
 * This guarantees that the observability matrix retains the correct
 * null-space dimension, keeping yaw and global position unobservable
 * when no absolute measurements are available.
 */
class LeggedEKF
{
public:
  LeggedEKF();

  // ---- Configuration --------------------------------------------------
  void initCovariance(double sigma_r, double sigma_p, double sigma_v,
                      double sigma_f, double sigma_c);
  void setImuNoise(double sigma_gyro, double sigma_accel);
  void setVisualNoise(double sigma_px);
  void setKinematicNoise(double sigma_kin);
  void setCameraIntrinsics(double fx, double fy, double cx, double cy);
  void setCameraExtrinsics(const Eigen::Matrix3d & R_c_in_I,
                           const Eigen::Vector3d & p_c_in_I);

  // ---- Accessors -------------------------------------------------------
  const State & state() const { return state_; }
  State & state() { return state_; }
  const Eigen::Matrix<double, kStateDim, kStateDim> & cov() const { return P_; }

  // ---- Core EKF steps --------------------------------------------------

  /// IMU-driven propagation (prediction).
  void predict(double dt, const Eigen::Vector3d & ang_vel,
               const Eigen::Vector3d & linear_acc);

  /// Visual-feature batch update (公式 3).
  void updateVisual(
      const std::vector<std::pair<int, Eigen::Vector2d>> & measurements);

  /// Leg-kinematics contact update (公式 4).
  void updateKinematics(int leg_id, const Eigen::Vector3d & z_c_measured);

private:
  // ---- Math helpers ----------------------------------------------------
  static Eigen::Matrix3d skew(const Eigen::Vector3d & v);
  static Eigen::Matrix3d expSO3(const Eigen::Vector3d & phi);

  /// Apply error-state correction dx to the nominal state (⊞).
  void boxplus(const Eigen::Matrix<double, kStateDim, 1> & dx);

  /// Pinhole projection π: R³ → R².
  Eigen::Vector2d project(const Eigen::Vector3d & p_cam) const;

  /// Projection Jacobian ∂π/∂p_cam  [2×3].
  Eigen::Matrix<double, 2, 3> projectionJacobian(
      const Eigen::Vector3d & p_cam) const;

  /**
   * @brief Set FEJ linearisation point for robot pose to the current
   *        nominal state.  Called once per time step after propagation,
   *        before processing any updates.
   */
  void commitFejPose();

  /**
   * @brief Ensure a feature has an FEJ linearisation point.
   * @return true if this is the first time the feature was observed
   *         (FEJ value was just snapshotted).
   */
  bool ensureFejFeature(int feat_id);

  /**
   * @brief Ensure a contact has an FEJ linearisation point.
   * @return true if this is the first time the contact was established.
   */
  bool ensureFejContact(int leg_id);

  // ---- Internal EKF update for a single H / r / R_noise ----------------
  void applyUpdate(const Eigen::MatrixXd & H,
                   const Eigen::VectorXd & r,
                   const Eigen::MatrixXd & R_noise);

  // ======================================================================
  //  State
  // ======================================================================
  State state_;                                          ///< Nominal state
  Eigen::Matrix<double, kStateDim, kStateDim> P_;        ///< Error covariance

  // ---- FEJ linearisation-point storage (Consistent EKF) ----------------
  //
  // Robot pose FEJ: snapshot of (R, p_I) taken AFTER propagation and
  // BEFORE any updates in the current time step.  All update Jacobians
  // within one time step share these identical values.
  //
  // Feature / contact FEJ: snapshot taken the first time a feature or
  // contact is activated.  Each landmark stores its OWN first estimate,
  // which is NEVER updated — preserving the correct null-space structure.
  //
  Eigen::Matrix3d R_fej_   = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_I_fej_ = Eigen::Vector3d::Zero();

  Eigen::Matrix<double, 3, kMaxFeatures> p_f_fej_;
  std::bitset<kMaxFeatures> fej_feature_set_;

  Eigen::Matrix<double, 3, kNumFeet> p_c_fej_;
  std::bitset<kNumFeet> fej_contact_set_;

  // ======================================================================
  //  Parameters
  // ======================================================================
  Eigen::Vector3d g_ = Eigen::Vector3d(0.0, 0.0, -9.81);

  double sigma_gyro_  = 0.01;
  double sigma_accel_ = 0.1;

  double fx_ = 400.0, fy_ = 400.0, cx_ = 320.0, cy_ = 240.0;

  Eigen::Matrix3d R_c_in_I_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_c_in_I_ = Eigen::Vector3d(0.1, 0.0, 0.05);

  double sigma_visual_    = 1.5;
  double sigma_kinematic_ = 0.02;
};

}  // namespace legged_vio

#endif  // LEGGED_VIO__LEGGED_EKF_HPP_
