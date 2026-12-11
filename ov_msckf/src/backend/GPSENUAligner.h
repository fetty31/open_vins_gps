#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <vector>

namespace ov_gtsam_backend {

/**
 * @brief Solves the 4-DoF rigid alignment (yaw psi around Z + 3D translation) between
 *        the local ENU frame (E) and the OpenVINS/GTSAM world frame (G):
 *
 *            p_G = Rz(psi) * p_E + p_EinG
 *
 *        Purely geometric for external initialization prior to feeding GPSFactor / GPSFactorArm into GTSAM.
 */
class GpsEnuAligner {
public:
  struct Options {
    int init_min_meas = 10;                 // Minimum paired samples before attempting alignment
    int init_max_pairs = 50;                // Sliding buffer cap to bound VIO drift across the window
    double init_min_baseline = 5.0;         // Minimum max pairwise XY excursion [m]
    double init_min_excursion = 0.5;        // Minimum smaller eigenvalue of 2D XY position covariance [m^2]
    double noise_floor = 0.5;               // Minimum GPS 1-sigma noise floor [m]
    double baseline_consistency_tol = 0.15; // Max relative difference between VIO and GPS XY baselines [%]
    double resid_to_baseline_tol = 0.25;    // Max post-fit RMSE relative to baseline
  };

  struct Pair {
    double timestamp = 0.0;
    Eigen::Vector3d p_ANTinG = Eigen::Vector3d::Zero(); // Antenna position in VIO/GTSAM frame G
    Eigen::Vector3d meas_ENU = Eigen::Vector3d::Zero(); // GPS measurement in local ENU frame E
    Eigen::Matrix3d cov = Eigen::Matrix3d::Identity();  // 3x3 GPS covariance in ENU
  };

  struct Result {
    bool valid = false;
    double psi = 0.0;                                 // Yaw angle E -> G [rad]
    Eigen::Vector3d p_EinG = Eigen::Vector3d::Zero(); // Origin of ENU expressed in G [m]
    double resid_rms = 0.0;                           // Post-fit inlier RMSE [m]
    double baseline = 0.0;                            // Max XY baseline used in fit [m]
    double sigma_psi = 0.0;                           // Estimated 1-sigma yaw uncertainty [rad]
    double sigma_pos = 0.0;                           // Estimated 1-sigma translation uncertainty [m]
    int num_inliers = 0;

    /// Rigid transform T_G_from_E mapping points/poses from ENU (E) into VIO/GTSAM frame (G)
    gtsam::Pose3 T_G_from_E() const {
      return gtsam::Pose3(gtsam::Rot3::Rz(psi), gtsam::Point3(p_EinG));
    }

    /// Inverse rigid transform T_E_from_G mapping points/poses from VIO/GTSAM frame (G) into ENU (E)
    gtsam::Pose3 T_E_from_G() const {
      return T_G_from_E().inverse();
    }

    /// Transform an ENU GPS point into the VIO/GTSAM frame G
    Eigen::Vector3d enuToG(const Eigen::Vector3d &p_E) const {
      return rotZ(psi) * p_E + p_EinG;
    }

    /// Transform a point in VIO/GTSAM frame G into ENU
    Eigen::Vector3d gToEnu(const Eigen::Vector3d &p_G) const {
      return rotZ(psi).transpose() * (p_G - p_EinG);
    }

    /// Rotate a 3x3 ENU covariance matrix into frame G
    Eigen::Matrix3d rotateCovEtoG(const Eigen::Matrix3d &cov_E) const {
      Eigen::Matrix3d R = rotZ(psi);
      return R * cov_E * R.transpose();
    }

    /// Rotate a 3x3 covariance matrix from frame G into ENU
    Eigen::Matrix3d rotateCovGtoE(const Eigen::Matrix3d &cov_G) const {
      Eigen::Matrix3d R = rotZ(psi);
      return R.transpose() * cov_G * R;
    }
  };

  GpsEnuAligner() = default;

  explicit GpsEnuAligner(const Options &options) : options_(options) {
    if (options_.init_max_pairs < options_.init_min_meas) {
      options_.init_max_pairs = options_.init_min_meas;
    }
  }

  /// Reset accumulated pairs and clear any locked alignment
  void reset() {
    pairs_.clear();
    result_ = Result{};
  }

  bool isAligned() const { return result_.valid; }
  const Result &result() const { return result_; }
  size_t numPairs() const { return pairs_.size(); }

  /**
   * @brief Feed a synchronized (pose in G, GPS in ENU) pair and attempt to solve 4-DoF alignment.
   * @param timestamp   Measurement timestamp [s]
   * @param T_ItoG      IMU pose in frame G at timestamp
   * @param p_ANTinI    GPS antenna lever arm in IMU body frame [m]
   * @param meas_ENU    GPS position in local ENU frame [m]
   * @param cov_ENU     3x3 GPS covariance in ENU [m^2]
   * @return True once alignment succeeds (and stays true on subsequent calls until reset())
   */
  bool addMeasurement(double timestamp,
                      const gtsam::Pose3 &T_ItoG,
                      const Eigen::Vector3d &p_ANTinI,
                      const Eigen::Vector3d &meas_ENU,
                      const Eigen::Matrix3d &cov_ENU = Eigen::Matrix3d::Identity()) {
    if (result_.valid) {
      return true;
    }

    Pair pair;
    pair.timestamp = timestamp;
    pair.p_ANTinG = T_ItoG.translation() + T_ItoG.rotation().matrix() * p_ANTinI;
    pair.meas_ENU = meas_ENU;
    pair.cov = cov_ENU;
    pairs_.push_back(pair);

    while (static_cast<int>(pairs_.size()) > options_.init_max_pairs) {
      pairs_.pop_front();
    }

    return trySolve();
  }

  /**
   * @brief Closed-form 4-DoF alignment (yaw + 3D translation) with iterative median outlier rejection:
   *            p_G[i] ~= Rz(psi) * z_E[i] + p_EinG
   */
  static void hornAlign4DoF(const std::vector<Eigen::Vector3d> &p_G,
                            const std::vector<Eigen::Vector3d> &z_E,
                            double sigma_gps,
                            double &psi,
                            Eigen::Vector3d &p_EinG,
                            std::vector<bool> &inliers,
                            double &resid_rms) {
    auto solve_once = [&](const std::vector<int> &idx, double &psi_out, Eigen::Vector3d &p_out) {
      Eigen::Vector3d mean_G = Eigen::Vector3d::Zero();
      Eigen::Vector3d mean_E = Eigen::Vector3d::Zero();
      for (int i : idx) {
        mean_G += p_G[i];
        mean_E += z_E[i];
      }
      mean_G /= static_cast<double>(idx.size());
      mean_E /= static_cast<double>(idx.size());

      double cross_sum = 0.0;
      double dot_sum = 0.0;
      for (int i : idx) {
        Eigen::Vector3d xg = p_G[i] - mean_G;
        Eigen::Vector3d xe = z_E[i] - mean_E;
        cross_sum += xe(0) * xg(1) - xe(1) * xg(0);
        dot_sum += xg(0) * xe(0) + xg(1) * xe(1);
      }
      psi_out = std::atan2(cross_sum, dot_sum);
      p_out = mean_G - rotZ(psi_out) * mean_E;
    };

    std::vector<int> idx_all(p_G.size());
    for (size_t i = 0; i < p_G.size(); i++) {
      idx_all[i] = static_cast<int>(i);
    }
    solve_once(idx_all, psi, p_EinG);

    // Iterative outlier rejection using median residual (breakdown point 0.5)
    std::vector<int> idx_inliers = idx_all;
    inliers.assign(p_G.size(), true);
    for (int iter = 0; iter < 5; iter++) {
      std::vector<double> resid(p_G.size());
      for (size_t i = 0; i < p_G.size(); i++) {
        resid[i] = (p_G[i] - (rotZ(psi) * z_E[i] + p_EinG)).norm();
      }
      std::vector<double> resid_sorted = resid;
      std::sort(resid_sorted.begin(), resid_sorted.end());
      size_t mid = resid_sorted.size() / 2;
      double median = (resid_sorted.size() % 2 == 1)
                          ? resid_sorted[mid]
                          : 0.5 * (resid_sorted[mid - 1] + resid_sorted[mid]);
      double thresh = std::max(3.0 * std::max(sigma_gps, 1e-3), 5.0 * median);

      std::vector<int> idx_next;
      std::vector<bool> inliers_next(p_G.size(), true);
      for (size_t i = 0; i < p_G.size(); i++) {
        if (resid[i] <= thresh) {
          idx_next.push_back(static_cast<int>(i));
        } else {
          inliers_next[i] = false;
        }
      }
      if (idx_next.size() < 3 || idx_next == idx_inliers) {
        inliers = inliers_next;
        break;
      }
      idx_inliers = idx_next;
      inliers = inliers_next;
      solve_once(idx_inliers, psi, p_EinG);
    }

    double sum_sq = 0.0;
    int cnt = 0;
    for (size_t i = 0; i < p_G.size(); i++) {
      if (inliers[i]) {
        sum_sq += (p_G[i] - (rotZ(psi) * z_E[i] + p_EinG)).squaredNorm();
        cnt++;
      }
    }
    resid_rms = (cnt > 0) ? std::sqrt(sum_sq / cnt) : 0.0;
  }

private:
  static Eigen::Matrix3d rotZ(double yaw) {
    double c = std::cos(yaw);
    double s = std::sin(yaw);
    Eigen::Matrix3d R;
    R << c, -s, 0.0,
         s,  c, 0.0,
         0.0, 0.0, 1.0;
    return R;
  }

  bool trySolve() {
    if (static_cast<int>(pairs_.size()) < options_.init_min_meas) {
      return false;
    }

    // 1. Max pairwise XY baseline in VIO frame
    double baseline = 0.0;
    for (size_t i = 0; i < pairs_.size(); i++) {
      for (size_t j = i + 1; j < pairs_.size(); j++) {
        baseline = std::max(baseline, (pairs_[i].p_ANTinG.head<2>() - pairs_[j].p_ANTinG.head<2>()).norm());
      }
    }
    if (baseline < options_.init_min_baseline) {
      return false;
    }

    // 2. Scale/drift consistency check between VIO baseline and GPS ENU baseline
    double baseline_gps = 0.0;
    for (size_t i = 0; i < pairs_.size(); i++) {
      for (size_t j = i + 1; j < pairs_.size(); j++) {
        baseline_gps = std::max(baseline_gps, (pairs_[i].meas_ENU.head<2>() - pairs_[j].meas_ENU.head<2>()).norm());
      }
    }
    if (std::abs(baseline - baseline_gps) > options_.baseline_consistency_tol * std::max(baseline, baseline_gps)) {
      return false;
    }

    // 3. 2D XY covariance minimum eigenvalue check (ensures non-degenerate horizontal motion)
    Eigen::Vector2d mean_xy = Eigen::Vector2d::Zero();
    for (const auto &p : pairs_) {
      mean_xy += p.p_ANTinG.head<2>();
    }
    mean_xy /= static_cast<double>(pairs_.size());

    Eigen::Matrix2d cov_xy = Eigen::Matrix2d::Zero();
    for (const auto &p : pairs_) {
      Eigen::Vector2d d = p.p_ANTinG.head<2>() - mean_xy;
      cov_xy += d * d.transpose();
    }
    cov_xy /= static_cast<double>(pairs_.size());
    double tr = cov_xy.trace();
    double det = cov_xy.determinant();
    double min_eig = tr / 2.0 - std::sqrt(std::max(0.0, tr * tr / 4.0 - det));
    if (min_eig < options_.init_min_excursion) {
      return false;
    }

    // 4. Filter out points sitting too close to the XY centroid (pure yaw noise)
    double xy_excl_thresh = std::max(3.0 * options_.noise_floor, 0.1 * baseline);
    std::vector<size_t> idx_yaw;
    for (size_t i = 0; i < pairs_.size(); i++) {
      if ((pairs_[i].p_ANTinG.head<2>() - mean_xy).norm() > xy_excl_thresh) {
        idx_yaw.push_back(i);
      }
    }
    if (idx_yaw.size() < 3) {
      return false;
    }

    // 5. Solve closed-form 4-DoF Horn alignment
    std::vector<Eigen::Vector3d> p_G, z_E;
    double sigma_gps = 0.0;
    for (size_t i : idx_yaw) {
      p_G.push_back(pairs_[i].p_ANTinG);
      z_E.push_back(pairs_[i].meas_ENU);
      sigma_gps += std::sqrt(pairs_[i].cov.trace() / 3.0);
    }
    sigma_gps /= static_cast<double>(idx_yaw.size());

    double psi = 0.0;
    Eigen::Vector3d p_EinG = Eigen::Vector3d::Zero();
    std::vector<bool> inliers_sub;
    double resid_rms = 0.0;
    hornAlign4DoF(p_G, z_E, sigma_gps, psi, p_EinG, inliers_sub, resid_rms);

    if (resid_rms > options_.resid_to_baseline_tol * baseline) {
      return false;
    }

    int n_inliers = static_cast<int>(std::count(inliers_sub.begin(), inliers_sub.end(), true));
    if (n_inliers < 3) {
      return false;
    }

    // 6. Estimate post-fit transform uncertainty
    double d_centroid = 0.0;
    for (const auto &p : pairs_) {
      d_centroid += (p.p_ANTinG - p_EinG).norm();
    }
    d_centroid /= static_cast<double>(pairs_.size());

    double sigma_eff = std::max(resid_rms, options_.noise_floor);
    constexpr double kInflate = 3.0;
    double sigma_psi2 = kInflate * std::pow(sigma_eff / std::max(baseline, 1e-3), 2);
    double sigma_p2 = kInflate * (std::pow(sigma_eff, 2) / static_cast<double>(n_inliers) +
                                  sigma_psi2 * d_centroid * d_centroid);

    result_.valid = true;
    result_.psi = psi;
    result_.p_EinG = p_EinG;
    result_.resid_rms = resid_rms;
    result_.baseline = baseline;
    result_.sigma_psi = std::sqrt(sigma_psi2);
    result_.sigma_pos = std::sqrt(sigma_p2);
    result_.num_inliers = n_inliers;

    pairs_.clear();
    return true;
  }

  Options options_;
  std::deque<Pair> pairs_;
  Result result_;
};

} // namespace ov_gtsam_backend