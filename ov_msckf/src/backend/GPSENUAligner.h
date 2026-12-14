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
 */
class GpsEnuAligner {
public:
  struct Options {
    int init_min_meas = 15;                 // Minimum paired samples before attempting alignment
    int init_max_pairs = 60;                // Sliding buffer cap to bound VIO drift across the window
    double init_min_baseline = 8.0;         // Minimum XY trajectory span [m] for yaw observability
    double noise_floor = 0.5;               // Minimum GPS 1-sigma noise floor [m]
    double baseline_consistency_tol = 0.15; // Max relative scale/drift mismatch between VIO and GPS XY spans [%]
    double resid_to_baseline_tol = 0.20;    // Max post-fit RMSE relative to baseline
  };

  struct Pair {
    Eigen::Vector3d p_ANTinG = Eigen::Vector3d::Zero(); // Antenna position in VIO/GTSAM frame G
    Eigen::Vector3d meas_ENU = Eigen::Vector3d::Zero(); // GPS measurement in local ENU frame E
    double sigma = 0.5;                                 // Scalar 1-sigma GPS noise [m]
  };

  struct Result {
    bool valid = false;
    double psi = 0.0;                                 // Yaw angle E -> G [rad]
    Eigen::Vector3d p_EinG = Eigen::Vector3d::Zero(); // Origin of ENU expressed in G [m]
    double resid_rms = 0.0;                           // Post-fit inlier RMSE [m]
    double baseline = 0.0;                            // XY span used in fit [m]
    double sigma_psi = 0.0;                           // Estimated 1-sigma yaw uncertainty [rad]
    double sigma_pos = 0.0;                           // Estimated 1-sigma translation uncertainty at centroid [m]
    int num_inliers = 0;

    gtsam::Pose3 T_G_from_E() const {
      return gtsam::Pose3(gtsam::Rot3::Rz(psi), gtsam::Point3(p_EinG));
    }

    gtsam::Pose3 T_E_from_G() const {
      return T_G_from_E().inverse();
    }

    Eigen::Vector3d enuToG(const Eigen::Vector3d &p_E) const {
      return rotZ(psi) * p_E + p_EinG;
    }

    Eigen::Vector3d gToEnu(const Eigen::Vector3d &p_G) const {
      return rotZ(psi).transpose() * (p_G - p_EinG);
    }

    Eigen::Matrix3d rotateCovEtoG(const Eigen::Matrix3d &cov_E) const {
      const Eigen::Matrix3d R = rotZ(psi);
      return R * cov_E * R.transpose();
    }

    Eigen::Matrix3d rotateCovGtoE(const Eigen::Matrix3d &cov_G) const {
      const Eigen::Matrix3d R = rotZ(psi);
      return R.transpose() * cov_G * R;
    }
  };

  GpsEnuAligner() = default;

  explicit GpsEnuAligner(const Options &options) : options_(options) {
    if (options_.init_max_pairs < options_.init_min_meas) {
      options_.init_max_pairs = options_.init_min_meas;
    }
  }

  void reset() {
    pairs_.clear();
    result_ = Result{};
  }

  bool isAligned() const { return result_.valid; }
  const Result &result() const { return result_; }
  size_t numPairs() const { return pairs_.size(); }

  /**
   * @brief Feed a synchronized (pose in G, GPS in ENU) pair and attempt to solve 4-DoF alignment.
   */
  bool addMeasurement(const gtsam::Pose3 &T_ItoG,
                      const Eigen::Vector3d &p_ANTinI,
                      const Eigen::Vector3d &meas_ENU,
                      const Eigen::Matrix3d &cov_ENU = Eigen::Matrix3d::Identity()) {
    if (result_.valid) {
      return true;
    }

    Pair pair;
    pair.p_ANTinG = T_ItoG.translation() + T_ItoG.rotation().matrix() * p_ANTinI;
    pair.meas_ENU = meas_ENU;
    pair.sigma = std::max(options_.noise_floor, std::sqrt(cov_ENU.trace() / 3.0));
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
        const Eigen::Vector3d xg = p_G[i] - mean_G;
        const Eigen::Vector3d xe = z_E[i] - mean_E;
        cross_sum += xe(0) * xg(1) - xe(1) * xg(0);
        dot_sum += xg(0) * xe(0) + xg(1) * xe(1);
      }
      psi_out = std::atan2(cross_sum, dot_sum);
      p_out = mean_G - rotZ(psi_out) * mean_E;
    };

    std::vector<int> idx_inliers(p_G.size());
    for (size_t i = 0; i < p_G.size(); ++i) {
      idx_inliers[i] = static_cast<int>(i);
    }
    solve_once(idx_inliers, psi, p_EinG);

    inliers.assign(p_G.size(), true);
    std::vector<double> resid(p_G.size());

    for (int iter = 0; iter < 5; ++iter) {
      for (size_t i = 0; i < p_G.size(); ++i) {
        resid[i] = (p_G[i] - (rotZ(psi) * z_E[i] + p_EinG)).norm();
      }
      std::vector<double> sorted = resid;
      const size_t mid = sorted.size() / 2;
      std::nth_element(sorted.begin(), sorted.begin() + mid, sorted.end());
      const double median = sorted[mid];
      const double thresh = std::max(3.0 * std::max(sigma_gps, 1e-3), 5.0 * median);

      std::vector<int> idx_next;
      std::vector<bool> inliers_next(p_G.size(), false);
      for (size_t i = 0; i < p_G.size(); ++i) {
        if (resid[i] <= thresh) {
          idx_next.push_back(static_cast<int>(i));
          inliers_next[i] = true;
        }
      }
      if (idx_next.size() < 3 || idx_next == idx_inliers) {
        inliers = std::move(inliers_next);
        break;
      }
      idx_inliers = std::move(idx_next);
      inliers = std::move(inliers_next);
      solve_once(idx_inliers, psi, p_EinG);
    }

    double sum_sq = 0.0;
    int cnt = 0;
    for (size_t i = 0; i < p_G.size(); ++i) {
      if (inliers[i]) {
        sum_sq += (p_G[i] - (rotZ(psi) * z_E[i] + p_EinG)).squaredNorm();
        ++cnt;
      }
    }
    resid_rms = (cnt > 0) ? std::sqrt(sum_sq / cnt) : 0.0;
  }

private:
  static Eigen::Matrix3d rotZ(double yaw) {
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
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

    // 1. O(N) XY trajectory span check (2 * max distance from XY centroid)
    Eigen::Vector2d mean_G_xy = Eigen::Vector2d::Zero();
    Eigen::Vector2d mean_E_xy = Eigen::Vector2d::Zero();
    for (const auto &p : pairs_) {
      mean_G_xy += p.p_ANTinG.head<2>();
      mean_E_xy += p.meas_ENU.head<2>();
    }
    mean_G_xy /= static_cast<double>(pairs_.size());
    mean_E_xy /= static_cast<double>(pairs_.size());

    double max_r_G = 0.0;
    double max_r_E = 0.0;
    for (const auto &p : pairs_) {
      max_r_G = std::max(max_r_G, (p.p_ANTinG.head<2>() - mean_G_xy).norm());
      max_r_E = std::max(max_r_E, (p.meas_ENU.head<2>() - mean_E_xy).norm());
    }
    const double baseline_G = 2.0 * max_r_G;
    const double baseline_E = 2.0 * max_r_E;

    if (baseline_G < options_.init_min_baseline) {
      return false;
    }

    // 2. Scale / drift consistency between VIO and GPS XY spans
    const double max_span = std::max(baseline_G, baseline_E);
    if (std::abs(baseline_G - baseline_E) > options_.baseline_consistency_tol * max_span) {
      return false;
    }

    // 3. Solve closed-form 4-DoF Horn alignment over all buffered pairs
    std::vector<Eigen::Vector3d> p_G, z_E;
    p_G.reserve(pairs_.size());
    z_E.reserve(pairs_.size());
    double sigma_gps = 0.0;
    for (const auto &p : pairs_) {
      p_G.push_back(p.p_ANTinG);
      z_E.push_back(p.meas_ENU);
      sigma_gps += p.sigma;
    }
    sigma_gps /= static_cast<double>(pairs_.size());

    double psi = 0.0;
    Eigen::Vector3d p_EinG = Eigen::Vector3d::Zero();
    std::vector<bool> inliers;
    double resid_rms = 0.0;
    hornAlign4DoF(p_G, z_E, sigma_gps, psi, p_EinG, inliers, resid_rms);

    // 4. Post-fit quality gates
    const int n_inliers = static_cast<int>(std::count(inliers.begin(), inliers.end(), true));
    if (n_inliers < 3 || resid_rms > options_.resid_to_baseline_tol * baseline_G) {
      return false;
    }

    // 5. Post-fit transform uncertainty evaluated at the trajectory centroid
    const double sigma_eff = std::max(resid_rms, options_.noise_floor);
    constexpr double kInflate = 3.0;
    const double sigma_psi = std::sqrt(kInflate) * (sigma_eff / std::max(baseline_G, 1e-3));
    const double sigma_pos = std::sqrt(kInflate) * (sigma_eff / std::sqrt(static_cast<double>(n_inliers)));

    result_.valid = true;
    result_.psi = psi;
    result_.p_EinG = p_EinG;
    result_.resid_rms = resid_rms;
    result_.baseline = baseline_G;
    result_.sigma_psi = sigma_psi;
    result_.sigma_pos = sigma_pos;
    result_.num_inliers = n_inliers;

    pairs_.clear();
    return true;
  }

  Options options_;
  std::deque<Pair> pairs_;
  Result result_;
};

} // namespace ov_gtsam_backend