#ifndef OV_MSCKF_GTSAM_BACKEND_FIXEDLAG_OPTIONS_H
#define OV_MSCKF_GTSAM_BACKEND_FIXEDLAG_OPTIONS_H

#include <Eigen/Eigen>
#include <cstdlib>
#include <gtsam/geometry/Point3.h>
#include <gtsam/nonlinear/ISAM2Params.h>
#include <memory>
#include <string>
#include <vector>

#include "backend/utils/GpsEnuAligner.h"

#include "utils/opencv_yaml_parse.h"
#include "utils/print.h"

namespace ov_gtsam_backend {

/**
 * @brief Options for GTSAM Fixed-Lag Backend
 */
struct BackendOptions {

  // Top-level backend settings
  bool enabled = true;
  double lag_seconds = 5.0;

  // iSAM2 solver configuration
  double isam2_relinearize_threshold = 0.01;
  int isam2_relinearize_skip = 1;
  bool isam2_enable_relinearization = true;
  bool isam2_evaluate_nonlinear_error = false;
  gtsam::ISAM2Params::Factorization isam2_factorization = gtsam::ISAM2Params::QR;
  bool isam2_find_unused_factor_slots = true;

  // IMU Preintegration configuration
  double imu_gravity = 9.81;
  double imu_min_integration_dt = 1.0e-4;
  double imu_acc_covariance = 1.0e-3;
  double imu_gyro_covariance = 1.0e-4;
  double imu_integration_covariance = 1.0e-8;
  double imu_bias_acc_covariance = 1.0e-5;
  double imu_bias_gyro_covariance = 1.0e-5;

  // Noise Models (Diagonal Sigmas)
  // Pose3 tangent order: [rot_x, rot_y, rot_z, pos_x, pos_y, pos_z]
  Eigen::Matrix<double, 6, 1> prior_pose_sigmas =
      (Eigen::Matrix<double, 6, 1>() << 0.01, 0.01, 0.01, 0.05, 0.05, 0.05).finished();
  Eigen::Vector3d prior_vel_sigmas = Eigen::Vector3d(0.1, 0.1, 0.1);
  // Bias order: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
  Eigen::Matrix<double, 6, 1> prior_bias_sigmas =
      (Eigen::Matrix<double, 6, 1>() << 1.0e-3, 1.0e-3, 1.0e-3, 1.0e-4, 1.0e-4, 1.0e-4).finished();
  Eigen::Matrix<double, 6, 1> rel_pose_sigmas =
      (Eigen::Matrix<double, 6, 1>() << 0.01, 0.01, 0.01, 0.02, 0.02, 0.02).finished();
  Eigen::Vector3d gps_sigmas = Eigen::Vector3d(0.5, 0.5, 1.0);

  double rel_pose_covariance_scale = 1.0; // scale factor applied to relative poses covariance

  // GPS Factor & Synchronization configuration
  bool gps_active = true;
  double gps_max_time_diff = 0.05;
  bool gps_use_lever_arm = true;
  gtsam::Point3 gps_body_P_antenna = gtsam::Point3(0.0, 0.0, 0.0);

  // GPS-ENU Aligner configuration
  GpsEnuAligner::Options gps_aligner_config;
  bool gps_alignment_online = false;

  // Debugging & Fault Diagnostics
  bool debug_dump_graph_on_exception = true;
  std::string debug_dump_dir = "/tmp/open_vins_gps";
  std::string debug_dump_filename = "debug_graph.dot";

  /// Nice print function of what parameters we have loaded
  void print(const std::shared_ptr<ov_core::YamlParser> &parser = nullptr) {
    if (parser != nullptr) {
      // Top-level (gtsam_backend:)
      parser->parse_external("relative_config_gtsam", "gtsam_backend", "enabled", enabled, false);
      parser->parse_external("relative_config_gtsam", "gtsam_backend", "lag_seconds", lag_seconds, false);

      // iSAM2 (isam2:)
      parser->parse_external("relative_config_gtsam", "isam2", "relinearize_threshold", isam2_relinearize_threshold, false);
      parser->parse_external("relative_config_gtsam", "isam2", "relinearize_skip", isam2_relinearize_skip, false);
      parser->parse_external("relative_config_gtsam", "isam2", "enable_relinearization", isam2_enable_relinearization, false);
      parser->parse_external("relative_config_gtsam", "isam2", "evaluate_nonlinear_error", isam2_evaluate_nonlinear_error, false);
      parser->parse_external("relative_config_gtsam", "isam2", "find_unused_factor_slots", isam2_find_unused_factor_slots, false);

      std::string factorization_str = "QR";
      parser->parse_external("relative_config_gtsam", "isam2", "factorization", factorization_str, false);
      if (factorization_str == "QR" || factorization_str == "qr") {
        isam2_factorization = gtsam::ISAM2Params::QR;
      } else if (factorization_str == "CHOLESKY" || factorization_str == "cholesky") {
        isam2_factorization = gtsam::ISAM2Params::CHOLESKY;
      } else {
        PRINT_ERROR(RED "invalid iSAM2 factorization: %s\n" RESET, factorization_str.c_str());
        PRINT_ERROR(RED "please select a valid factorization: QR, CHOLESKY\n" RESET);
        std::exit(EXIT_FAILURE);
      }

      // IMU Preintegration (imu:)
      parser->parse_external("relative_config_gtsam", "imu", "gravity", imu_gravity, false);
      parser->parse_external("relative_config_gtsam", "imu", "min_integration_dt", imu_min_integration_dt, false);
      parser->parse_external("relative_config_gtsam", "imu", "acc_covariance", imu_acc_covariance, false);
      parser->parse_external("relative_config_gtsam", "imu", "gyro_covariance", imu_gyro_covariance, false);
      parser->parse_external("relative_config_gtsam", "imu", "integration_covariance", imu_integration_covariance, false);
      parser->parse_external("relative_config_gtsam", "imu", "bias_acc_covariance", imu_bias_acc_covariance, false);
      parser->parse_external("relative_config_gtsam", "imu", "bias_gyro_covariance", imu_bias_gyro_covariance, false);

      // Noise Models (noise_models:)
      std::vector<double> tmp_vec6(6);
      std::vector<double> tmp_vec3(3);

      tmp_vec6 = {prior_pose_sigmas(0), prior_pose_sigmas(1), prior_pose_sigmas(2),
                  prior_pose_sigmas(3), prior_pose_sigmas(4), prior_pose_sigmas(5)};
      parser->parse_external("relative_config_gtsam", "noise_models", "prior_pose_sigmas", tmp_vec6, false);
      if (tmp_vec6.size() != 6) {
        PRINT_ERROR(RED "invalid prior_pose_sigmas size: %zu (expected 6)\n" RESET, tmp_vec6.size());
        std::exit(EXIT_FAILURE);
      }
      prior_pose_sigmas << tmp_vec6.at(0), tmp_vec6.at(1), tmp_vec6.at(2),
                           tmp_vec6.at(3), tmp_vec6.at(4), tmp_vec6.at(5);

      tmp_vec3 = {prior_vel_sigmas(0), prior_vel_sigmas(1), prior_vel_sigmas(2)};
      parser->parse_external("relative_config_gtsam", "noise_models", "prior_vel_sigmas", tmp_vec3, false);
      if (tmp_vec3.size() != 3) {
        PRINT_ERROR(RED "invalid prior_vel_sigmas size: %zu (expected 3)\n" RESET, tmp_vec3.size());
        std::exit(EXIT_FAILURE);
      }
      prior_vel_sigmas << tmp_vec3.at(0), tmp_vec3.at(1), tmp_vec3.at(2);

      tmp_vec6 = {prior_bias_sigmas(0), prior_bias_sigmas(1), prior_bias_sigmas(2),
                  prior_bias_sigmas(3), prior_bias_sigmas(4), prior_bias_sigmas(5)};
      parser->parse_external("relative_config_gtsam", "noise_models", "prior_bias_sigmas", tmp_vec6, false);
      if (tmp_vec6.size() != 6) {
        PRINT_ERROR(RED "invalid prior_bias_sigmas size: %zu (expected 6)\n" RESET, tmp_vec6.size());
        std::exit(EXIT_FAILURE);
      }
      prior_bias_sigmas << tmp_vec6.at(0), tmp_vec6.at(1), tmp_vec6.at(2),
                           tmp_vec6.at(3), tmp_vec6.at(4), tmp_vec6.at(5);

      tmp_vec6 = {rel_pose_sigmas(0), rel_pose_sigmas(1), rel_pose_sigmas(2),
                  rel_pose_sigmas(3), rel_pose_sigmas(4), rel_pose_sigmas(5)};
      parser->parse_external("relative_config_gtsam", "noise_models", "rel_pose_sigmas", tmp_vec6, false);
      if (tmp_vec6.size() != 6) {
        PRINT_ERROR(RED "invalid rel_pose_sigmas size: %zu (expected 6)\n" RESET, tmp_vec6.size());
        std::exit(EXIT_FAILURE);
      }
      rel_pose_sigmas << tmp_vec6.at(0), tmp_vec6.at(1), tmp_vec6.at(2),
                         tmp_vec6.at(3), tmp_vec6.at(4), tmp_vec6.at(5);

      tmp_vec3 = {gps_sigmas(0), gps_sigmas(1), gps_sigmas(2)};
      parser->parse_external("relative_config_gtsam", "noise_models", "gps_sigmas", tmp_vec3, false);
      if (tmp_vec3.size() != 3) {
        PRINT_ERROR(RED "invalid gps_sigmas size: %zu (expected 3)\n" RESET, tmp_vec3.size());
        std::exit(EXIT_FAILURE);
      }
      gps_sigmas << tmp_vec3.at(0), tmp_vec3.at(1), tmp_vec3.at(2);

      parser->parse_external("relative_config_gtsam", "noise_models", "rel_pose_covariance_scale", rel_pose_covariance_scale, false);

      // GPS (gps:)
      parser->parse_external("relative_config_gtsam", "gps", "active", gps_active, false);
      parser->parse_external("relative_config_gtsam", "gps", "max_time_diff", gps_max_time_diff, false);
      parser->parse_external("relative_config_gtsam", "gps", "use_lever_arm", gps_use_lever_arm, false);
      tmp_vec3 = {gps_body_P_antenna.x(), gps_body_P_antenna.y(), gps_body_P_antenna.z()};
      parser->parse_external("relative_config_gtsam", "gps", "body_P_antenna", tmp_vec3, false);
      if (tmp_vec3.size() != 3) {
        PRINT_ERROR(RED "invalid body_P_antenna size: %zu (expected 3)\n" RESET, tmp_vec3.size());
        std::exit(EXIT_FAILURE);
      }
      gps_body_P_antenna = gtsam::Point3(tmp_vec3.at(0), tmp_vec3.at(1), tmp_vec3.at(2));

      // GPS Aligner (gps_aligner:)
      parser->parse_external("relative_config_gtsam", "gps_aligner", "init_min_meas", gps_aligner_config.init_min_meas, false);
      parser->parse_external("relative_config_gtsam", "gps_aligner", "init_max_pairs", gps_aligner_config.init_max_pairs, false);
      parser->parse_external("relative_config_gtsam", "gps_aligner", "init_min_baseline", gps_aligner_config.init_min_baseline, false);
      parser->parse_external("relative_config_gtsam", "gps_aligner", "noise_floor", gps_aligner_config.noise_floor, false);
      parser->parse_external("relative_config_gtsam", "gps_aligner", "baseline_consistency_tol", gps_aligner_config.baseline_consistency_tol, false);
      parser->parse_external("relative_config_gtsam", "gps_aligner", "resid_to_baseline_tol", gps_aligner_config.resid_to_baseline_tol, false);
      parser->parse_external("relative_config_gtsam", "gps_aligner", "estimate_online", gps_alignment_online, false);

      // Debugging (debug:)
      parser->parse_external("relative_config_gtsam", "debug", "dump_graph_on_exception", debug_dump_graph_on_exception, false);
      parser->parse_external("relative_config_gtsam", "debug", "dump_dir", debug_dump_dir, false);
      parser->parse_external("relative_config_gtsam", "debug", "dump_filename", debug_dump_filename, false);
    }

    PRINT_DEBUG("GTSAM BACKEND PARAMETERS:\n");
    PRINT_DEBUG("  - enabled: %d\n", enabled);
    PRINT_DEBUG("  - lag_seconds: %.2f\n", lag_seconds);
    PRINT_DEBUG("  - isam2:\n");
    PRINT_DEBUG("    - relinearize_threshold: %.4f\n", isam2_relinearize_threshold);
    PRINT_DEBUG("    - relinearize_skip: %d\n", isam2_relinearize_skip);
    PRINT_DEBUG("    - enable_relinearization: %d\n", isam2_enable_relinearization);
    PRINT_DEBUG("    - evaluate_nonlinear_error: %d\n", isam2_evaluate_nonlinear_error);
    PRINT_DEBUG("    - factorization: %s\n", (isam2_factorization == gtsam::ISAM2Params::QR) ? "QR" : "CHOLESKY");
    PRINT_DEBUG("    - find_unused_factor_slots: %d\n", isam2_find_unused_factor_slots);
    PRINT_DEBUG("  - imu:\n");
    PRINT_DEBUG("    - gravity: %.3f\n", imu_gravity);
    PRINT_DEBUG("    - min_integration_dt: %.2e\n", imu_min_integration_dt);
    PRINT_DEBUG("    - acc_covariance: %.2e\n", imu_acc_covariance);
    PRINT_DEBUG("    - gyro_covariance: %.2e\n", imu_gyro_covariance);
    PRINT_DEBUG("    - integration_covariance: %.2e\n", imu_integration_covariance);
    PRINT_DEBUG("    - bias_acc_covariance: %.2e\n", imu_bias_acc_covariance);
    PRINT_DEBUG("    - bias_gyro_covariance: %.2e\n", imu_bias_gyro_covariance);
    PRINT_DEBUG("  - noise_models:\n");
    PRINT_DEBUG("    - prior_pose_sigmas: [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n",
                prior_pose_sigmas(0), prior_pose_sigmas(1), prior_pose_sigmas(2),
                prior_pose_sigmas(3), prior_pose_sigmas(4), prior_pose_sigmas(5));
    PRINT_DEBUG("    - prior_vel_sigmas: [%.3f, %.3f, %.3f]\n",
                prior_vel_sigmas(0), prior_vel_sigmas(1), prior_vel_sigmas(2));
    PRINT_DEBUG("    - prior_bias_sigmas: [%.2e, %.2e, %.2e, %.2e, %.2e, %.2e]\n",
                prior_bias_sigmas(0), prior_bias_sigmas(1), prior_bias_sigmas(2),
                prior_bias_sigmas(3), prior_bias_sigmas(4), prior_bias_sigmas(5));
    PRINT_DEBUG("    - rel_pose_sigmas: [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n",
                rel_pose_sigmas(0), rel_pose_sigmas(1), rel_pose_sigmas(2),
                rel_pose_sigmas(3), rel_pose_sigmas(4), rel_pose_sigmas(5));
    PRINT_DEBUG("    - rel_pose_covariance_scale: %.3f\n",
                rel_pose_covariance_scale);
    PRINT_DEBUG("    - gps_sigmas: [%.3f, %.3f, %.3f]\n",
                gps_sigmas(0), gps_sigmas(1), gps_sigmas(2));
    PRINT_DEBUG("  - gps:\n");
    PRINT_DEBUG("    - active: %d\n", gps_active);
    PRINT_DEBUG("    - max_time_diff: %.3f\n", gps_max_time_diff);
    PRINT_DEBUG("    - use_lever_arm: %d\n", gps_use_lever_arm);
    PRINT_DEBUG("    - body_P_antenna: [%.3f, %.3f, %.3f]\n",
                gps_body_P_antenna.x(), gps_body_P_antenna.y(), gps_body_P_antenna.z());
    PRINT_DEBUG("  - gps_aligner:\n");
    PRINT_DEBUG("    - init_min_meas: %d\n", gps_aligner_config.init_min_meas);
    PRINT_DEBUG("    - init_max_pairs: %d\n", gps_aligner_config.init_max_pairs);
    PRINT_DEBUG("    - init_min_baseline: %.3f\n", gps_aligner_config.init_min_baseline);
    PRINT_DEBUG("    - noise_floor: %.3f\n", gps_aligner_config.noise_floor);
    PRINT_DEBUG("    - baseline_consistency_tol: %.3f\n", gps_aligner_config.baseline_consistency_tol);
    PRINT_DEBUG("    - resid_to_baseline_tol: %.3f\n", gps_aligner_config.resid_to_baseline_tol);
    PRINT_DEBUG("    - estimate_online: %d\n", gps_alignment_online);
    PRINT_DEBUG("  - debug:\n");
    PRINT_DEBUG("    - dump_graph_on_exception: %d\n", debug_dump_graph_on_exception);
    PRINT_DEBUG("    - dump_dir: %s\n", debug_dump_dir.c_str());
    PRINT_DEBUG("    - dump_filename: %s\n", debug_dump_filename.c_str());
  }
};

} // namespace ov_gtsam_backend

#endif // OV_MSCKF_GTSAM_BACKEND_FIXEDLAG_OPTIONS_H