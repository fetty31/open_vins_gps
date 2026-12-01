/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2023 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef OV_GTSAM_BACKEND_VIOMANAGER_H
#define OV_GTSAM_BACKEND_VIOMANAGER_H

#include <Eigen/StdVector>
#include <algorithm>
#include <atomic>
#include <boost/filesystem.hpp>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>

#include "VioManagerOptions.h"
#include "utils/sensor_data.h"

namespace ov_core {
struct ImuData;
struct CameraData;
class TrackBase;
class FeatureInitializer;
} // namespace ov_core
namespace ov_init {
class InertialInitializer;
} // namespace ov_init

namespace ov_gtsam_backend {

class State;
class StateHelper;
class Propagator;
class GTSAMBackendFixedLag;

/**
 * @brief Main class that manages the data flow and estimation.
 *
 * Adapted to replace EKF updaters (MSCKF/SLAM/GPS) with calls to a GTSAM backend
 * (IncrementalFixedLagSmoother with iSAM2).
 */
class VioManager {

public:
  /**
   * @brief Default constructor. Loads configuration and initializes the GTSAM backend.
   * @param params_ Parameters loaded from ROS or CMDLINE.
   */
  VioManager(VioManagerOptions &params_);

  /**
   * @brief Feeds the system with IMU readings sent directly to the GTSAM manifold preintegrator.
   * @param message Message containing the timestamp and inertial measurements.
   */
  void feed_measurement_imu(const ov_core::ImuData &message);

  /**
   * @brief Feeds the system with camera frames.
   * @param message Message containing the timestamp, images, and camera IDs.
   */
  void feed_measurement_camera(const ov_core::CameraData &message) { track_image_and_update(message); }

  /**
   * @brief Feeds the system with GPS fixes (ENU coordinates).
   * @param message Message containing the timestamp and measured GPS position.
   */
  void feed_measurement_gps(const ov_core::GpsData &message);

  /**
   * @brief Feeds simulated camera measurements.
   */
  void feed_measurement_simulation(double timestamp, const std::vector<int> &camids,
                                   const std::vector<std::vector<std::pair<size_t, Eigen::VectorXf>>> &feats);

  /**
   * @brief Initializes the state with ground truth if necessary.
   */
  void initialize_with_gt(Eigen::Matrix<double, 17, 1> imustate);

  /// VIO initialization state
  bool initialized() { return is_initialized_vio && timelastupdate != -1; }

  /// Initialization start timestamp
  double initialized_time() { return startup_time; }

  /// Configuration and state accessors
  VioManagerOptions get_params() { return params; }
  std::shared_ptr<State> get_state() { return state; }
  std::shared_ptr<Propagator> get_propagator() { return propagator; }

  /// GTSAM factor graph backend accessor
  std::shared_ptr<GTSAMBackendFixedLag> get_gtsam_backend() { return gtsam_backend; }

  /// Historical feature visualization
  cv::Mat get_historical_viz_image();

  /// Returns 3D SLAM features in the global frame
  std::vector<Eigen::Vector3d> get_features_SLAM();

  /// Returns 3D ARUCO features in the global frame
  std::vector<Eigen::Vector3d> get_features_ARUCO();

  /// Returns the features used in the latest update
  std::vector<Eigen::Vector3d> get_good_features_MSCKF() { return good_features_MSCKF; }

  /// Returns the image used to project active tracks
  void get_active_image(double &timestamp, cv::Mat &image) {
    timestamp = active_tracks_time;
    image = active_image;
  }

  /// Returns active tracks in the current frame
  void get_active_tracks(double &timestamp, std::unordered_map<size_t, Eigen::Vector3d> &feat_posinG,
                         std::unordered_map<size_t, Eigen::Vector3d> &feat_tracks_uvd) {
    timestamp = active_tracks_time;
    feat_posinG = active_tracks_posinG;
    feat_tracks_uvd = active_tracks_uvd;
  }

protected:
  /**
   * @brief Performs visual feature tracking on new images.
   */
  void track_image_and_update(const ov_core::CameraData &message);

  /**
   * @brief Extracts visual observations and sends them to the GTSAM backend to solve the graph.
   */
  void do_feature_propagate_update(const ov_core::CameraData &message);

  /**
   * @brief Attempts inertial initialization before starting the GTSAM backend.
   */
  bool try_to_initialize(const ov_core::CameraData &message);

  /**
   * @brief Retrangulates active tracks in the current frame for visualization/point cloud output.
   */
  void retriangulate_active_tracks(const ov_core::CameraData &message);

  /**
   * @brief Drains the GPS fix queue and inserts the corresponding factors into GTSAM.
   */
  void drain_gps_queue(double t_cam_corrected);

  /// System configuration parameters
  VioManagerOptions params;

  /// OpenVINS state (maintained for the interface and synchronization with GTSAM)
  std::shared_ptr<State> state;

  /// Covariance and IMU propagator
  std::shared_ptr<Propagator> propagator;

  /// GTSAM factor graph backend instance (IncrementalFixedLagSmoother with iSAM2)
  std::shared_ptr<GTSAMBackendFixedLag> gtsam_backend;

  /// Visual feature and ArUco tag trackers
  std::shared_ptr<ov_core::TrackBase> trackFEATS;
  std::shared_ptr<ov_core::TrackBase> trackARUCO;

  /// Inertial filter initializer
  std::shared_ptr<ov_init::InertialInitializer> initializer;

  /// Initialized-state flag
  bool is_initialized_vio = false;

  /// Queue of pending GPS fixes
  std::deque<ov_core::GpsData> gps_queue;
  std::mutex gps_queue_mtx;

  double gps_first_fix_timestamp = -1;
  bool gps_in_dropout = false;

  std::vector<double> camera_queue_init;
  std::mutex camera_queue_init_mtx;

  // Timing statistics file and variables
  std::ofstream of_statistics;
  boost::posix_time::ptime rT1, rT2, rT3, rT4, rT5, rT6, rT7;

  // Distance-traveled metrics
  double timelastupdate = -1;
  double distance = 0;

  double startup_time = -1;

  std::atomic<bool> thread_init_running, thread_init_success;

  bool did_zupt_update = false;
  bool has_moved_since_zupt = false;

  // Feature collections for visualization
  std::vector<Eigen::Vector3d> good_features_MSCKF;

  double active_tracks_time = -1;
  std::unordered_map<size_t, Eigen::Vector3d> active_tracks_posinG;
  std::unordered_map<size_t, Eigen::Vector3d> active_tracks_uvd;
  cv::Mat active_image;
  std::map<size_t, Eigen::Matrix3d> active_feat_linsys_A;
  std::map<size_t, Eigen::Vector3d> active_feat_linsys_b;
  std::map<size_t, int> active_feat_linsys_count;
};

} // namespace ov_msckf

#endif // OV_GTSAM_BACKEND_VIOMANAGER_H