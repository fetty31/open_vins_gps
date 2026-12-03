/*
 * - OpenVINS: An Open Platform for Visual-Inertial Research
 * - GTSAM Backend integration with IncrementalFixedLagSmoother
 */

#include "VioManager.h"

#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "feat/FeatureInitializer.h"
#include "track/TrackAruco.h"
#include "track/TrackDescriptor.h"
#include "track/TrackKLT.h"
#include "track/TrackSIM.h"
#include "types/Landmark.h"
#include "types/LandmarkRepresentation.h"
#include "utils/opencv_lambda_body.h"
#include "utils/print.h"
#include "utils/sensor_data.h"

#include "init/InertialInitializer.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"

#include "backend/GTSAMBackendFixedLag.h"

using namespace ov_core;
using namespace ov_type;
using namespace ov_gtsam_backend;

VioManager::VioManager(VioManagerOptions &params_) : thread_init_running(false), thread_init_success(false) {

  PRINT_DEBUG("=======================================\n");
  PRINT_DEBUG("OPENVINS WITH GTSAM FIXED-LAG BACKEND  \n");
  PRINT_DEBUG("=======================================\n");

  this->params = params_;
  params.print_and_load_estimator();
  params.print_and_load_noise();
  params.print_and_load_state();
  params.print_and_load_trackers();
  params.print_and_load_gps();

  cv::setNumThreads(params.num_opencv_threads);
  cv::setRNGSeed(0);

  // Create the OpenVINS State object (maintained for interface and visualization)
  state = std::make_shared<State>(params.state_options);

  // IMU calibration loading
  state->_calib_imu_dw->set_value(params.vec_dw);
  state->_calib_imu_dw->set_fej(params.vec_dw);
  state->_calib_imu_da->set_value(params.vec_da);
  state->_calib_imu_da->set_fej(params.vec_da);
  state->_calib_imu_tg->set_value(params.vec_tg);
  state->_calib_imu_tg->set_fej(params.vec_tg);
  state->_calib_imu_GYROtoIMU->set_value(params.q_GYROtoIMU);
  state->_calib_imu_GYROtoIMU->set_fej(params.q_GYROtoIMU);
  state->_calib_imu_ACCtoIMU->set_value(params.q_ACCtoIMU);
  state->_calib_imu_ACCtoIMU->set_fej(params.q_ACCtoIMU);

  // Temporal offset camera-IMU
  Eigen::VectorXd temp_camimu_dt;
  temp_camimu_dt.resize(1);
  temp_camimu_dt(0) = params.calib_camimu_dt;
  state->_calib_dt_CAMtoIMU->set_value(temp_camimu_dt);
  state->_calib_dt_CAMtoIMU->set_fej(temp_camimu_dt);

  // Load camera intrinsics and extrinsics into the state
  state->_cam_intrinsics_cameras = params.camera_intrinsics;
  for (int i = 0; i < state->_options.num_cameras; i++) {
    state->_cam_intrinsics.at(i)->set_value(params.camera_intrinsics.at(i)->get_value());
    state->_cam_intrinsics.at(i)->set_fej(params.camera_intrinsics.at(i)->get_value());
    state->_calib_IMUtoCAM.at(i)->set_value(params.camera_extrinsics.at(i));
    state->_calib_IMUtoCAM.at(i)->set_fej(params.camera_extrinsics.at(i));
  }

  // Stats configuration
  if (params.record_timing_information) {
    if (boost::filesystem::exists(params.record_timing_filepath)) {
      boost::filesystem::remove(params.record_timing_filepath);
      PRINT_INFO(YELLOW "[STATS]: found old file found, deleted...\n" RESET);
    }
    boost::filesystem::path p(params.record_timing_filepath);
    boost::filesystem::create_directories(p.parent_path());
    of_statistics.open(params.record_timing_filepath, std::ofstream::out | std::ofstream::app);
    of_statistics << "# timestamp (sec),tracking,gtsam_update,total" << std::endl;
  }

  // Initialize feature extractors and trackers
  int init_max_features = std::floor((double)params.init_options.init_max_features / (double)params.state_options.num_cameras);
  if (params.use_klt) {
    trackFEATS = std::shared_ptr<TrackBase>(new TrackKLT(state->_cam_intrinsics_cameras, init_max_features,
                                                         state->_options.max_aruco_features, params.use_stereo, params.histogram_method,
                                                         params.fast_threshold, params.grid_x, params.grid_y, params.min_px_dist));
  } else {
    trackFEATS = std::shared_ptr<TrackBase>(new TrackDescriptor(
        state->_cam_intrinsics_cameras, init_max_features, state->_options.max_aruco_features, params.use_stereo, params.histogram_method,
        params.fast_threshold, params.grid_x, params.grid_y, params.min_px_dist, params.knn_ratio));
  }

  if (params.use_aruco) {
    trackARUCO = std::shared_ptr<TrackBase>(new TrackAruco(state->_cam_intrinsics_cameras, state->_options.max_aruco_features,
                                                           params.use_stereo, params.histogram_method, params.downsize_aruco));
  }

  propagator = std::make_shared<Propagator>(params.imu_noises, params.gravity_mag);
  initializer = std::make_shared<ov_init::InertialInitializer>(params.init_options, trackFEATS->get_feature_database());

  // GTSAM Backend initialization
  // Camera 0 model for GTSAM intrinsics parameters
  auto cam0_vals = params.camera_intrinsics.at(0)->get_value();
  double fx = cam0_vals(0), fy = cam0_vals(1), cx = cam0_vals(2), cy = cam0_vals(3);
  gtsam::Cal3_S2::shared_ptr K = std::make_shared<gtsam::Cal3_S2>(fx, fy, 0.0, cx, cy);

  // Extrinsics Body -> Camera
    // Extract 7x1 extrinsics vector: [qx, qy, qz, qw, px, py, pz] (JPL quaternion + p_IinC)
    // NOTE: camera_extrinsics stores T_cam_imu = [R_ItoC, p_IinC] although in yaml they are defined as T_imu_cam = [R_CtoI, pCinI]
  Eigen::Matrix<double, 7, 1> cam_eigen = params.camera_extrinsics.at(0);

  // Extract JPL quaternion [qx, qy, qz, qw]
  Eigen::Vector4d q_vec = cam_eigen.block<4, 1>(0, 0);

  // OpenVINS JPL convention: R_ItoC
  Eigen::Matrix3d R_ItoC = ov_core::quat_2_Rot(q_vec);

  // Translation
  Eigen::Vector3d p_IinC = cam_eigen.block<3, 1>(4, 0);

  // Invert to obtain T_CtoI (Body -> Camera pose in Body frame)
  Eigen::Matrix3d R_CtoI = R_ItoC.transpose();
  Eigen::Vector3d p_CinI = -R_CtoI * p_IinC;

  // Construct GTSAM Pose3 (uniform C++17 initialization)
  gtsam::Pose3 body_P_cam{gtsam::Rot3(R_CtoI), gtsam::Point3(p_CinI)};

  double lag_window_seconds = params.state_options.max_clone_size * 0.1; // window size in seconds (assuming 10 Hz camera rate)
  gtsam_backend = std::make_shared<GTSAMBackendFixedLag>(lag_window_seconds, K, body_P_cam);
}

void VioManager::feed_measurement_imu(const ov_core::ImuData &message) {
  double oldest_time = state->margtimestep();
  if (oldest_time > state->_timestamp) {
    oldest_time = -1;
  }
  if (!is_initialized_vio) {
    oldest_time = message.timestamp - params.init_options.init_window_time + state->_calib_dt_CAMtoIMU->value()(0) - 0.10;
  }
  propagator->feed_imu(message, oldest_time);

  if (!is_initialized_vio) {
    initializer->feed_imu(message, oldest_time);
  } else {
    // Pass IMU measurement directly to GTSAM Manifold preintegrator
    gtsam_backend->processImu(message.timestamp, message.am, message.wm);
  }
}

void VioManager::feed_measurement_gps(const ov_core::GpsData &message) {
  ov_core::GpsData message_corrected = message;
  message_corrected.timestamp += params.gps.toff;

  std::lock_guard<std::mutex> lck(gps_queue_mtx);
  if (!gps_queue.empty() && message_corrected.timestamp < gps_queue.back().timestamp) {
    return;
  }
  gps_queue.push_back(message_corrected);
}

void VioManager::drain_gps_queue(double t_cam_corrected) {
  if (!is_initialized_vio) return;

  while (true) {
    ov_core::GpsData g;
    {
      std::lock_guard<std::mutex> lck(gps_queue_mtx);
      if (gps_queue.empty() || gps_queue.front().timestamp > t_cam_corrected) {
        break;
      }
      g = gps_queue.front();
      gps_queue.pop_front();
    }

    g.timestamp -= state->_calib_dt_CAMtoIMU->value()(0);

    gtsam::Point3 gps_pos_enu(g.meas_ENU(0), g.meas_ENU(1), g.meas_ENU(2));
    gtsam::Point3 lever_arm(params.gps.leverarm_prior(0), params.gps.leverarm_prior(1), params.gps.leverarm_prior(2));

    // Backend call
    // bool success = gtsam_backend->processGps(g.timestamp, gps_pos_enu, lever_arm);
    // if (!success) {
    //   PRINT_DEBUG("[GTSAM-GPS]: Could not add GPS measurement t=%.6f\n", g.timestamp);
    // }
  }
}

void VioManager::track_image_and_update(const ov_core::CameraData &message_const) {
  rT1 = boost::posix_time::microsec_clock::local_time();

  if (is_initialized_vio) {
    drain_gps_queue(message_const.timestamp + state->_calib_dt_CAMtoIMU->value()(0));
  }

  // Downsample if active
  ov_core::CameraData message = message_const;
  for (size_t i = 0; i < message.sensor_ids.size() && params.downsample_cameras; i++) {
    cv::Mat img = message.images.at(i);
    cv::Mat mask = message.masks.at(i);
    cv::Mat img_temp, mask_temp;
    cv::pyrDown(img, img_temp, cv::Size(img.cols / 2.0, img.rows / 2.0));
    message.images.at(i) = img_temp;
    cv::pyrDown(mask, mask_temp, cv::Size(mask.cols / 2.0, mask.rows / 2.0));
    message.masks.at(i) = mask_temp;
  }

  // Perform feature tracking
  trackFEATS->feed_new_camera(message);
  if (is_initialized_vio && trackARUCO != nullptr) {
    trackARUCO->feed_new_camera(message);
  }
  rT2 = boost::posix_time::microsec_clock::local_time();

  // OpenVINS VIO initialization process
  if (!is_initialized_vio) {
    is_initialized_vio = try_to_initialize(message);
    if (is_initialized_vio) {
      // Initialize the GTSAM backend with the values from the inertial initializer
      gtsam::Pose3 init_pose(gtsam::Rot3(ov_core::quat_2_Rot(state->_imu->quat())),
                       gtsam::Point3(state->_imu->pos()));
      gtsam::Vector3 init_vel = state->_imu->vel();
      gtsam::imuBias::ConstantBias init_bias(state->_imu->bias_a(), state->_imu->bias_g());

      gtsam_backend->initialize(message.timestamp, init_pose, init_vel, init_bias);
      PRINT_INFO(GREEN "[GTSAM]: Factor graph backend initialized successfully.\n" RESET);

      return; // Critical: features cannot be processed until the IMUs have preintegrated measurements; wait for the next image
    } else {
      double time_track = (rT2 - rT1).total_microseconds() * 1e-3;
      PRINT_DEBUG(BLUE "[TIME]: %.4f ms for tracking\n" RESET, time_track);
      return;
    }
  }

  double time_track = (rT2 - rT1).total_microseconds() * 1e-3;
  PRINT_DEBUG(BLUE "[TIME]: %.4f ms for tracking\n" RESET, time_track);

  // Propagate and update (GTSAM backend)
  do_feature_propagate_update(message);
}

void VioManager::do_feature_propagate_update(const ov_core::CameraData &message) {

  PRINT_DEBUG(BLUE "[GTSAM]: Feature Propagation and Update at t=%.6f\n" RESET, message.timestamp);

  // Return if the camera measurement is out of order
  if (state->_timestamp > message.timestamp) {
    PRINT_WARNING(YELLOW "image received out of order, unable to do anything (prop dt = %3f)\n" RESET,
                  (message.timestamp - state->_timestamp));
    return;
  }

  // Propagate the internal OpenVINS state while keeping timestamps synchronized
  if (state->_timestamp != message.timestamp) {
    propagator->propagate_and_clone(state, message.timestamp);
  }

  // If we have not reached max clones, we should just return...
  // This isn't super ideal, but it keeps the logic after this easier...
  // We can start processing things when we have at least 5 clones since we can start triangulating things...
  // if ((int)gtsam_backend->getNumStates() < std::min(state->_options.max_clone_size, 5)) {
  //   PRINT_DEBUG("waiting for enough clone states (%d of %d)....\n", (int)gtsam_backend->getNumStates(),
  //               std::min(state->_options.max_clone_size, 5));
  //   return;
  // }

  // Return if we where unable to propagate
  if (state->_timestamp != message.timestamp) {
    PRINT_WARNING(RED "[PROP]: Propagator unable to propagate the state forward in time!\n" RESET);
    PRINT_WARNING(RED "[PROP]: It has been %.3f since last time we propagated\n" RESET, message.timestamp - state->_timestamp);
    return;
  }

  rT3 = boost::posix_time::microsec_clock::local_time();

  // 1. Run feature extraction and incremental update in the GTSAM backend (iSAM2 + FixedLag)
  gtsam_backend->processImage(message.timestamp, trackFEATS->get_feature_database(), message.sensor_ids);

  // 2. Synchronize the GTSAM estimate back into the OpenVINS `state` object
  gtsam::NavState current_state = gtsam_backend->getCurrentNavState();
  gtsam::imuBias::ConstantBias current_bias = gtsam_backend->getCurrentBias();

  state->_imu->set_value(StateHelper::get_state_imu(current_state, current_bias));
  state->_timestamp = message.timestamp;

  rT4 = boost::posix_time::microsec_clock::local_time();

  // 3. Clean up the OpenVINS FeatureDatabase
  trackFEATS->get_feature_database()->cleanup();
  if (trackARUCO != nullptr) {
    trackARUCO->get_feature_database()->cleanup();
  }

  // Timing and Debug Logging
  double time_track = (rT2 - rT1).total_microseconds() * 1e-3;
  double time_gtsam = (rT4 - rT3).total_microseconds() * 1e-3;
  double time_total = (rT4 - rT1).total_microseconds() * 1e-3;

  PRINT_DEBUG(BLUE "[TIME]: %.4f ms tracking | %.4f ms GTSAM update\n | %.4f ms total\n" RESET, 
              time_track, time_gtsam, time_total);

  PRINT_INFO("gtsam p_IinG = %.3f,%.3f,%.3f | v_inG = %.3f,%.3f,%.3f\n", 
             current_state.pose().translation().x(),
             current_state.pose().translation().y(),
             current_state.pose().translation().z(),
             current_state.velocity().x(),
             current_state.velocity().y(),
             current_state.velocity().z());
}
