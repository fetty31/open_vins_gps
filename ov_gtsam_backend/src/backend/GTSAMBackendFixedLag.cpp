#include "GTSAMBackendFixedLag.h"
#include <gtsam/nonlinear/ISAM2Params.h>

using namespace ov_gtsam_backend;

GTSAMBackendFixedLag::GTSAMBackendFixedLag(double lag_seconds, 
                                           const gtsam::Cal3_S2::shared_ptr& K, 
                                           const gtsam::Pose3& body_P_cam)
    : lag_(lag_seconds), K_(K), body_P_cam_(body_P_cam), is_initialized_(false), last_imu_timestamp_(-1.0) {

    // iSAM2 configuration for IncrementalFixedLagSmoother
    gtsam::ISAM2Params isam_params;
    isam_params.relinearizeThreshold = 0.01;
    isam_params.relinearizeSkip = 1;
    isam_params.cacheLinearizedFactors = false; 
    isam_params.factorization = gtsam::ISAM2Params::CHOLESKY;

    smoother_ = gtsam::IncrementalFixedLagSmoother(lag_, isam_params);

    // Preintegration configuration for IMU measurements (Manifold preintegration)
    imu_params_ = gtsam::PreintegratedCombinedMeasurements::Params::MakeSharedD(9.81);
    
    imu_params_->accelerometerCovariance = gtsam::Matrix33::Identity() * 1e-3;
    imu_params_->gyroscopeCovariance = gtsam::Matrix33::Identity() * 1e-4;
    imu_params_->integrationCovariance = gtsam::Matrix33::Identity() * 1e-8;
    imu_params_->biasAccCovariance = gtsam::Matrix33::Identity() * 1e-5;
    imu_params_->biasOmegaCovariance = gtsam::Matrix33::Identity() * 1e-5;

    setupNoiseModels();
}

void GTSAMBackendFixedLag::setupNoiseModels() {
    pose_noise_ = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.01, 0.01, 0.01, 0.05, 0.05, 0.05).finished());
    vel_noise_ = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(0.1, 0.1, 0.1));
    bias_noise_ = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4).finished());
    pixel_noise_ = gtsam::noiseModel::Isotropic::Sigma(2, 1.0); 
    gps_noise_ = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(0.5, 0.5, 1.0));
}

void GTSAMBackendFixedLag::initialize(double timestamp, 
                                      const gtsam::Pose3& initial_pose, 
                                      const gtsam::Vector3& initial_vel, 
                                      const gtsam::imuBias::ConstantBias& initial_bias) {
    current_timestamp_ = timestamp;
    last_imu_timestamp_ = timestamp;
    keyframe_counter_ = 0;

    // Preintegrator initialization with the provided initial bias
    accumulated_imu_ = std::make_unique<gtsam::PreintegratedCombinedMeasurements>(imu_params_, initial_bias);

    // Prior factors for the initial state
    new_factors_.addPrior(X(0), initial_pose, pose_noise_);
    new_factors_.addPrior(V(0), initial_vel, vel_noise_);
    new_factors_.addPrior(B(0), initial_bias, bias_noise_);

    // Initial values for the smoother
    new_values_.insert(X(0), initial_pose);
    new_values_.insert(V(0), initial_vel);
    new_values_.insert(B(0), initial_bias);

    // Timestamps for marginalization update
    new_timestamps_[X(0)] = timestamp;
    new_timestamps_[V(0)] = timestamp;
    new_timestamps_[B(0)] = timestamp;

    // Register the initial keyframe with ID 0 and its timestamp
    active_keyframe_timestamps_.push_back({0, timestamp});

    // First update
    smoother_.update(new_factors_, new_values_, new_timestamps_);
    
    new_factors_.resize(0);
    new_values_.clear();
    new_timestamps_.clear();

    is_initialized_ = true;
}

void GTSAMBackendFixedLag::processImu(double timestamp, const gtsam::Vector3& acc, const gtsam::Vector3& gyro) {
    if (!is_initialized_) {
        PRINT_DEBUG(RED "[GTSAM - IMU WARNING] Backend not initialized, ignoring IMU measurement.\n" RESET);
        return;
    }

    if (last_imu_timestamp_ < 0.0) {
        last_imu_timestamp_ = timestamp;
        return;
    }

    double dt = timestamp - last_imu_timestamp_;
    if (dt > 0.0) {
        accumulated_imu_->integrateMeasurement(acc, gyro, dt);
        last_imu_timestamp_ = timestamp;
    }
}

void GTSAMBackendFixedLag::processImage(double timestamp, 
                                        const std::shared_ptr<ov_core::FeatureDatabase>& feat_db, 
                                        const std::vector<int>& active_sensor_ids) {
    if (!is_initialized_) {
        PRINT_DEBUG(RED "[GTSAM WARNING] Backend not initialized. Skipping image update.\n");
        return;
    }

    keyframe_counter_++;
    size_t prev_k = keyframe_counter_ - 1;
    size_t curr_k = keyframe_counter_;
    current_timestamp_ = timestamp;

    // 1. IMU Preintegration Factor
    gtsam::CombinedImuFactor imu_factor(X(prev_k), V(prev_k), X(curr_k), V(curr_k), B(prev_k), B(curr_k), *accumulated_imu_);
    new_factors_.add(imu_factor);

    PRINT_DEBUG(GREEN "[GTSAM] IMU factor added for timestamp %.9f, from keyframe %zu to %zu\n" RESET, timestamp, prev_k, curr_k);

    // Predict state for initial value insertion
    const gtsam::Values current_estimate = smoother_.calculateEstimate();
    gtsam::NavState prev_state(current_estimate.at<gtsam::Pose3>(X(prev_k)),
                               current_estimate.at<gtsam::Vector3>(V(prev_k)));
    gtsam::imuBias::ConstantBias prev_bias = current_estimate.at<gtsam::imuBias::ConstantBias>(B(prev_k));
    
    gtsam::NavState predicted_state = accumulated_imu_->predict(prev_state, prev_bias);

    new_values_.insert(X(curr_k), predicted_state.pose());
    new_values_.insert(V(curr_k), predicted_state.velocity());
    new_values_.insert(B(curr_k), prev_bias);

    new_timestamps_[X(curr_k)] = timestamp;
    new_timestamps_[V(curr_k)] = timestamp;
    new_timestamps_[B(curr_k)] = timestamp;

    PRINT_DEBUG(GREEN "[GTSAM] New state node added from %zu to %zu\n" RESET, prev_k, curr_k);

    accumulated_imu_->resetIntegrationAndSetBias(prev_bias);

    // Maintain active keyframe window and fast lookup map
    active_keyframe_timestamps_.push_back({curr_k, timestamp});
    timestamp_to_kf_id_[timestamp] = curr_k;

    double min_valid_timestamp = current_timestamp_ - lag_;
    while (!active_keyframe_timestamps_.empty() && 
           active_keyframe_timestamps_.front().second < min_valid_timestamp) {
        double erased_time = active_keyframe_timestamps_.front().second;
        timestamp_to_kf_id_.erase(erased_time);
        active_keyframe_timestamps_.pop_front();
    }

    // 2. Query FeatureDatabase and add completed SmartFactors
    if (feat_db != nullptr) {
        extractAndBuildSmartFactors(feat_db, timestamp, active_sensor_ids);
        PRINT_DEBUG(GREEN "[GTSAM] Camera features added as smart factors.\n" RESET);
    }
    else {
        PRINT_INFO(RED "[GTSAM WARNING] FeatureDatabase is null. Skipping feature factor extraction.\n" RESET);
    }

    // 3. Update Smoother
    try {
        smoother_.update(new_factors_, new_values_, new_timestamps_);
    } catch (const gtsam::IndeterminateSystemException& e) {
        gtsam::Key faulty_key = e.nearbyVariable();
        gtsam::Symbol sym(faulty_key);
        
        PRINT_ERROR("Indeterminate system error detected!\n");
        std::cerr <<"Faulty Key Index: " << e.nearbyVariable() << std::endl;
        std::cerr <<"Decoded Symbol: " << sym.chr() << sym.index() << std::endl;

        // Dump current graph and values for visual inspection
        new_factors_.print("Factors causing failure:\n");
        new_values_.print("Values causing failure:\n");
    }

    // 4. Clean up old measurements from last timestamp present in the fixed-lag window
    if (feat_db != nullptr)
        feat_db->cleanup_measurements(min_valid_timestamp);

    new_factors_.resize(0);
    new_values_.clear();
    new_timestamps_.clear();

    PRINT_DEBUG(GREEN "[GTSAM] Smoother updated.\n" RESET);
}

// void GTSAMBackendFixedLag::processImage(double timestamp, const std::vector<FeatureMeasurement>& features) {
//     if (!is_initialized_) {
//         PRINT_DEBUG(RED "[GTSAM - IMAGE WARNING] Backend not initialized, ignoring image measurement.\n" RESET);
//         return;
//     }

//     keyframe_counter_++;
//     size_t prev_k = keyframe_counter_ - 1;
//     size_t curr_k = keyframe_counter_;
//     current_timestamp_ = timestamp;

//     // 1. Add IMU preintegration factor between prev_k and curr_k
//     gtsam::CombinedImuFactor imu_factor(X(prev_k), V(prev_k), X(curr_k), V(curr_k), B(prev_k), B(curr_k), *accumulated_imu_);
//     new_factors_.add(imu_factor);

//     PRINT_DEBUG(GREEN "[GTSAM] IMU factor added for timestamp %.9f, from keyframe %zu to %zu\n" RESET, timestamp, prev_k, curr_k);

//     // 2. Predict the state at the current keyframe using the previous state and the accumulated IMU measurements
//     const gtsam::Values current_estimate = smoother_.calculateEstimate();
//     gtsam::NavState prev_state(current_estimate.at<gtsam::Pose3>(X(prev_k)),
//                                current_estimate.at<gtsam::Vector3>(V(prev_k)));
//     gtsam::imuBias::ConstantBias prev_bias = current_estimate.at<gtsam::imuBias::ConstantBias>(B(prev_k));
    
//     gtsam::NavState predicted_state = accumulated_imu_->predict(prev_state, prev_bias);

//     new_values_.insert(X(curr_k), predicted_state.pose());
//     new_values_.insert(V(curr_k), predicted_state.velocity());
//     new_values_.insert(B(curr_k), prev_bias);

//     new_timestamps_[X(curr_k)] = timestamp;
//     new_timestamps_[V(curr_k)] = timestamp;
//     new_timestamps_[B(curr_k)] = timestamp;

//     // Reset the IMU preintegrator for the next interval, using the predicted bias
//     accumulated_imu_->resetIntegrationAndSetBias(prev_bias);

//     // Register the current keyframe in the active keyframe buffer (for gps delayed measurement)
//     active_keyframe_timestamps_.push_back({curr_k, timestamp});

//     // Clean up old keyframes that are outside the fixed-lag window
//     double min_valid_timestamp = current_timestamp_ - lag_;
//     while (!active_keyframe_timestamps_.empty() && 
//            active_keyframe_timestamps_.front().second < min_valid_timestamp) {
//         active_keyframe_timestamps_.pop_front();
//     }

//     PRINT_DEBUG(GREEN "[GTSAM] New state node added from %zu to %zu\n" RESET, prev_k, curr_k);

//     // 2. Configure the Smart Projection Factors for visual measurements
//     gtsam::SmartProjectionParams smart_params;
//     smart_params.setRankTolerance(1e-3); 
//     smart_params.setRetriangulationThreshold(0.2);
//     smart_params.linearizationMode = gtsam::HESSIAN;

//     // For now, we do not consider SLAM landmarks
//     // for (const auto& feat : features) {
//     //     if (smart_factors_.find(feat.id) == smart_factors_.end()) {
//     //         smart_factors_[feat.id] = std::make_shared<SmartFactor>(pixel_noise_, K_, body_P_cam_, smart_params);
//     //         smart_factors_[feat.id]->add(feat.u, X(curr_k));
//     //         new_factors_.add(smart_factors_[feat.id]);
//     //     } else {
//     //         smart_factors_[feat.id]->add(feat.u, X(curr_k));
//     //     }
//     // }

//     for (const auto& feat : features) {
//         auto factor = std::make_shared<SmartFactor>(
//             pixel_noise_, K_, body_P_cam_, smart_params);

//         factor->add(feat.u, X(curr_k));

//         new_factors_.add(factor);
//     }

//     PRINT_DEBUG(GREEN "[GTSAM] Camera features (%zu) added as smart factor.\n" RESET, features.size());

//     // 3. Execute iSAM2 incrementally
//     smoother_.update(new_factors_, new_values_, new_timestamps_);

//     new_factors_.resize(0);
//     new_values_.clear();
//     new_timestamps_.clear();

//     PRINT_DEBUG(GREEN "[GTSAM] Smoother updated.\n" RESET);
// }

bool GTSAMBackendFixedLag::processGps(double timestamp, 
                                     const gtsam::Point3& gps_position, 
                                     const gtsam::Point3& body_P_antenna, 
                                     double max_time_diff) 
{
    if (!is_initialized_) {
        PRINT_DEBUG(RED "[GTSAM - GPS WARNING] Backend not initialized, ignoring GPS measurement t=%.9f.\n" RESET, timestamp);
        return false;
    }
    if (active_keyframe_timestamps_.empty()) {
        PRINT_DEBUG(RED "[GTSAM - GPS WARNING] No active keyframes.\n" RESET);
        return false;
    }

    double oldest_window_timestamp = current_timestamp_ - lag_;
    if (timestamp < oldest_window_timestamp) {
        PRINT_DEBUG(RED "[GTSAM - GPS WARNING] Measurement outside the temporal window of the smoother"
                       " (t=%.9f, window from %.9f). Ignoring GPS measurement.\n" RESET, timestamp, oldest_window_timestamp);
        return false;
    }

    size_t best_keyframe_id = 0;
    double min_dt = std::numeric_limits<double>::max();

    for (const auto& [kf_id, kf_time] : active_keyframe_timestamps_) {
        double dt = std::abs(kf_time - timestamp);
        if (dt < min_dt) {
            min_dt = dt;
            best_keyframe_id = kf_id;
        }
    }

    if (min_dt > max_time_diff) {
        PRINT_DEBUG(YELLOW "[GTSAM - GPS WARNING] Time difference too high (%.9f s).\n" RESET, min_dt);
        return false;
    }

    gtsam::Key target_key = X(best_keyframe_id);
    const gtsam::Values current_estimate = smoother_.calculateEstimate();

    if (!current_estimate.exists(target_key) && !new_values_.exists(target_key)) {
        PRINT_DEBUG(RED "[GTSAM - GPS WARNING] The Keyframe X(%zu) no longer exists in iSAM2. Factor omitted.\n" RESET, best_keyframe_id);
        return false;
    }

    gtsam::Pose3 pose_body = current_estimate.at<gtsam::Pose3>(target_key);
    Eigen::Matrix3d state_R_body = pose_body.rotation().matrix();

    gtsam::Point3 gps_corrected = gps_position - state_R_body * body_P_antenna;
    new_factors_.add(gtsam::GPSFactor2(target_key, gps_corrected, gps_noise_));

    PRINT_DEBUG(BLUE "[GTSAM - GPS INFO] GPS factor (t= %.9f) associated with Keyframe X(%zu) with dt=%.9fs.\n" RESET, timestamp, best_keyframe_id, min_dt);

    return true;
}

bool GTSAMBackendFixedLag::processGps(double timestamp, const gtsam::Point3& gps_position, double max_time_diff) {
    if (!is_initialized_) {
        PRINT_DEBUG(RED "[GTSAM - GPS WARNING] Backend not initialized, ignoring GPS measurement t=%.9f.\n" RESET, timestamp);
        return false;
    }
    if (active_keyframe_timestamps_.empty()) {
        PRINT_DEBUG(RED "[GTSAM - GPS WARNING] No active keyframes. Ignoring GPS measurement t= %.9f.\n" RESET, timestamp);
        return false;
    }

    double oldest_window_timestamp = current_timestamp_ - lag_;
    if (timestamp < oldest_window_timestamp) {
        PRINT_DEBUG(RED "[GTSAM - GPS WARNING] GPS measurement received too late (t= %.9f). Ignoring factor.\n" RESET, timestamp);
        return false;
    }

    size_t best_keyframe_id = 0;
    double min_dt = std::numeric_limits<double>::max();

    for (const auto& [kf_id, kf_time] : active_keyframe_timestamps_) {
        double dt = std::abs(kf_time - timestamp);
        if (dt < min_dt) {
            min_dt = dt;
            best_keyframe_id = kf_id;
        }
    }

    if (min_dt > max_time_diff) {
        PRINT_DEBUG(YELLOW "[GTSAM - GPS WARNING] No nearby keyframe found for GPS t= %.9f.\n" RESET, timestamp);
        return false;
    }

    gtsam::Key target_key = X(best_keyframe_id);
    const gtsam::Values current_estimate = smoother_.calculateEstimate();

    if (!current_estimate.exists(target_key) && !new_values_.exists(target_key)) {
        PRINT_DEBUG(RED "[GTSAM - GPS WARNING] The Keyframe X(%zu) no longer exists in iSAM2. Factor omitted.\n" RESET, best_keyframe_id);
        return false;
    }

    new_factors_.add(gtsam::GPSFactor(target_key, gps_position, gps_noise_));

    PRINT_DEBUG(BLUE "[GTSAM - GPS INFO] GPS factor (t= %.9f) associated with Keyframe X(%zu) with dt=%.9fs.\n" RESET, timestamp, best_keyframe_id, min_dt);

    return true;
}

gtsam::NavState GTSAMBackendFixedLag::getCurrentNavState() const {
    if (!is_initialized_) {
        PRINT_DEBUG(RED "[GTSAM - NAV WARNING] Backend not initialized.\n" RESET);
        return gtsam::NavState();
    }
    size_t k = keyframe_counter_;
    
    const gtsam::Values estimate = smoother_.calculateEstimate();
    return gtsam::NavState(estimate.at<gtsam::Pose3>(X(k)),
                           estimate.at<gtsam::Vector3>(V(k)));
}

gtsam::imuBias::ConstantBias GTSAMBackendFixedLag::getCurrentBias() const {
    if (!is_initialized_) {
        PRINT_DEBUG(RED "[GTSAM - BIAS WARNING] Backend not initialized.\n" RESET);
        return gtsam::imuBias::ConstantBias();
    }
    return smoother_.calculateEstimate().at<gtsam::imuBias::ConstantBias>(B(keyframe_counter_));
}

void GTSAMBackendFixedLag::extractAndBuildSmartFactors(const std::shared_ptr<ov_core::FeatureDatabase>& feat_db, 
                                                       double current_time, 
                                                       const std::vector<int>& active_sensor_ids) {
    // Collect features that lost tracking in the current frame
    std::vector<std::shared_ptr<ov_core::Feature>> feats_lost = 
        feat_db->features_not_containing_newer(current_time, false, true);

    // Collect features observing the oldest keyframe in the active window
    std::vector<std::shared_ptr<ov_core::Feature>> feats_marg;
    if (!active_keyframe_timestamps_.empty()) {
        double oldest_kf_time = active_keyframe_timestamps_.front().second;
        feats_marg = feat_db->features_containing(oldest_kf_time, false, true);
    }

    // Filter lost features to active sensor IDs
    auto it_lost = feats_lost.begin();
    while (it_lost != feats_lost.end()) {
        bool found_cam = false;
        for (const auto &cam_pair : (*it_lost)->uvs) {
            if (std::find(active_sensor_ids.begin(), active_sensor_ids.end(), cam_pair.first) != active_sensor_ids.end()) {
                found_cam = true;
                break;
            }
        }
        if (found_cam) {
            it_lost++;
        } else {
            it_lost = feats_lost.erase(it_lost);
        }
    }

    // Deduplicate lost vs marginalized features
    it_lost = feats_lost.begin();
    while (it_lost != feats_lost.end()) {
        if (std::find(feats_marg.begin(), feats_marg.end(), *it_lost) != feats_marg.end()) {
            it_lost = feats_lost.erase(it_lost);
        } else {
            it_lost++;
        }
    }

    // Combine tracks ready for factor conversion
    std::vector<std::shared_ptr<ov_core::Feature>> ready_tracks = feats_lost;
    ready_tracks.insert(ready_tracks.end(), feats_marg.begin(), feats_marg.end());

    // Sort based on track length
    // TODO: we should have better selection logic here (i.e. even feature distribution in the FOV etc..)
    // TODO: right now features that are "lost" are at the front of this vector, while ones at the end are long-tracks
    auto compare_feat = [](const std::shared_ptr<ov_core::Feature> &a, const std::shared_ptr<ov_core::Feature> &b) -> bool {
        size_t asize = 0;
        size_t bsize = 0;
        for (const auto &pair : a->timestamps)
        asize += pair.second.size();
        for (const auto &pair : b->timestamps)
        bsize += pair.second.size();
        return asize < bsize;
    };
    std::sort(ready_tracks.begin(), ready_tracks.end(), compare_feat);

    // Limit the number of features to process in this update
    if ((int)ready_tracks.size() > 5000) // for now hardcoded limits (TODO: make them parameters)
        ready_tracks.erase(ready_tracks.begin(), ready_tracks.end() - 1000);

    // Configure Smart Factor parameters
    gtsam::SmartProjectionParams smart_params;
    smart_params.setRankTolerance(1e-3);
    smart_params.setRetriangulationThreshold(0.2);
    smart_params.setDynamicOutlierRejectionThreshold(3.0); // Enable dynamic outlier rejection (rejection threshold in pixels)
    smart_params.linearizationMode = gtsam::HESSIAN;
    smart_params.setLandmarkDistanceThreshold(500.0); // Maximum valid depth in meters

    if (active_keyframe_timestamps_.empty()) return;
    size_t oldest_active_kf = active_keyframe_timestamps_.front().first;

    // Convert feature tracks into immutable SmartFactors
    for (const auto &feat : ready_tracks) {
        auto smart_factor = std::make_shared<SmartFactor>(pixel_noise_, K_, body_P_cam_, smart_params);
        size_t valid_obs_count = 0;

        for (const auto &[cam_id, timestamps] : feat->timestamps) {
            const auto &uvs_norm = feat->uvs_norm.at(cam_id);

            for (size_t i = 0; i < timestamps.size(); ++i) {
                double t = timestamps[i];
                auto kf_it = timestamp_to_kf_id_.find(t);

                if (kf_it != timestamp_to_kf_id_.end()) {
                    size_t kf_id = kf_it->second;

                    // CRITICAL FIX: Skip keyframes that have already been marginalized
                    if (kf_id < oldest_active_kf) {
                        continue;
                    }

                    gtsam::Point2 measurement(uvs_norm[i].x(), uvs_norm[i].y());
                    smart_factor->add(measurement, X(kf_id));
                    valid_obs_count++;
                }
            }
        }

        // Add to graph if observed in >= 3 active keyframes
        if (valid_obs_count >= 3) {
            new_factors_.add(smart_factor);
            feat->to_delete = true;
        }
    }

    // Remove consumed features from OpenVINS FeatureDatabase 
    feat_db->cleanup();
}