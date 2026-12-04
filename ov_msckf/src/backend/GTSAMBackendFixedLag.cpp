#include "GTSAMBackendFixedLag.h"
#include <gtsam/nonlinear/ISAM2Params.h>

using namespace ov_gtsam_backend;

GTSAMBackendFixedLag::GTSAMBackendFixedLag(double lag_seconds)
    : lag_(lag_seconds), 
      is_initialized_(false), 
      last_imu_timestamp_(-1.0), 
      keyframe_counter_(0) {

    // iSAM2 configuration for IncrementalFixedLagSmoother
    gtsam::ISAM2Params isam_params;
    isam_params.relinearizeThreshold = 0.01;
    isam_params.relinearizeSkip = 1;
    isam_params.cacheLinearizedFactors = false; 
    isam_params.factorization = gtsam::ISAM2Params::CHOLESKY;

    smoother_ = gtsam::IncrementalFixedLagSmoother(lag_, isam_params);

    // Preintegration configuration: MakeSharedU(9.81) for Z-Up (ENU) world frame
    imu_params_ = gtsam::PreintegratedCombinedMeasurements::Params::MakeSharedU(9.81);
    
    imu_params_->accelerometerCovariance = gtsam::Matrix33::Identity() * 1e-3;
    imu_params_->gyroscopeCovariance     = gtsam::Matrix33::Identity() * 1e-4;
    imu_params_->integrationCovariance   = gtsam::Matrix33::Identity() * 1e-8;
    imu_params_->biasAccCovariance       = gtsam::Matrix33::Identity() * 1e-5;
    imu_params_->biasOmegaCovariance     = gtsam::Matrix33::Identity() * 1e-5;

    setupNoiseModels();
}

void GTSAMBackendFixedLag::setupNoiseModels() {
    // Initial priors
    pose_noise_ = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.01, 0.01, 0.01, 0.05, 0.05, 0.05).finished());
    vel_noise_  = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(0.1, 0.1, 0.1));
    bias_noise_ = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4).finished());

    // Relative VIO transform noise model: 0.02m trans, ~0.5 deg rot
    rel_pose_noise_ = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 0.01, 0.01, 0.01, 0.02, 0.02, 0.02).finished());

    // GPS noise
    gps_noise_ = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(0.5, 0.5, 1.0));
}

void GTSAMBackendFixedLag::initialize(double timestamp, 
                                      const gtsam::Pose3& initial_pose, 
                                      const gtsam::Vector3& initial_vel, 
                                      const gtsam::imuBias::ConstantBias& initial_bias) {

    std::lock_guard<std::mutex> lck(mtx_);

    current_timestamp_  = timestamp;
    last_imu_timestamp_ = timestamp;
    keyframe_counter_   = 0;

    active_keyframe_timestamps_.clear();
    timestamp_to_kf_id_.clear();

    // Preintegrator initialization with initial bias
    accumulated_imu_ = std::make_unique<gtsam::PreintegratedCombinedMeasurements>(imu_params_, initial_bias);

    // Initial Prior Factors
    new_factors_.addPrior(X(0), initial_pose, pose_noise_);
    new_factors_.addPrior(V(0), initial_vel, vel_noise_);
    new_factors_.addPrior(B(0), initial_bias, bias_noise_);

    // Initial Values
    new_values_.insert(X(0), initial_pose);
    new_values_.insert(V(0), initial_vel);
    new_values_.insert(B(0), initial_bias);

    // Initial Timestamps
    new_timestamps_[X(0)] = timestamp;
    new_timestamps_[V(0)] = timestamp;
    new_timestamps_[B(0)] = timestamp;

    // Active keyframe window tracking
    active_keyframe_timestamps_.push_back({0, timestamp});
    timestamp_to_kf_id_[timestamp] = 0;

    // Smoother update
    smoother_.update(new_factors_, new_values_, new_timestamps_);

    new_factors_.resize(0);
    new_values_.clear();
    new_timestamps_.clear();

    is_initialized_ = true;
    PRINT_INFO(GREEN "[GTSAM] Backend initialized at t=%.9f\n" RESET, timestamp);
}

void GTSAMBackendFixedLag::processImu(double timestamp, const gtsam::Vector3& acc, const gtsam::Vector3& gyro) {

    std::lock_guard<std::mutex> lck(mtx_);

    if (!is_initialized_) {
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

void GTSAMBackendFixedLag::processKeyframe(double timestamp, const gtsam::Pose3& rel_pose_meas) {

    std::lock_guard<std::mutex> lck(mtx_);

    if (!is_initialized_) {
        PRINT_DEBUG(RED "[GTSAM WARNING] Backend not initialized. Skipping keyframe update.\n" RESET);
        return;
    }

    keyframe_counter_++;
    size_t prev_k = keyframe_counter_ - 1;
    size_t curr_k = keyframe_counter_;
    current_timestamp_ = timestamp;

    // 1. Add IMU Preintegration Factor
    gtsam::CombinedImuFactor imu_factor(X(prev_k), V(prev_k), 
                                        X(curr_k), V(curr_k), 
                                        B(prev_k), B(curr_k), 
                                        *accumulated_imu_);
    new_factors_.add(imu_factor);

    // 2. Add OpenVINS Relative Pose BetweenFactor
    gtsam::BetweenFactor<gtsam::Pose3> rel_pose_factor(X(prev_k), X(curr_k), rel_pose_meas, rel_pose_noise_);
    new_factors_.add(rel_pose_factor);

    PRINT_DEBUG(GREEN "[GTSAM] Added IMU & Relative Pose factors (kf %zu -> %zu) at t=%.9f\n" RESET, 
                prev_k, curr_k, timestamp);

    // 3. Predict state for initial value insertion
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

    // Reset preintegrator for next interval
    accumulated_imu_->resetIntegrationAndSetBias(prev_bias);

    // 4. Update sliding window lookup maps
    active_keyframe_timestamps_.push_back({curr_k, timestamp});
    timestamp_to_kf_id_[timestamp] = curr_k;

    pruneExpiredKeyframeLookups();

    // 5. Update Smoother
    try {
        smoother_.update(new_factors_, new_values_, new_timestamps_);
    } catch (const gtsam::IndeterminateSystemException& e) {
        gtsam::Key faulty_key = e.nearbyVariable();
        gtsam::Symbol sym(faulty_key);
        
        PRINT_ERROR(RED "[GTSAM FATAL] Indeterminate system exception triggered!\n" RESET);
        std::cerr << "Faulty Key Index: " << faulty_key << " (" << sym.chr() << sym.index() << ")" << std::endl;
        new_factors_.print("Factors causing failure:\n");
        new_values_.print("Values causing failure:\n");

        throw std::runtime_error("GTSAM IndeterminateSystemException");
    }

    new_factors_.resize(0);
    new_values_.clear();
    new_timestamps_.clear();
}

void GTSAMBackendFixedLag::processKeyframe(double timestamp, 
                                           const gtsam::Pose3& rel_pose_meas, 
                                           const Eigen::Matrix6d& rel_pose_cov) {

    std::lock_guard<std::mutex> lck(mtx_);

    if (!is_initialized_) return;

    keyframe_counter_++;
    size_t prev_k = keyframe_counter_ - 1;
    size_t curr_k = keyframe_counter_;
    current_timestamp_ = timestamp;

    // 1. Convert OpenVINS relative covariance to GTSAM Noise Model
    gtsam::noiseModel::Gaussian::shared_ptr dynamic_noise = GTSAMUtils::toGtsamNoiseModel(rel_pose_cov);

    // 2. Add IMU Preintegration Factor
    gtsam::CombinedImuFactor imu_factor(X(prev_k), V(prev_k), 
                                        X(curr_k), V(curr_k), 
                                        B(prev_k), B(curr_k), 
                                        *accumulated_imu_);
    new_factors_.add(imu_factor);

    // 3. Add BetweenFactor with dynamic OpenVINS covariance
    gtsam::BetweenFactor<gtsam::Pose3> rel_pose_factor(X(prev_k), X(curr_k), rel_pose_meas, dynamic_noise);
    new_factors_.add(rel_pose_factor);

    // 4. Predict & Insert initial state values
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

    accumulated_imu_->resetIntegrationAndSetBias(prev_bias);

    active_keyframe_timestamps_.push_back({curr_k, timestamp});
    timestamp_to_kf_id_[timestamp] = curr_k;

    pruneExpiredKeyframeLookups();

    smoother_.update(new_factors_, new_values_, new_timestamps_);

    new_factors_.resize(0);
    new_values_.clear();
    new_timestamps_.clear();
}

void GTSAMBackendFixedLag::pruneExpiredKeyframeLookups() {
    double min_valid_timestamp = current_timestamp_ - lag_;
    while (!active_keyframe_timestamps_.empty() && 
           active_keyframe_timestamps_.front().second < min_valid_timestamp) {
        double erased_time = active_keyframe_timestamps_.front().second;
        timestamp_to_kf_id_.erase(erased_time);
        active_keyframe_timestamps_.pop_front();
    }
}

bool GTSAMBackendFixedLag::processGps(double timestamp, 
                                     const gtsam::Point3& gps_position, 
                                     const gtsam::Point3& body_P_antenna, 
                                     double max_time_diff) 
{
    std::lock_guard<std::mutex> lck(mtx_);

    if (!is_initialized_ || active_keyframe_timestamps_.empty()) {
        return false;
    }

    double oldest_window_timestamp = current_timestamp_ - lag_;
    if (timestamp < oldest_window_timestamp) {
        PRINT_DEBUG(RED "[GTSAM - GPS] GPS timestamp %.9f is older than fixed-lag window cutoff %.9f\n" RESET,
                    timestamp, oldest_window_timestamp);
        return false;
    }

    // Find nearest keyframe in active window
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
        PRINT_DEBUG(YELLOW "[GTSAM - GPS] Nearest keyframe time offset (%.4fs) exceeds max_time_diff\n" RESET, min_dt);
        return false;
    }

    gtsam::Key target_key = X(best_keyframe_id);
    const gtsam::Values current_estimate = smoother_.calculateEstimate();

    if (!current_estimate.exists(target_key) && !new_values_.exists(target_key)) {
        PRINT_DEBUG(RED "[GTSAM - GPS] Target keyframe X(%zu) not present in graph state.\n" RESET, best_keyframe_id);
        return false;
    }

    // Lever arm compensation
    gtsam::Pose3 pose_body;
    if (current_estimate.exists(target_key)) {
        pose_body = current_estimate.at<gtsam::Pose3>(target_key);
    } else {
        pose_body = new_values_.at<gtsam::Pose3>(target_key);
    }

    gtsam::Point3 gps_corrected = gps_position - pose_body.rotation().matrix() * body_P_antenna;
    new_factors_.add(gtsam::GPSFactor(target_key, gps_corrected, gps_noise_));

    PRINT_DEBUG(BLUE "[GTSAM - GPS] GPS factor added at t=%.9f (matched kf %zu, dt=%.4fs)\n" RESET, 
                timestamp, best_keyframe_id, min_dt);

    return true;
}

bool GTSAMBackendFixedLag::processGps(double timestamp, const gtsam::Point3& gps_position, double max_time_diff) {
    return processGps(timestamp, gps_position, gtsam::Point3(0, 0, 0), max_time_diff);
}

gtsam::NavState GTSAMBackendFixedLag::getCurrentNavState() const {
    std::lock_guard<std::mutex> lck(mtx_);

    if (!is_initialized_) {
        return gtsam::NavState();
    }
    size_t k = keyframe_counter_;
    const gtsam::Values estimate = smoother_.calculateEstimate();

    if (!estimate.exists(X(k))) {
        return gtsam::NavState();
    }

    return gtsam::NavState(estimate.at<gtsam::Pose3>(X(k)),
                           estimate.at<gtsam::Vector3>(V(k)));
}

gtsam::imuBias::ConstantBias GTSAMBackendFixedLag::getCurrentBias() const {
    std::lock_guard<std::mutex> lck(mtx_);

    if (!is_initialized_) {
        return gtsam::imuBias::ConstantBias();
    }
    const gtsam::Values estimate = smoother_.calculateEstimate();
    if (!estimate.exists(B(keyframe_counter_))) {
        return gtsam::imuBias::ConstantBias();
    }

    return estimate.at<gtsam::imuBias::ConstantBias>(B(keyframe_counter_));
}

size_t GTSAMBackendFixedLag::getNumStates() const {
    std::lock_guard<std::mutex> lck(mtx_);
    return active_keyframe_timestamps_.size();
}

BackendState GTSAMBackendFixedLag::getBackendState() const {
    std::lock_guard<std::mutex> lck(mtx_);

    BackendState state;
    state.timestamp = current_timestamp_;
    state.navstate  = getCurrentNavState();
    state.bias      = getCurrentBias();
    state.numStates = getNumStates();

    return state;
}