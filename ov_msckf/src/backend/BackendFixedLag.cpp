#include "backend/BackendFixedLag.h"
#include "utils/print.h"

#include <gtsam/nonlinear/ISAM2Params.h>
#include <chrono>
#include <filesystem>
#include <iostream>

using namespace ov_gtsam_backend;

BackendFixedLag::BackendFixedLag(const BackendOptions& config)
    : config_(config),
      lag_(config.lag_seconds),
      is_initialized_(false),
      keyframe_counter_(0),
      last_imu_timestamp_(-1.0)
{
    gtsam::ISAM2Params isam_params;
    isam_params.relinearizeThreshold = config_.isam2_relinearize_threshold;
    isam_params.relinearizeSkip = config_.isam2_relinearize_skip;
    isam_params.enableRelinearization = config_.isam2_enable_relinearization;
    isam_params.evaluateNonlinearError = config_.isam2_evaluate_nonlinear_error;
    isam_params.factorization = config_.isam2_factorization;
    isam_params.findUnusedFactorSlots = config_.isam2_find_unused_factor_slots;

    smoother_ = gtsam::IncrementalFixedLagSmoother(lag_, isam_params);

    imu_params_ = gtsam::PreintegratedCombinedMeasurements::Params::MakeSharedU(config_.imu_gravity);
    imu_params_->accelerometerCovariance = gtsam::Matrix33::Identity() * config_.imu_acc_covariance;
    imu_params_->gyroscopeCovariance     = gtsam::Matrix33::Identity() * config_.imu_gyro_covariance;
    imu_params_->integrationCovariance   = gtsam::Matrix33::Identity() * config_.imu_integration_covariance;
    imu_params_->biasAccCovariance       = gtsam::Matrix33::Identity() * config_.imu_bias_acc_covariance;
    imu_params_->biasOmegaCovariance     = gtsam::Matrix33::Identity() * config_.imu_bias_gyro_covariance;

    setupNoiseModels();

    // Register built-in GPS factor provider
    gps_provider_ = std::make_shared<GpsFactorProvider>(config_);
    registerFactorProvider(gps_provider_);

    // Start background optimization worker thread
    worker_thread_ = std::thread(&BackendFixedLag::workerLoop, this);
}

BackendFixedLag::~BackendFixedLag() {
    stop_worker_.store(true, std::memory_order_release);
    kf_queue_cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void BackendFixedLag::registerFactorProvider(std::shared_ptr<IFactorProvider> provider) {
    if (!provider) {
        return;
    }
    std::lock_guard<std::mutex> lck(providers_mtx_);
    providers_.push_back(std::move(provider));
}

void BackendFixedLag::setupNoiseModels() {
    pose_noise_ = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector(config_.prior_pose_sigmas));
    vel_noise_  = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(config_.prior_vel_sigmas));
    bias_noise_ = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector(config_.prior_bias_sigmas));

    rel_pose_noise_ = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector(config_.rel_pose_sigmas));
    gps_noise_      = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(config_.gps_sigmas));
}

void BackendFixedLag::initializeWithNoise(double timestamp,
                                               const gtsam::Pose3& initial_pose,
                                               const gtsam::Vector3& initial_vel,
                                               const gtsam::imuBias::ConstantBias& initial_bias,
                                               const gtsam::noiseModel::Gaussian::shared_ptr& pose_noise,
                                               const gtsam::noiseModel::Gaussian::shared_ptr& vel_noise,
                                               const gtsam::noiseModel::Gaussian::shared_ptr& bias_noise) {
    // Clear any pending keyframes before resetting the graph
    {
        std::lock_guard<std::mutex> kf_lck(kf_queue_mtx_);
        kf_queue_.clear();
    }

    std::scoped_lock lck(graph_mtx_, imu_mtx_);

    current_timestamp_  = timestamp;
    last_imu_timestamp_ = timestamp;
    keyframe_counter_   = 0;

    active_keyframe_timestamps_.clear();

    latest_bias_ = initial_bias;
    accumulated_imu_ = std::make_unique<gtsam::PreintegratedCombinedMeasurements>(imu_params_, initial_bias);

    new_factors_.resize(0);
    new_values_.clear();
    new_timestamps_.clear();

    new_factors_.addPrior(X(0), initial_pose, pose_noise);
    new_factors_.addPrior(V(0), initial_vel, vel_noise);
    new_factors_.addPrior(B(0), initial_bias, bias_noise);

    new_values_.insert(X(0), initial_pose);
    new_values_.insert(V(0), initial_vel);
    new_values_.insert(B(0), initial_bias);

    new_timestamps_[X(0)] = timestamp;
    new_timestamps_[V(0)] = timestamp;
    new_timestamps_[B(0)] = timestamp;

    active_keyframe_timestamps_.push_back({0, timestamp});
    last_keyframe_pose_ = initial_pose;

    smoother_.update(new_factors_, new_values_, new_timestamps_);

    last_estimate_ = smoother_.calculateEstimate();

    new_factors_.resize(0);
    new_values_.clear();
    new_timestamps_.clear();

    // Populate read-only cache
    {
        std::lock_guard<std::mutex> cache_lck(cache_mtx_);
        cached_state_.timestamp  = timestamp;
        cached_state_.navstate   = gtsam::NavState(initial_pose, initial_vel);
        cached_state_.bias       = initial_bias;
        cached_trajectory_ = {{timestamp, initial_pose}};
    }

    // Reset all registered factor providers (GPS, Velocity, etc.)
    {
        std::lock_guard<std::mutex> prov_lck(providers_mtx_);
        for (auto& provider : providers_) {
            provider->reset();
        }
    }

    is_initialized_.store(true, std::memory_order_release);

    PRINT_INFO(GREEN "[GTSAM] Backend initialized at t=%.9f\n" RESET, timestamp);
}

void BackendFixedLag::initialize(double timestamp,
                                      const gtsam::Pose3& initial_pose,
                                      const gtsam::Vector3& initial_vel,
                                      const gtsam::imuBias::ConstantBias& initial_bias) {
    initializeWithNoise(timestamp, initial_pose, initial_vel, initial_bias,
                        pose_noise_, vel_noise_, bias_noise_);
}

void BackendFixedLag::initialize(double timestamp,
                                      const gtsam::Pose3& initial_pose,
                                      const gtsam::Vector3& initial_vel,
                                      const gtsam::imuBias::ConstantBias& initial_bias,
                                      const Eigen::Matrix<double, 6, 6>& initial_pose_cov,
                                      const Eigen::Matrix3d& initial_vel_cov,
                                      const Eigen::Matrix<double, 6, 6>& initial_bias_cov) {
    auto init_pose_noise = GTSAMUtils::toGtsamNoiseModelEigClamp(initial_pose_cov);
    auto init_vel_noise  = GTSAMUtils::toGtsamNoiseModelEigClamp(initial_vel_cov);
    auto init_bias_noise = GTSAMUtils::toGtsamNoiseModelEigClamp(initial_bias_cov, 1e-10, 1e-10);

    initializeWithNoise(timestamp, initial_pose, initial_vel, initial_bias,
                        init_pose_noise, init_vel_noise, init_bias_noise);
}

void BackendFixedLag::processImu(double timestamp, const gtsam::Vector3& acc, const gtsam::Vector3& gyro) {
    if (!is_initialized_.load(std::memory_order_acquire)) {
        PRINT_DEBUG(YELLOW "[GTSAM WARNING] Backend not initialized. Skipping IMU preintegration.\n" RESET);
        return;
    }

    std::lock_guard<std::mutex> lck(imu_mtx_);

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

void BackendFixedLag::processKeyframe(double timestamp, const gtsam::Pose3& new_pose) {
    Eigen::Matrix<double, 6, 6> default_cov = rel_pose_noise_->covariance();
    processKeyframe(timestamp, new_pose, default_cov);
}

void BackendFixedLag::processKeyframe(double timestamp,
                                           const gtsam::Pose3& new_pose,
                                           const Eigen::Matrix<double, 6, 6>& rel_pose_cov) {
    if (!is_initialized_.load(std::memory_order_acquire)) {
        PRINT_DEBUG(YELLOW "[GTSAM WARNING] Backend not initialized. Skipping keyframe update.\n" RESET);
        return;
    }

    // 1. Covariance -> NoiseModel conversion (unlocked)
    gtsam::noiseModel::Gaussian::shared_ptr dynamic_noise = GTSAMUtils::toGtsamNoiseModel(rel_pose_cov);

    // 2. Snapshot preintegrated IMU synchronously at exact keyframe timestamp (< 1 us)
    PendingKeyframe kf;
    kf.timestamp = timestamp;
    kf.pose = new_pose;
    kf.noise = std::move(dynamic_noise);
    {
        std::lock_guard<std::mutex> imu_lck(imu_mtx_);
        if (accumulated_imu_->deltaTij() < config_.imu_min_integration_dt) {
            PRINT_DEBUG(YELLOW "[GTSAM WARNING] No IMU measurements integrated. Skipping keyframe update.\n" RESET);
            return;
        }
        kf.imu_meas = *accumulated_imu_;
        accumulated_imu_->resetIntegrationAndSetBias(latest_bias_);
    }

    // 3. Hand off to background optimization thread
    size_t q_size = 0;
    {
        std::lock_guard<std::mutex> q_lck(kf_queue_mtx_);
        kf_queue_.push_back(std::move(kf));
        q_size = kf_queue_.size();
    }
    if (q_size > 3) {
        PRINT_WARNING(YELLOW "[GTSAM] Backend keyframe queue backlog: %zu frames\n" RESET, q_size);
    }
    kf_queue_cv_.notify_one();
}

void BackendFixedLag::workerLoop() {
    while (true) {
        PendingKeyframe kf;
        {
            std::unique_lock<std::mutex> q_lck(kf_queue_mtx_);
            kf_queue_cv_.wait(q_lck, [this] {
                return stop_worker_.load(std::memory_order_acquire) || !kf_queue_.empty();
            });

            if (stop_worker_.load(std::memory_order_acquire) && kf_queue_.empty()) {
                break;
            }

            kf = std::move(kf_queue_.front());
            kf_queue_.pop_front();
        }

        processKeyframeWorker(std::move(kf));
    }
}

void BackendFixedLag::processKeyframeWorker(PendingKeyframe&& kf) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    if (!is_initialized_.load(std::memory_order_acquire)) {
        PRINT_DEBUG(YELLOW "[GTSAM WARNING] Backend not initialized. Skipping keyframe update.\n" RESET);
        return;
    }

    bool dump_debug = false;
    gtsam::NonlinearFactorGraph debug_graph;
    gtsam::Values debug_values;

    double update_ms = 0.0;
    double estimate_ms = 0.0;
    size_t window_size = 0;

    {
        std::lock_guard<std::mutex> graph_lck(graph_mtx_);

        keyframe_counter_++;
        size_t prev_k = keyframe_counter_ - 1;
        size_t curr_k = keyframe_counter_;
        current_timestamp_ = kf.timestamp;

        gtsam::Pose3 rel_pose_meas = last_keyframe_pose_.between(kf.pose);

        // 1. Add IMU + BetweenFactor + predicted X(curr_k), V(curr_k), B(curr_k)
        new_factors_.add(gtsam::CombinedImuFactor(X(prev_k), V(prev_k),
                                                  X(curr_k), V(curr_k),
                                                  B(prev_k), B(curr_k),
                                                  kf.imu_meas));
        new_factors_.add(gtsam::BetweenFactor<gtsam::Pose3>(X(prev_k), X(curr_k), rel_pose_meas, kf.noise));

        gtsam::Pose3 pose_k = smoother_.calculateEstimate<gtsam::Pose3>(X(prev_k));
        gtsam::Vector3 vel_k = smoother_.calculateEstimate<gtsam::Vector3>(V(prev_k));
        gtsam::imuBias::ConstantBias prev_bias = smoother_.calculateEstimate<gtsam::imuBias::ConstantBias>(B(prev_k));

        gtsam::NavState prev_state(pose_k, vel_k);
        gtsam::NavState predicted_state = kf.imu_meas.predict(prev_state, prev_bias);

        new_values_.insert(X(curr_k), predicted_state.pose());
        new_values_.insert(V(curr_k), predicted_state.velocity());
        new_values_.insert(B(curr_k), prev_bias);

        new_timestamps_[X(curr_k)] = kf.timestamp;
        new_timestamps_[V(curr_k)] = kf.timestamp;
        new_timestamps_[B(curr_k)] = kf.timestamp;

        active_keyframe_timestamps_.push_back({curr_k, kf.timestamp});

        // 2. Estimate view including predicted X(curr_k) and stage provider factors
        last_estimate_.insert(X(curr_k), predicted_state.pose());

        std::vector<std::shared_ptr<IFactorProvider>> providers_snapshot;
        {
            std::lock_guard<std::mutex> prov_lck(providers_mtx_);
            providers_snapshot = providers_;
        }
        FactorContext ctx{
            kf.timestamp,
            curr_k,
            last_estimate_,
            active_keyframe_timestamps_,
            config_.gps_max_time_diff
        };
        // Invoke all registered factor providers (GPS, Velocity, ZUPT, etc.) to stage new factors (and values/timestamps if applicable)
        for (auto& provider : providers_snapshot) {
            provider->produceFactors(ctx, new_factors_, new_values_, new_timestamps_);
        }

        // 3. Single smoother update with IMU + Between + GPS/alignment + (e.g. ZUPT, Velocity, etc) factors
        try {
            const auto t_upd_0 = Clock::now();
            smoother_.update(new_factors_, new_values_, new_timestamps_);
            const auto t_upd_1 = Clock::now();
            update_ms = std::chrono::duration<double, std::milli>(t_upd_1 - t_upd_0).count();
        } catch (const gtsam::IndeterminantLinearSystemException& e) {
            gtsam::Key faulty_key = e.nearbyVariable();
            gtsam::Symbol sym(faulty_key);

            PRINT_ERROR(RED "[GTSAM FATAL] Indeterminant system exception triggered!\n" RESET);
            std::cerr << "Faulty Key Index: " << faulty_key << " (" << sym.chr() << sym.index() << ")" << std::endl;
            new_factors_.print("Factors causing failure:\n");
            new_values_.print("Values causing failure:\n");

            if (config_.debug_dump_graph_on_exception) {
                dump_debug = true;
                debug_values = smoother_.getLinearizationPoint();
                for (const auto& kv : new_values_) {
                    if (!debug_values.exists(kv.key)) {
                        debug_values.insert(kv.key, kv.value);
                    }
                }
                debug_graph = smoother_.getFactors();
                debug_graph.push_back(new_factors_);
            }

            if (!dump_debug) {
                throw;
            }
        }

        if (!dump_debug) {
            new_factors_.resize(0);
            new_values_.clear();
            new_timestamps_.clear();
            last_keyframe_pose_ = kf.pose;

            const auto t_est_0 = Clock::now();
            last_estimate_ = smoother_.calculateEstimate();
            pruneMarginalizedKeyframes(last_estimate_);
            const auto t_est_1 = Clock::now();
            estimate_ms = std::chrono::duration<double, std::milli>(t_est_1 - t_est_0).count();

            // Capture graph for visualization
            graph_inspector_.maybeCapture(kf.timestamp, smoother_, last_estimate_);
            
            // Cache current state and trajectory
            gtsam::NavState latest_nav(last_estimate_.at<gtsam::Pose3>(X(curr_k)),
                                       last_estimate_.at<gtsam::Vector3>(V(curr_k)));
            gtsam::imuBias::ConstantBias latest_bias = last_estimate_.at<gtsam::imuBias::ConstantBias>(B(curr_k));

            window_size = active_keyframe_timestamps_.size();

            std::vector<TimedPose> traj;
            traj.reserve(window_size);
            for (const auto& [kf_id, kf_time] : active_keyframe_timestamps_) {
                traj.push_back({kf_time, last_estimate_.at<gtsam::Pose3>(X(kf_id))});
            }

            Eigen::Matrix<double, 6, 6> latest_pose_cov = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix3d latest_vel_cov = Eigen::Matrix3d::Zero();
            try {
                latest_pose_cov = smoother_.marginalCovariance(X(curr_k));
                latest_vel_cov  = smoother_.marginalCovariance(V(curr_k));
            } catch (const std::exception& e) {
                PRINT_DEBUG(YELLOW "[GTSAM] Marginal covariance unavailable yet: %s\n" RESET, e.what());
            }

            {
                std::lock_guard<std::mutex> cache_lck(cache_mtx_);
                cached_state_.timestamp = kf.timestamp;
                cached_state_.navstate = latest_nav;
                cached_state_.bias = latest_bias;
                cached_state_.pose_cov = latest_pose_cov;
                cached_state_.vel_cov = latest_vel_cov;
                cached_trajectory_ = std::move(traj);
            }

            {
                std::lock_guard<std::mutex> imu_lck(imu_mtx_);
                latest_bias_ = latest_bias;
            }
        }
    }

    if (dump_debug) {
        std::filesystem::create_directories(config_.debug_dump_dir);
        std::string full_path = config_.debug_dump_dir + "/" + config_.debug_dump_filename;
        debug_graph.saveGraph(full_path, debug_values);
        PRINT_ERROR(YELLOW "[GTSAM FATAL] graph saved in %s!\n" RESET, full_path.c_str());
        throw std::runtime_error("GTSAM IndeterminantLinearSystemException");
    }

    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    PRINT_INFO(GREEN "[GTSAM TIME] kf %zu (win=%zu): total=%.2f ms | update=%.2f ms | est=%.2f ms\n" RESET,
               keyframe_counter_, window_size, total_ms, update_ms, estimate_ms);
}

bool BackendFixedLag::processGps(double timestamp,
                                const gtsam::Point3& gps_position_enu,
                                const gtsam::Point3& body_P_antenna) {
    return processGps(timestamp,
                      Eigen::Vector3d(gps_position_enu),
                      gps_noise_->covariance(),
                      body_P_antenna);
}

bool BackendFixedLag::processGps(double timestamp,
                                const gtsam::Point3& gps_position_enu) {
    return processGps(timestamp,
                      Eigen::Vector3d(gps_position_enu),
                      gps_noise_->covariance(),
                      std::nullopt);
}

bool BackendFixedLag::processGps(double timestamp,
                                const Eigen::Vector3d& gps_position_enu,
                                const Eigen::Matrix3d& cov_enu,
                                const std::optional<gtsam::Point3>& body_P_antenna) {
    if (!is_initialized_.load(std::memory_order_acquire) || !gps_provider_) {
        return false;
    }
    return gps_provider_->pushMeasurement(timestamp, gps_position_enu, cov_enu, body_P_antenna);
}

void BackendFixedLag::pruneMarginalizedKeyframes(const gtsam::Values& estimate) {
    while (!active_keyframe_timestamps_.empty() &&
           !estimate.exists(X(active_keyframe_timestamps_.front().first))) {
        active_keyframe_timestamps_.pop_front();
    }
}

// ============================================================================
// Non-blocking / O(1) Readers
// ============================================================================

gtsam::NavState BackendFixedLag::getCurrentNavState() const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    return cached_state_.navstate;
}

gtsam::imuBias::ConstantBias BackendFixedLag::getCurrentBias() const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    return cached_state_.bias;
}

size_t BackendFixedLag::getNumStates() const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    return cached_trajectory_.size();
}

BackendState BackendFixedLag::getBackendState() const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    BackendState state = cached_state_;
    state.numStates = cached_trajectory_.size();
    return state;
}

std::vector<TimedPose> BackendFixedLag::getActiveTrajectory() const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    return cached_trajectory_;
}

void BackendFixedLag::updateConfig(const BackendOptions& config) {
    {
        std::lock_guard<std::mutex> lck(graph_mtx_);
        config_ = config;
        lag_ = config.lag_seconds;
    }
    if (gps_provider_) {
        gps_provider_->updateConfig(config);
    }
}

EnuEstimate BackendFixedLag::getLatestEnuEstimate(const Eigen::Vector3d& p_ANTinI) const {
    EnuEstimate out;
    if (!is_initialized_.load(std::memory_order_acquire) || !gps_provider_) {
        return out;
    }

    GpsEnuAligner::Result align;
    if (!gps_provider_->getAlignmentResult(align)) {
        return out;
    }

    BackendState state;
    {
        std::lock_guard<std::mutex> lck(cache_mtx_);
        state = cached_state_;
    }

    const gtsam::Pose3& T_ItoG = state.navstate.pose();
    const Eigen::Matrix3d R_ItoG = T_ItoG.rotation().matrix();

    const Eigen::Vector3d p_G = T_ItoG.translation() + R_ItoG * p_ANTinI;
    out.pos_enu = align.gToEnu(p_G);

    const Eigen::Matrix3d cov_body = state.pose_cov.block<3, 3>(3, 3);
    const Eigen::Matrix3d cov_G = R_ItoG * cov_body * R_ItoG.transpose();
    out.cov_enu = align.rotateCovGtoE(cov_G);

    out.timestamp = state.timestamp;
    out.valid = true;
    return out;
}

bool BackendFixedLag::getGpsAlignmentResult(GpsEnuAligner::Result& out) const {
    if (!gps_provider_) {
        return false;
    }
    return gps_provider_->getAlignmentResult(out);
}

bool BackendFixedLag::getFirstGpsAlignmentResult(GpsEnuAligner::Result& out) const {
    if (!gps_provider_) {
        return false;
    }
    return gps_provider_->getFirstAlignmentResult(out);
}