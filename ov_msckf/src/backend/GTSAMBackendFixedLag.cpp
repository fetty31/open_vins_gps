#include "GTSAMBackendFixedLag.h"
#include <gtsam/nonlinear/ISAM2Params.h>

using namespace ov_gtsam_backend;

GTSAMBackendFixedLag::GTSAMBackendFixedLag(const BackendOptions& config)
    : config_(config),
      lag_(config.lag_seconds),
      is_initialized_(false),
      last_imu_timestamp_(-1.0),
      keyframe_counter_(0) {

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
    
    gps_aligner_ = GpsEnuAligner(config.gps_aligner_config);

    setupNoiseModels();
    
    // Start worker thread
    worker_thread_ = std::thread(&GTSAMBackendFixedLag::workerLoop, this);
}

GTSAMBackendFixedLag::~GTSAMBackendFixedLag() {
    stop_worker_.store(true, std::memory_order_release);
    kf_queue_cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void GTSAMBackendFixedLag::setupNoiseModels() {
    pose_noise_ = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector(config_.prior_pose_sigmas));
    vel_noise_  = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(config_.prior_vel_sigmas));
    bias_noise_ = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector(config_.prior_bias_sigmas));

    rel_pose_noise_ = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector(config_.rel_pose_sigmas));
    gps_noise_      = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(config_.gps_sigmas));
}

void GTSAMBackendFixedLag::initializeWithNoise(double timestamp, 
                                            const gtsam::Pose3& initial_pose, 
                                            const gtsam::Vector3& initial_vel, 
                                            const gtsam::imuBias::ConstantBias& initial_bias,
                                            const gtsam::noiseModel::Gaussian::shared_ptr& pose_noise,
                                            const gtsam::noiseModel::Gaussian::shared_ptr& vel_noise,
                                            const gtsam::noiseModel::Gaussian::shared_ptr& bias_noise)
{
    // Clear any pending keyframes before resetting the graph
    {
        std::lock_guard<std::mutex> kf_lck(kf_queue_mtx_);
        kf_queue_.clear();
    }

    std::scoped_lock lck(graph_mtx_, imu_mtx_, gps_mtx_);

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
        cached_align_result_ = GpsEnuAligner::Result{};
    }

    // GPS reset
    gps_aligner_.reset(); 
    gps_queue_.clear();

    is_initialized_.store(true, std::memory_order_release);

    PRINT_INFO(GREEN "[GTSAM] Backend initialized at t=%.9f\n" RESET, timestamp);
}

void GTSAMBackendFixedLag::initialize(double timestamp,
                                      const gtsam::Pose3& initial_pose,
                                      const gtsam::Vector3& initial_vel,
                                      const gtsam::imuBias::ConstantBias& initial_bias) {
    initializeWithNoise(timestamp, initial_pose, initial_vel, initial_bias,
                        pose_noise_, vel_noise_, bias_noise_);
}

void GTSAMBackendFixedLag::initialize(double timestamp,
                                    const gtsam::Pose3& initial_pose,
                                    const gtsam::Vector3& initial_vel,
                                    const gtsam::imuBias::ConstantBias& initial_bias,
                                    const Eigen::Matrix<double, 6, 6>& initial_pose_cov,
                                    const Eigen::Matrix3d& initial_vel_cov,
                                    const Eigen::Matrix<double, 6, 6>& initial_bias_cov) 
{
    auto init_pose_noise = GTSAMUtils::toGtsamNoiseModelEigClamp(initial_pose_cov);
    auto init_vel_noise  = GTSAMUtils::toGtsamNoiseModelEigClamp(initial_vel_cov);
    auto init_bias_noise = GTSAMUtils::toGtsamNoiseModelEigClamp(initial_bias_cov, 1e-10, 1e-10);

    initializeWithNoise(timestamp, initial_pose, initial_vel, initial_bias,
                            init_pose_noise, init_vel_noise, init_bias_noise);
}

void GTSAMBackendFixedLag::processImu(double timestamp, const gtsam::Vector3& acc, const gtsam::Vector3& gyro) {
    // Lock-free early exit before initialization
    if (!is_initialized_.load(std::memory_order_acquire)) {
        PRINT_DEBUG(YELLOW "[GTSAM WARNING] Backend not initialized. Skipping IMU preintegration.\n" RESET);
        return;
    }

    // Only locks imu_mtx_ — never blocked by smoother_.update() or ROS publishers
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

void GTSAMBackendFixedLag::processKeyframe(double timestamp, const gtsam::Pose3& new_pose) {
    // rel_pose_noise_ is immutable after construction; safe without locking
    Eigen::Matrix<double, 6, 6> default_cov = rel_pose_noise_->covariance();
    processKeyframe(timestamp, new_pose, default_cov);
}

void GTSAMBackendFixedLag::processKeyframe(double timestamp,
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

void GTSAMBackendFixedLag::workerLoop() {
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

void GTSAMBackendFixedLag::processKeyframeWorker(PendingKeyframe&& kf) 
{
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

    // 3. Graph update + estimate cache (graph_mtx_)
    {
        std::lock_guard<std::mutex> graph_lck(graph_mtx_);

        keyframe_counter_++;
        size_t prev_k = keyframe_counter_ - 1;
        size_t curr_k = keyframe_counter_;
        current_timestamp_ = kf.timestamp;

        gtsam::Pose3 rel_pose_meas = last_keyframe_pose_.between(kf.pose);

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
            const gtsam::Values estimate = smoother_.calculateEstimate();
            pruneMarginalizedKeyframes(estimate);
            const auto t_est_1 = Clock::now();
            estimate_ms = std::chrono::duration<double, std::milli>(t_est_1 - t_est_0).count();

            // Capture graph for visualization purposes
            graph_inspector_.maybeCapture(kf.timestamp, smoother_, estimate);

            // Drain buffered GPS fixes: 
            //      1. feeds GpsEnuAligner until aligned
            //      2. stages aligned GPSFactor(Arm) into new_factors_
            drainGpsQueueLocked(kf.timestamp, estimate);

            window_size = active_keyframe_timestamps_.size();

            gtsam::NavState latest_nav(estimate.at<gtsam::Pose3>(X(curr_k)),
                                       estimate.at<gtsam::Vector3>(V(curr_k)));
            gtsam::imuBias::ConstantBias latest_bias = estimate.at<gtsam::imuBias::ConstantBias>(B(curr_k));

            std::vector<TimedPose> traj;
            traj.reserve(window_size);
            for (const auto& [kf_id, kf_time] : active_keyframe_timestamps_) {
                traj.push_back({kf_time, estimate.at<gtsam::Pose3>(X(kf_id))});
            }

            // Extract marginal covariances for the latest keyframe under graph_mtx_
            // Note: marginalCovariance() throws if the system is underconstrained at startup, so guard it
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
                if (gps_aligner_.isAligned()) {
                    cached_align_result_ = gps_aligner_.result();
                }
            }

            {
                std::lock_guard<std::mutex> imu_lck(imu_mtx_);
                latest_bias_ = latest_bias;
            }
        }
    }

    // 4. Perform disk I/O outside all locks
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

bool GTSAMBackendFixedLag::processGps(double timestamp,
                                      const gtsam::Point3& gps_position_enu,
                                      const gtsam::Point3& body_P_antenna) {
    return processGps(timestamp,
                      Eigen::Vector3d(gps_position_enu),
                      gps_noise_->covariance(),
                      body_P_antenna);
}

bool GTSAMBackendFixedLag::processGps(double timestamp,
                                      const gtsam::Point3& gps_position_enu) {
    return processGps(timestamp,
                      Eigen::Vector3d(gps_position_enu),
                      gps_noise_->covariance(),
                      std::nullopt);
}

bool GTSAMBackendFixedLag::processGps(double timestamp,
                                      const Eigen::Vector3d& gps_position_enu,
                                      const Eigen::Matrix3d& cov_enu,
                                      const std::optional<gtsam::Point3>& body_P_antenna) 
{
    if (!config_.gps_active) {
        return false;
    }

    if (!is_initialized_.load(std::memory_order_acquire)) {
        PRINT_DEBUG(YELLOW "[GTSAM WARNING] Backend not initialized. Skipping GPS update.\n" RESET);
        return false;
    }
    if (!gps_position_enu.allFinite() || !cov_enu.allFinite()) {
        return false;
    }

    std::lock_guard<std::mutex> lck(gps_mtx_);

    if (!gps_queue_.empty() && timestamp < gps_queue_.back().timestamp) {
        PRINT_DEBUG(YELLOW "[GTSAM - GPS] Out-of-order GPS timestamp %.9f < %.9f, ignoring.\n" RESET,
                    timestamp, gps_queue_.back().timestamp);
        return false;
    }

    gps_queue_.push_back({timestamp, gps_position_enu, cov_enu, body_P_antenna});
    while (gps_queue_.size() > 200) {
        gps_queue_.pop_front();
    }
    return true;
}

void GTSAMBackendFixedLag::drainGpsQueueLocked(double current_kf_timestamp,
                                               const gtsam::Values& estimate) 
{
    // Assumes graph_mtx_ is already held by caller (processKeyframeWorker).
    // Lock hierarchy: graph_mtx_ -> gps_mtx_ (processGps only locks gps_mtx_).
    std::deque<PendingGps> ready_gps;
    {
        std::lock_guard<std::mutex> gps_lck(gps_mtx_);
        while (!gps_queue_.empty() && gps_queue_.front().timestamp <= current_kf_timestamp) {
            ready_gps.push_back(std::move(gps_queue_.front()));
            gps_queue_.pop_front();
        }
    }

    if (ready_gps.empty() || active_keyframe_timestamps_.empty()) {
        return;
    }

    const double oldest_kf_time = active_keyframe_timestamps_.front().second;

    while (!ready_gps.empty()) {
        PendingGps gps = std::move(ready_gps.front());
        ready_gps.pop_front();

        // Discard fixes that slid behind the active fixed-lag window
        if (gps.timestamp < oldest_kf_time - config_.gps_max_time_diff) {
            continue;
        }

        // 1. Stage 1: Solve 4-DoF ENU -> G alignment using interpolated smoother poses
        if (!gps_aligner_.isAligned()) {
            gtsam::Pose3 T_interp;
            if (!interpolatePoseInWindow(gps.timestamp, estimate, T_interp)) {
                continue;
            }
            Eigen::Vector3d p_ant = gps.body_P_antenna.has_value()
                                        ? Eigen::Vector3d(*gps.body_P_antenna)
                                        : Eigen::Vector3d::Zero();
            
            PRINT_DEBUG(RED "[GTSAM - GPS] Adding new GPS measurement to aligner (%d pairs)\n" RESET, gps_aligner_.numPairs());

            if (gps_aligner_.addMeasurement(T_interp, p_ant, gps.meas_ENU, gps.cov_ENU)) {
                const auto& res = gps_aligner_.result();
                PRINT_INFO(GREEN "[GTSAM - GPS] 4-DoF ENU->G alignment solved! yaw=%.2f deg, t=[%.2f, %.2f, %.2f], rms=%.2f m (%d inliers)\n" RESET,
                           res.psi * 180.0 / M_PI, res.p_EinG.x(), res.p_EinG.y(), res.p_EinG.z(),
                           res.resid_rms, res.num_inliers);
            }
            continue;
        }

        // 2. Stage 2: Transform ENU measurement & covariance into GTSAM frame G and attach to keyframe
        gtsam::Key target_key;
        if (!syncWithKeyframe(gps.timestamp, config_.gps_max_time_diff, target_key)) {
            continue;
        }

        const auto& align = gps_aligner_.result();
        gtsam::Point3 gps_in_G(align.enuToG(gps.meas_ENU));
        Eigen::Matrix3d cov_in_G = align.rotateCovEtoG(gps.cov_ENU);

        auto base_noise = GTSAMUtils::toGtsamNoiseModelEigClamp(cov_in_G);
        auto robust_noise = gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::Huber::Create(2.796), base_noise);

        if (gps.body_P_antenna.has_value()) {
            new_factors_.add(gtsam::GPSFactorArm(target_key, gps_in_G, *gps.body_P_antenna, robust_noise));
        } else {
            new_factors_.add(gtsam::GPSFactor(target_key, gps_in_G, robust_noise));
        }
        PRINT_DEBUG(RED "[GTSAM - GPS] Aligned GPS factor queued at t=%.9f\n" RESET, gps.timestamp);
    }
}

bool GTSAMBackendFixedLag::syncWithKeyframe(double timestamp, double max_time_diff, gtsam::Key& target_key) {
    // Assumes graph_mtx_ is already held and active_keyframe_timestamps_ is non-empty
    if (timestamp < active_keyframe_timestamps_.front().second - max_time_diff) {
        PRINT_DEBUG(RED "[GTSAM - GPS] GPS timestamp %.9f is older than oldest active keyframe %.9f\n" RESET,
                    timestamp, active_keyframe_timestamps_.front().second);
        return false;
    }

    // Binary search for the first keyframe with kf_time >= timestamp
    auto it = std::lower_bound(
        active_keyframe_timestamps_.begin(),
        active_keyframe_timestamps_.end(),
        timestamp,
        [](const auto& entry, double t) { return entry.second < t; });

    size_t best_keyframe_id = 0;
    double min_dt = std::numeric_limits<double>::max();

    // Check candidate at `it` (first keyframe >= timestamp)
    if (it != active_keyframe_timestamps_.end()) {
        min_dt = std::abs(it->second - timestamp);
        best_keyframe_id = it->first;
    }

    // Check candidate just before `it` (last keyframe < timestamp)
    if (it != active_keyframe_timestamps_.begin()) {
        auto prev_it = std::prev(it);
        double dt_prev = std::abs(prev_it->second - timestamp);
        if (dt_prev < min_dt) {
            min_dt = dt_prev;
            best_keyframe_id = prev_it->first;
        }
    }

    if (min_dt > max_time_diff) {
        PRINT_DEBUG(RED "[GTSAM - GPS] Nearest keyframe time offset (%.4fs) exceeds max_time_diff\n" RESET, min_dt);
        return false;
    }

    target_key = X(best_keyframe_id);
    PRINT_DEBUG(BLUE "[GTSAM - GPS] GPS-Keyframe match found (matched kf %zu, dt=%.4fs)\n" RESET,
                best_keyframe_id, min_dt);
    return true;
}

bool GTSAMBackendFixedLag::interpolatePoseInWindow(double timestamp,
                                                   const gtsam::Values& estimate,
                                                   gtsam::Pose3& T_out) const {
    if (active_keyframe_timestamps_.empty()) {
        return false;
    }
    const double t_first = active_keyframe_timestamps_.front().second;
    const double t_last  = active_keyframe_timestamps_.back().second;

    if (timestamp < t_first - config_.gps_max_time_diff || timestamp > t_last) {
        return false;
    }

    auto it = std::lower_bound(
        active_keyframe_timestamps_.begin(),
        active_keyframe_timestamps_.end(),
        timestamp,
        [](const auto& entry, double t) { return entry.second < t; });

    if (it == active_keyframe_timestamps_.begin()) {
        T_out = estimate.at<gtsam::Pose3>(X(it->first));
        return true;
    }

    const auto& curr_entry = *it;
    const auto& prev_entry = *std::prev(it);

    gtsam::Pose3 T_prev = estimate.at<gtsam::Pose3>(X(prev_entry.first));
    gtsam::Pose3 T_curr = estimate.at<gtsam::Pose3>(X(curr_entry.first));

    double dt = curr_entry.second - prev_entry.second;
    if (dt < 1e-6) {
        T_out = T_curr;
        return true;
    }

    double alpha = std::clamp((timestamp - prev_entry.second) / dt, 0.0, 1.0);
    gtsam::Vector6 xi = gtsam::Pose3::Logmap(T_prev.between(T_curr));
    T_out = T_prev.compose(gtsam::Pose3::Expmap(alpha * xi));
    return true;
}

void GTSAMBackendFixedLag::pruneMarginalizedKeyframes(const gtsam::Values& estimate) {
    while (!active_keyframe_timestamps_.empty() &&
           !estimate.exists(X(active_keyframe_timestamps_.front().first))) {
        active_keyframe_timestamps_.pop_front();
    }
}

// ============================================================================
// Non-blocking / O(1) Readers (never contend with smoother_.update() or IMU)
// ============================================================================

gtsam::NavState GTSAMBackendFixedLag::getCurrentNavState() const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    return cached_state_.navstate;
}

gtsam::imuBias::ConstantBias GTSAMBackendFixedLag::getCurrentBias() const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    return cached_state_.bias;
}

size_t GTSAMBackendFixedLag::getNumStates() const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    return cached_trajectory_.size();
}

BackendState GTSAMBackendFixedLag::getBackendState() const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    BackendState state = cached_state_;
    state.numStates = cached_trajectory_.size();
    return state;
}

std::vector<TimedPose> GTSAMBackendFixedLag::getActiveTrajectory() const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    return cached_trajectory_;
}

void GTSAMBackendFixedLag::updateConfig(const BackendOptions& config) {
    std::lock_guard<std::mutex> lck(graph_mtx_);
    config_ = config;
    lag_ = config.lag_seconds;
}

EnuEstimate GTSAMBackendFixedLag::getLatestEnuEstimate(const Eigen::Vector3d& p_ANTinI) const {
    EnuEstimate out;
    if (!is_initialized_.load(std::memory_order_acquire)) {
        return out;
    }

    GpsEnuAligner::Result align;
    BackendState state;
    {
        std::lock_guard<std::mutex> lck(cache_mtx_);
        if (!cached_align_result_.valid) {
            return out;
        }
        align = cached_align_result_;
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

bool GTSAMBackendFixedLag::getGpsAlignmentResult(GpsEnuAligner::Result& out) const {
    std::lock_guard<std::mutex> lck(cache_mtx_);
    if (!cached_align_result_.valid) {
        return false;
    }
    out = cached_align_result_;
    return true;
}