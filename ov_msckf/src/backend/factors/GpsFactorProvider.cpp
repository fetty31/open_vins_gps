#include "GpsFactorProvider.h"
#include "utils/print.h"

using namespace ov_gtsam_backend;
using gtsam::symbol_shorthand::X;

GpsFactorProvider::GpsFactorProvider(const BackendOptions& config)
    : config_(config),
      aligner_(config.gps_aligner_config) {}

void GpsFactorProvider::updateConfig(const BackendOptions& config) {
    std::lock_guard<std::mutex> lck(cfg_mtx_);
    config_ = config;
}

bool GpsFactorProvider::pushMeasurement(double timestamp,
                                        const Eigen::Vector3d& gps_position_enu,
                                        const Eigen::Matrix3d& cov_enu,
                                        const std::optional<gtsam::Point3>& body_P_antenna) {
    bool active = false;
    {
        std::lock_guard<std::mutex> lck(cfg_mtx_);
        active = config_.gps_active;
    }
    if (!active) {
        return false;
    }
    if (!gps_position_enu.allFinite() || !cov_enu.allFinite()) {
        return false;
    }

    std::lock_guard<std::mutex> lck(queue_mtx_);
    if (!queue_.empty() && timestamp < queue_.back().timestamp) {
        PRINT_DEBUG(YELLOW "[GTSAM - GPS] Out-of-order GPS timestamp %.9f < %.9f, ignoring.\n" RESET,
                    timestamp, queue_.back().timestamp);
        return false;
    }

    queue_.push_back({timestamp, gps_position_enu, cov_enu, body_P_antenna});
    while (queue_.size() > 200) {
        queue_.pop_front();
    }
    return true;
}

void GpsFactorProvider::reset() {
    {
        std::lock_guard<std::mutex> lck(queue_mtx_);
        queue_.clear();
    }
    {
        std::lock_guard<std::mutex> lck(align_mtx_);
        cached_align_ = GpsEnuAligner::Result{};
    }
    align_vars_inserted_ = false;
    reset_requested_.store(true, std::memory_order_release);
}

void GpsFactorProvider::produceFactors(const FactorContext& ctx,
                                        gtsam::NonlinearFactorGraph& out_factors,
                                        gtsam::Values& out_values,
                                        gtsam::FixedLagSmoother::KeyTimestampMap& out_timestamps) {
    if (reset_requested_.exchange(false, std::memory_order_acq_rel)) {
        aligner_.reset();
    }

    std::deque<PendingGps> ready_gps;
    {
        std::lock_guard<std::mutex> lck(queue_mtx_);
        while (!queue_.empty() && queue_.front().timestamp <= ctx.current_kf_timestamp) {
            ready_gps.push_back(std::move(queue_.front()));
            queue_.pop_front();
        }
    }

    if (align_vars_inserted_) {
        out_timestamps[Y(0)] = ctx.current_kf_timestamp;
        out_timestamps[T(0)] = ctx.current_kf_timestamp;

        // Sync live optimized alignment back into cached_align_ for readers
        if (ctx.estimate.exists(Y(0)) && ctx.estimate.exists(T(0))) {
            std::lock_guard<std::mutex> lck(align_mtx_);
            cached_align_.psi = ctx.estimate.at<double>(Y(0));
            cached_align_.p_EinG = ctx.estimate.at<gtsam::Point3>(T(0));
        }
    }

    if (ready_gps.empty() || !ctx.hasActiveKeyframes()) {
        return;
    }

    double max_time_diff = 0.05;
    {
        std::lock_guard<std::mutex> lck(cfg_mtx_);
        max_time_diff = config_.gps_max_time_diff;
    }

    const double oldest_kf_time = ctx.oldestKeyframeTime();

    while (!ready_gps.empty()) {
        PendingGps gps = std::move(ready_gps.front());
        ready_gps.pop_front();

        // Discard fixes that slid behind the active fixed-lag window
        if (gps.timestamp < oldest_kf_time - max_time_diff) {
            continue;
        }

        // Stage 1: Solve 4-DoF ENU -> G alignment using interpolated smoother poses
        if (!aligner_.isAligned()) {
            gtsam::Pose3 T_interp;
            if (!ctx.interpolatePose(gps.timestamp, T_interp, max_time_diff)) {
                continue;
            }
            Eigen::Vector3d p_ant = gps.body_P_antenna.has_value()
                                        ? Eigen::Vector3d(*gps.body_P_antenna)
                                        : Eigen::Vector3d::Zero();

            PRINT_DEBUG(RED "[GTSAM - GPS] Adding new GPS measurement to aligner (%d pairs)\n" RESET,
                        aligner_.numPairs());

            if (aligner_.addMeasurement(T_interp, p_ant, gps.meas_ENU, gps.cov_ENU)) {
                const auto& res = aligner_.result();
                {
                    std::lock_guard<std::mutex> lck(align_mtx_);
                    cached_align_ = res;
                    first_cached_align_ = res;
                }

                if (!align_vars_inserted_ && config_.gps_alignment_online) {
                    out_values.insert(Y(0), res.psi);
                    out_values.insert(T(0), gtsam::Point3(res.p_EinG));

                    // Weak priors to keep the initial system well-conditioned
                    auto yaw_prior_noise = gtsam::noiseModel::Isotropic::Sigma(1, 0.5);   // ~28 deg
                    auto trans_prior_noise = gtsam::noiseModel::Isotropic::Sigma(3, 5.0); // 5 m
                    out_factors.addPrior(Y(0), res.psi, yaw_prior_noise);
                    out_factors.addPrior(T(0), gtsam::Point3(res.p_EinG), trans_prior_noise);

                    out_timestamps[Y(0)] = ctx.current_kf_timestamp;
                    out_timestamps[T(0)] = ctx.current_kf_timestamp;
                    align_vars_inserted_ = true;
                }
                PRINT_INFO(GREEN "[GTSAM - GPS] 4-DoF ENU->G alignment solved! yaw=%.2f deg, t=[%.2f, %.2f, %.2f], rms=%.2f m (%d inliers)\n" RESET,
                           res.psi * 180.0 / M_PI, res.p_EinG.x(), res.p_EinG.y(), res.p_EinG.z(),
                           res.resid_rms, res.num_inliers);
            }
            continue;
        }

        // Stage 2: Find closest node in the graph
        size_t best_kf_id = 0;
        double min_dt = 0.0;
        if (!ctx.findNearestKeyframe(gps.timestamp, best_kf_id, max_time_diff, &min_dt)) {
            PRINT_DEBUG(RED "[GTSAM - GPS] No matching keyframe within %.4fs\n" RESET, max_time_diff);
            continue;
        }

        // Stage 3: Add new gps factor
        if (config_.gps_alignment_online)
        {
            // Add custom GpsEnuFactor, which will also optimize the ENU-to-G alignment
            auto base_noise = GTSAMUtils::toGtsamNoiseModelEigClamp(gps.cov_ENU);
            auto robust_noise = gtsam::noiseModel::Robust::Create(
                gtsam::noiseModel::mEstimator::Huber::Create(2.796), base_noise);

            Eigen::Vector3d p_ant = gps.body_P_antenna.has_value()
                                    ? Eigen::Vector3d(*gps.body_P_antenna)
                                    : Eigen::Vector3d::Zero();
        
            out_factors.add(GpsEnuFactor(X(best_kf_id), Y(0), T(0),
                                        gtsam::Point3(gps.meas_ENU),
                                        gtsam::Point3(p_ant),
                                        robust_noise));
        }else{
            // Get fixed alignment and add standard GPS factor
            const auto& align = aligner_.result();
            gtsam::Point3 gps_in_G(align.enuToG(gps.meas_ENU));
            Eigen::Matrix3d cov_in_G = align.rotateCovEtoG(gps.cov_ENU);

            auto base_noise = GTSAMUtils::toGtsamNoiseModelEigClamp(cov_in_G);
            auto robust_noise = gtsam::noiseModel::Robust::Create(
                gtsam::noiseModel::mEstimator::Huber::Create(2.796), base_noise);

            const gtsam::Key target_key = X(best_kf_id);
            if (gps.body_P_antenna.has_value()) {
                out_factors.add(gtsam::GPSFactorArm(target_key, gps_in_G, *gps.body_P_antenna, robust_noise));
            } else {
                out_factors.add(gtsam::GPSFactor(target_key, gps_in_G, robust_noise));
            }
        }

        PRINT_DEBUG(RED "[GTSAM - GPS] Aligned GPS factor queued at t=%.9f (matched kf %zu, dt=%.4fs)\n" RESET,
                    gps.timestamp, best_kf_id, min_dt);
    }
}

bool GpsFactorProvider::getAlignmentResult(GpsEnuAligner::Result& out) const {
    std::lock_guard<std::mutex> lck(align_mtx_);
    if (!cached_align_.valid) {
        return false;
    }
    out = cached_align_;
    return true;
}

bool GpsFactorProvider::getFirstAlignmentResult(GpsEnuAligner::Result& out) const {
    std::lock_guard<std::mutex> lck(align_mtx_);
    if (!cached_align_.valid) {
        return false;
    }
    out = cached_align_;
    return true;
}