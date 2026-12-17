#pragma once

#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/IncrementalFixedLagSmoother.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <string>
#include <utility>

namespace ov_gtsam_backend {

struct FactorContext {
    double current_kf_timestamp = 0.0;
    size_t current_kf_id = 0;
    const gtsam::Values& estimate;
    const std::deque<std::pair<size_t, double>>& active_keyframes; // (kf_id, timestamp)
    double default_max_time_diff = 0.05;

    bool hasActiveKeyframes() const { return !active_keyframes.empty(); }

    double oldestKeyframeTime() const {
        return active_keyframes.empty() ? 0.0 : active_keyframes.front().second;
    }

    double newestKeyframeTime() const {
        return active_keyframes.empty() ? 0.0 : active_keyframes.back().second;
    }

    /// Binary search for the nearest active keyframe within `max_time_diff`
    bool findNearestKeyframe(double timestamp,
                             size_t& out_kf_id,
                             double max_time_diff = -1.0,
                             double* out_dt = nullptr) const {
        if (active_keyframes.empty()) {
            return false;
        }
        const double thresh = (max_time_diff >= 0.0) ? max_time_diff : default_max_time_diff;

        if (timestamp < active_keyframes.front().second - thresh) {
            return false;
        }

        auto it = std::lower_bound(
            active_keyframes.begin(),
            active_keyframes.end(),
            timestamp,
            [](const auto& entry, double t) { return entry.second < t; });

        size_t best_id = 0;
        double min_dt = std::numeric_limits<double>::max();

        if (it != active_keyframes.end()) {
            min_dt = std::abs(it->second - timestamp);
            best_id = it->first;
        }
        if (it != active_keyframes.begin()) {
            auto prev_it = std::prev(it);
            double dt_prev = std::abs(prev_it->second - timestamp);
            if (dt_prev < min_dt) {
                min_dt = dt_prev;
                best_id = prev_it->first;
            }
        }

        if (min_dt > thresh) {
            return false;
        }

        out_kf_id = best_id;
        if (out_dt) {
            *out_dt = min_dt;
        }
        return true;
    }

    /// SE(3) geodesic interpolation between active keyframes in `estimate`
    bool interpolatePose(double timestamp,
                         gtsam::Pose3& out_pose,
                         double max_time_diff = -1.0) const {
        if (active_keyframes.empty()) {
            return false;
        }
        const double thresh = (max_time_diff >= 0.0) ? max_time_diff : default_max_time_diff;
        const double t_first = active_keyframes.front().second;
        const double t_last  = active_keyframes.back().second;

        if (timestamp < t_first - thresh || timestamp > t_last) {
            return false;
        }

        auto it = std::lower_bound(
            active_keyframes.begin(),
            active_keyframes.end(),
            timestamp,
            [](const auto& entry, double t) { return entry.second < t; });

        if (it == active_keyframes.begin()) {
            out_pose = estimate.at<gtsam::Pose3>(gtsam::symbol_shorthand::X(it->first));
            return true;
        }

        const auto& curr_entry = *it;
        const auto& prev_entry = *std::prev(it);

        gtsam::Pose3 T_prev = estimate.at<gtsam::Pose3>(gtsam::symbol_shorthand::X(prev_entry.first));
        gtsam::Pose3 T_curr = estimate.at<gtsam::Pose3>(gtsam::symbol_shorthand::X(curr_entry.first));

        double dt = curr_entry.second - prev_entry.second;
        if (dt < 1e-6) {
            out_pose = T_curr;
            return true;
        }

        double alpha = std::clamp((timestamp - prev_entry.second) / dt, 0.0, 1.0);
        gtsam::Vector6 xi = gtsam::Pose3::Logmap(T_prev.between(T_curr));
        out_pose = T_prev.compose(gtsam::Pose3::Expmap(alpha * xi));
        return true;
    }
};

class IFactorProvider {
public:
    virtual ~IFactorProvider() = default;

    virtual std::string name() const = 0;

    /// Clear queues and reset internal calibration/alignment state on backend reset
    virtual void reset() = 0;

    /// Drain measurements up to `ctx.current_kf_timestamp` and append factors to `out_factors`
    ///     and if applicable append new values and timestamps to `out_values` and `out_timestamps` 
    virtual void produceFactors(const FactorContext& ctx,
                            gtsam::NonlinearFactorGraph& out_factors,
                            gtsam::Values& out_values,
                            gtsam::FixedLagSmoother::KeyTimestampMap& out_timestamps) = 0;
};

} // namespace ov_gtsam_backend