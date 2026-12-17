#pragma once

#include "backend/factors/FactorProvider.h"
#include "backend/factors/GpsEnuFactor.h"
#include "backend/utils/GpsEnuAligner.h"
#include "backend/utils/GTSAMUtils.h"
#include "backend/BackendFixedLagOptions.h"

#include <gtsam/geometry/Point3.h>
#include <gtsam/navigation/GPSFactor.h>

#include <deque>
#include <mutex>
#include <optional>

namespace ov_gtsam_backend {

class GpsFactorProvider : public IFactorProvider {
public:

    explicit GpsFactorProvider(const BackendOptions& config);

    static gtsam::Symbol T(size_t i) { return gtsam::Symbol('t', i); }
    static gtsam::Symbol Y(size_t i) { return gtsam::Symbol('y', i); }

    std::string name() const override { return "GPS"; }

    void updateConfig(const BackendOptions& config);

    /// Thread-safe measurement ingestion (called from ROS GPS callback)
    bool pushMeasurement(double timestamp,
                         const Eigen::Vector3d& gps_position_enu,
                         const Eigen::Matrix3d& cov_enu,
                         const std::optional<gtsam::Point3>& body_P_antenna = std::nullopt);

    void reset() override;

    void produceFactors(const FactorContext& ctx,
                        gtsam::NonlinearFactorGraph& out_factors,
                        gtsam::Values& out_values,
                        gtsam::FixedLagSmoother::KeyTimestampMap& out_timestamps) override;

    /// Non-blocking alignment query for ROS2Visualizer & ENU state conversion
    bool getAlignmentResult(GpsEnuAligner::Result& out) const;
    bool getFirstAlignmentResult(GpsEnuAligner::Result& out) const;

private:
    struct PendingGps {
        double timestamp = 0.0;
        Eigen::Vector3d meas_ENU = Eigen::Vector3d::Zero();
        Eigen::Matrix3d cov_ENU = Eigen::Matrix3d::Identity();
        std::optional<gtsam::Point3> body_P_antenna;
    };

    mutable std::mutex cfg_mtx_;
    BackendOptions config_;

    mutable std::mutex queue_mtx_;
    std::deque<PendingGps> queue_;

    // Owned by worker thread during produceFactors(); reset() synchronizes via reset_requested_
    GpsEnuAligner aligner_;
    std::atomic<bool> reset_requested_{false};

    mutable std::mutex align_mtx_;
    GpsEnuAligner::Result cached_align_;
    GpsEnuAligner::Result first_cached_align_;

    // Member variable
    bool align_vars_inserted_{false};
};

} // namespace ov_gtsam_backend