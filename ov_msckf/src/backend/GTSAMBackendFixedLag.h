#ifndef OV_MSCKF_GTSAM_BACKEND_FIXEDLAG_H
#define OV_MSCKF_GTSAM_BACKEND_FIXEDLAG_H

#include <mutex>
#include <vector>
#include <deque>
#include <unordered_map>
#include <memory>
#include <limits>
#include <iostream>
#include <filesystem>
#include <fstream>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/Symbol.h>
#include <gtsam/nonlinear/IncrementalFixedLagSmoother.h>
#include <gtsam/navigation/GPSFactor.h>

#include "utils/print.h"
#include "utils/colors.h"

#include "backend/GTSAMUtils.h"

namespace ov_gtsam_backend {

struct BackendState {
    double timestamp;
    gtsam::NavState navstate;
    gtsam::imuBias::ConstantBias bias;
    size_t numStates;
};

class GTSAMBackendFixedLag {
public:
    GTSAMBackendFixedLag(double lag_seconds);
    
    ~GTSAMBackendFixedLag() = default;

    // Symbol helper aliases
    static gtsam::Symbol X(size_t i) { return gtsam::Symbol('x', i); }
    static gtsam::Symbol V(size_t i) { return gtsam::Symbol('v', i); }
    static gtsam::Symbol B(size_t i) { return gtsam::Symbol('b', i); }

    void initialize(double timestamp, 
                    const gtsam::Pose3& initial_pose, 
                    const gtsam::Vector3& initial_vel, 
                    const gtsam::imuBias::ConstantBias& initial_bias);

    void processImu(double timestamp, 
                    const gtsam::Vector3& acc, 
                    const gtsam::Vector3& gyro);

    // Keyframe update: Accepts relative pose delta T_{k-1, k} estimated by OpenVINS
    void processKeyframe(double timestamp, 
                         const gtsam::Pose3& rel_pose_meas);

    // Overload for relative pose with covariance
    void processKeyframe(double timestamp, 
                        const gtsam::Pose3& rel_pose_meas, 
                        const Eigen::Matrix<double, 6, 6>& rel_pose_cov);

    bool processGps(double timestamp, 
                    const gtsam::Point3& gps_position, 
                    const gtsam::Point3& body_P_antenna, 
                    double max_time_diff = 0.1);

    bool processGps(double timestamp, 
                    const gtsam::Point3& gps_position, 
                    double max_time_diff = 0.1);

    gtsam::NavState getCurrentNavState() const;
    gtsam::imuBias::ConstantBias getCurrentBias() const;
    size_t getNumStates() const;
    BackendState getBackendState() const;

private:
    void setupNoiseModels();
    void pruneExpiredKeyframeLookups();
    bool syncWithKeyframe(double timestamp, double max_time_diff, gtsam::Key& target_key);

    mutable std::mutex mtx_;

    double lag_;
    bool is_initialized_;

    double current_timestamp_;
    double last_imu_timestamp_;
    size_t keyframe_counter_;

    // Last keyframe pose
    std::optional<gtsam::Pose3> last_keyframe_pose_;

    // GTSAM Graph Objects
    gtsam::IncrementalFixedLagSmoother smoother_;
    gtsam::NonlinearFactorGraph new_factors_;
    gtsam::Values new_values_;
    gtsam::FixedLagSmoother::KeyTimestampMap new_timestamps_;

    // Preintegration
    std::shared_ptr<gtsam::PreintegratedCombinedMeasurements::Params> imu_params_;
    std::unique_ptr<gtsam::PreintegratedCombinedMeasurements> accumulated_imu_;

    // Noise Models
    gtsam::noiseModel::Diagonal::shared_ptr pose_noise_;
    gtsam::noiseModel::Diagonal::shared_ptr vel_noise_;
    gtsam::noiseModel::Diagonal::shared_ptr bias_noise_;
    gtsam::noiseModel::Diagonal::shared_ptr rel_pose_noise_;
    gtsam::noiseModel::Diagonal::shared_ptr gps_noise_;

    // Sliding Window Tracking
    std::deque<std::pair<size_t, double>> active_keyframe_timestamps_;
    std::unordered_map<double, size_t> timestamp_to_kf_id_;
};

} // namespace ov_gtsam_backend

#endif // OV_MSCKF_GTSAM_BACKEND_FIXEDLAG_H