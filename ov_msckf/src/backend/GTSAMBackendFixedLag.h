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
#include <atomic>
#include <condition_variable>
#include <thread>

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
#include "backend/GTSAMBackendFixedLagOptions.h"
#include "backend/GPSENUAligner.h"
#include "backend/GTSAMGraphInspector.h"

namespace ov_gtsam_backend {

struct BackendState {
    double timestamp = -1.0;
    gtsam::NavState navstate;
    gtsam::imuBias::ConstantBias bias;
    Eigen::Matrix<double, 6, 6> pose_cov = Eigen::Matrix<double, 6, 6>::Zero(); // GTSAM order: [rot, trans]
    Eigen::Matrix3d vel_cov = Eigen::Matrix3d::Zero();                          // World-frame velocity cov
    size_t numStates = 0;
};

struct TimedPose {
    double timestamp;
    gtsam::Pose3 pose;
};

struct PendingGps {
    double timestamp = 0.0;
    Eigen::Vector3d meas_ENU = Eigen::Vector3d::Zero();
    Eigen::Matrix3d cov_ENU = Eigen::Matrix3d::Identity();
    std::optional<gtsam::Point3> body_P_antenna = std::nullopt;
};

struct EnuEstimate {
    bool valid = false;
    double timestamp = 0.0;
    Eigen::Vector3d pos_enu = Eigen::Vector3d::Zero();
    Eigen::Matrix3d cov_enu = Eigen::Matrix3d::Identity();
};

class GTSAMBackendFixedLag {
public:
    GTSAMBackendFixedLag(const BackendOptions& config);
    
    ~GTSAMBackendFixedLag(); // Join worker_thread_ cleanly

    // Symbol helper aliases
    static gtsam::Symbol X(size_t i) { return gtsam::Symbol('x', i); }
    static gtsam::Symbol V(size_t i) { return gtsam::Symbol('v', i); }
    static gtsam::Symbol B(size_t i) { return gtsam::Symbol('b', i); }

    void initialize(double timestamp, 
                    const gtsam::Pose3& initial_pose, 
                    const gtsam::Vector3& initial_vel, 
                    const gtsam::imuBias::ConstantBias& initial_bias);

    void initialize(double timestamp,
                    const gtsam::Pose3& initial_pose,
                    const gtsam::Vector3& initial_vel,
                    const gtsam::imuBias::ConstantBias& initial_bias,
                    const Eigen::Matrix<double, 6, 6>& initial_pose_cov,
                    const Eigen::Matrix3d& initial_vel_cov,
                    const Eigen::Matrix<double, 6, 6>& initial_bias_cov);

    void initializeWithNoise(double timestamp, 
                            const gtsam::Pose3& initial_pose, 
                            const gtsam::Vector3& initial_vel, 
                            const gtsam::imuBias::ConstantBias& initial_bias,
                            const gtsam::noiseModel::Gaussian::shared_ptr& init_pose_noise,
                            const gtsam::noiseModel::Gaussian::shared_ptr& init_vel_noise,
                            const gtsam::noiseModel::Gaussian::shared_ptr& init_bias_noise);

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
                    const gtsam::Point3& body_P_antenna);

    bool processGps(double timestamp, 
                    const gtsam::Point3& gps_position);

    // Overload accepting per-fix 3x3 ENU covariance (e.g. from NavSatFix::position_covariance)
    bool processGps(double timestamp,
                    const Eigen::Vector3d& gps_position_enu,
                    const Eigen::Matrix3d& cov_enu,
                    const std::optional<gtsam::Point3>& body_P_antenna = std::nullopt);

    gtsam::NavState getCurrentNavState() const;
    gtsam::imuBias::ConstantBias getCurrentBias() const;
    size_t getNumStates() const;
    BackendState getBackendState() const;
    GTSAMGraphInspector& graphInspector() { return graph_inspector_; }

    bool isInitialized() const { return is_initialized_.load(std::memory_order_acquire); }

    void updateConfig(const BackendOptions& config);

    bool isGpsAligned() const;
    GpsEnuAligner::Result getGpsAlignment() const;

    std::vector<TimedPose> getActiveTrajectory() const;

    EnuEstimate getLatestEnuEstimate(const Eigen::Vector3d& p_ANTinI = Eigen::Vector3d::Zero()) const;

    bool getGpsAlignmentResult(GpsEnuAligner::Result& out) const;

private:
    struct PendingKeyframe {
        double timestamp = 0.0;
        gtsam::Pose3 pose;
        gtsam::noiseModel::Gaussian::shared_ptr noise;
        gtsam::PreintegratedCombinedMeasurements imu_meas;
    };

    void workerLoop();

    void processKeyframeWorker(PendingKeyframe&& kf);

    void setupNoiseModels();

    void pruneMarginalizedKeyframes(const gtsam::Values& estimate);

    bool syncWithKeyframe(double timestamp, double max_time_diff, gtsam::Key& target_key);

    void drainGpsQueueLocked(double current_kf_timestamp,
                           const gtsam::Values& estimate);

    bool interpolatePoseInWindow(double timestamp,
                               const gtsam::Values& estimate,
                               gtsam::Pose3& T_out) const;

    BackendOptions config_;
    double lag_;

    std::atomic<bool> is_initialized_{false};

    // Worker
    std::thread worker_thread_;
    std::mutex kf_queue_mtx_;
    std::condition_variable kf_queue_cv_;
    std::deque<PendingKeyframe> kf_queue_;
    std::atomic<bool> stop_worker_{false};

    // Fine-grained mutexes:
    // Lock order (when both are needed): graph_mtx_ FIRST, then imu_mtx_
    mutable std::mutex graph_mtx_;
    mutable std::mutex imu_mtx_;
    mutable std::mutex gps_mtx_;

    // Cached outputs 
    mutable std::mutex cache_mtx_;

    BackendState cached_state_;
    std::vector<TimedPose> cached_trajectory_;
    GpsEnuAligner::Result cached_align_result_; 

    double current_timestamp_;
    double last_imu_timestamp_;
    size_t keyframe_counter_;

    // Last keyframe pose
    gtsam::Pose3 last_keyframe_pose_;
    gtsam::imuBias::ConstantBias latest_bias_; // Protected by imu_mtx_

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

    // GPS handling
    GpsEnuAligner gps_aligner_;
    std::deque<PendingGps> gps_queue_;

    // Visualization
    //   (e.g., capture every 5 keyframes, disabled until RViz subscribes):
    GTSAMGraphInspector graph_inspector_{5, false};
};

} // namespace ov_gtsam_backend

#endif // OV_MSCKF_GTSAM_BACKEND_FIXEDLAG_H