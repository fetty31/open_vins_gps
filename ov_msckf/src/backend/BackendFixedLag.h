#pragma once

#include "backend/factors/FactorProvider.h"
#include "backend/factors/GpsFactorProvider.h"

#include "backend/utils/GraphInspector.h"
#include "backend/utils/GTSAMUtils.h"

#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/nonlinear/IncrementalFixedLagSmoother.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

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

class BackendFixedLag {
public:
    explicit BackendFixedLag(const BackendOptions& config);
    ~BackendFixedLag();

    // Symbol helper aliases
    static gtsam::Symbol X(size_t i) { return gtsam::Symbol('x', i); }
    static gtsam::Symbol V(size_t i) { return gtsam::Symbol('v', i); }
    static gtsam::Symbol B(size_t i) { return gtsam::Symbol('b', i); }

    /// Register any custom factor provider (Velocity, Altimeter, ZUPT, etc.)
    void registerFactorProvider(std::shared_ptr<IFactorProvider> provider);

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

    bool isInitialized() const { return is_initialized_.load(std::memory_order_acquire); }

    void processImu(double timestamp, const gtsam::Vector3& acc, const gtsam::Vector3& gyro);

    void processKeyframe(double timestamp, const gtsam::Pose3& new_pose);
    void processKeyframe(double timestamp,
                         const gtsam::Pose3& new_pose,
                         const Eigen::Matrix<double, 6, 6>& rel_pose_cov);

    // Convenience wrappers forwarding to the built-in GpsFactorProvider
    bool processGps(double timestamp,
                    const gtsam::Point3& gps_position_enu,
                    const gtsam::Point3& body_P_antenna);
    bool processGps(double timestamp,
                    const gtsam::Point3& gps_position_enu);
    bool processGps(double timestamp,
                    const Eigen::Vector3d& gps_position_enu,
                    const Eigen::Matrix3d& cov_enu,
                    const std::optional<gtsam::Point3>& body_P_antenna = std::nullopt);

    // Non-blocking / O(1) Readers
    gtsam::NavState getCurrentNavState() const;
    gtsam::imuBias::ConstantBias getCurrentBias() const;
    size_t getNumStates() const;
    BackendState getBackendState() const;
    std::vector<TimedPose> getActiveTrajectory() const;
    EnuEstimate getLatestEnuEstimate(const Eigen::Vector3d& p_ANTinI = Eigen::Vector3d::Zero()) const;
    bool getGpsAlignmentResult(GpsEnuAligner::Result& out) const;
    bool getFirstGpsAlignmentResult(GpsEnuAligner::Result& out) const;

    GraphInspector& graphInspector() { return graph_inspector_; }
    const GraphInspector& graphInspector() const { return graph_inspector_; }

    void updateConfig(const BackendOptions& config);

private:
    struct PendingKeyframe {
        double timestamp = 0.0;
        gtsam::Pose3 pose;
        gtsam::noiseModel::Gaussian::shared_ptr noise;
        gtsam::PreintegratedCombinedMeasurements imu_meas;
    };

    void setupNoiseModels();

    void initializeWithNoise(double timestamp,
                             const gtsam::Pose3& initial_pose,
                             const gtsam::Vector3& initial_vel,
                             const gtsam::imuBias::ConstantBias& initial_bias,
                             const gtsam::noiseModel::Gaussian::shared_ptr& pose_noise,
                             const gtsam::noiseModel::Gaussian::shared_ptr& vel_noise,
                             const gtsam::noiseModel::Gaussian::shared_ptr& bias_noise);

    void workerLoop();
    void processKeyframeWorker(PendingKeyframe&& kf);
    void pruneMarginalizedKeyframes(const gtsam::Values& estimate);

    BackendOptions config_;
    double lag_;
    std::atomic<bool> is_initialized_;

    // GTSAM Smoother & staged graph state (protected by graph_mtx_)
    mutable std::mutex graph_mtx_;
    gtsam::IncrementalFixedLagSmoother smoother_;
    gtsam::NonlinearFactorGraph new_factors_;
    gtsam::Values new_values_;
    gtsam::FixedLagSmoother::KeyTimestampMap new_timestamps_;
    std::deque<std::pair<size_t, double>> active_keyframe_timestamps_;
    gtsam::Pose3 last_keyframe_pose_;
    gtsam::Values last_estimate_;
    double current_timestamp_ = -1.0;
    size_t keyframe_counter_ = 0;

    // Registered external factor providers (protected by providers_mtx_)
    mutable std::mutex providers_mtx_;
    std::vector<std::shared_ptr<IFactorProvider>> providers_;
    std::shared_ptr<GpsFactorProvider> gps_provider_;

    // IMU preintegration state (protected by imu_mtx_)
    mutable std::mutex imu_mtx_;
    std::shared_ptr<gtsam::PreintegratedCombinedMeasurements::Params> imu_params_;
    std::unique_ptr<gtsam::PreintegratedCombinedMeasurements> accumulated_imu_;
    gtsam::imuBias::ConstantBias latest_bias_;
    double last_imu_timestamp_ = -1.0;

    // Noise models (immutable after construction)
    gtsam::noiseModel::Gaussian::shared_ptr pose_noise_;
    gtsam::noiseModel::Gaussian::shared_ptr vel_noise_;
    gtsam::noiseModel::Gaussian::shared_ptr bias_noise_;
    gtsam::noiseModel::Gaussian::shared_ptr rel_pose_noise_;
    gtsam::noiseModel::Gaussian::shared_ptr gps_noise_;

    // Async worker queue
    std::thread worker_thread_;
    std::mutex kf_queue_mtx_;
    std::condition_variable kf_queue_cv_;
    std::deque<PendingKeyframe> kf_queue_;
    std::atomic<bool> stop_worker_{false};

    // Read-only state cache for ROS publishers (protected by cache_mtx_)
    mutable std::mutex cache_mtx_;
    BackendState cached_state_;
    std::vector<TimedPose> cached_trajectory_;

    GraphInspector graph_inspector_;
};

} // namespace ov_gtsam_backend