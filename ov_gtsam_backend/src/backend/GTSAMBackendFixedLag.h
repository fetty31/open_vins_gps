#ifndef OV_GTSAM_BACKEND_FIXED_LAG_H
#define OV_GTSAM_BACKEND_FIXED_LAG_H

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/SmartProjectionPoseFactor.h>
#include <gtsam/slam/ProjectionFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/Symbol.h>
#include <gtsam/nonlinear/IncrementalFixedLagSmoother.h>
#include <gtsam/navigation/GPSFactor.h> 

#include "utils/print.h"
#include "utils/colors.h"
#include "feat/FeatureDatabase.h"
#include "feat/Feature.h"

#include <deque>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <vector>
#include <unordered_set>
#include <algorithm>

using gtsam::symbol_shorthand::X; // Pose3 (x,y,z, r,p,y)
using gtsam::symbol_shorthand::V; // Velocity (vx,vy,vz)
using gtsam::symbol_shorthand::B; // ImuBias (ax,ay,az, gx,gy,gz)
using gtsam::symbol_shorthand::L; // Point3 SLAM Landmark (x,y,z)

namespace ov_gtsam_backend {

struct BackendState {
    double timestamp;

    gtsam::NavState navstate;
    gtsam::imuBias::ConstantBias bias;

    Eigen::MatrixXd covariance;

    size_t numStates;
};

class GTSAMBackendFixedLag {
public:
    using SmartFactor = gtsam::SmartProjectionPoseFactor<gtsam::Cal3_S2>;

    /**
     * @brief Construct a fixed-lag GTSAM smoothing backend.
     * @param lag_seconds Time span, in seconds, retained by the fixed-lag smoother.
     * @param K Shared pointer to the calibrated camera intrinsic model.
     * @param body_P_cam Transform from the camera frame to the body frame.
     */
    GTSAMBackendFixedLag(double lag_seconds, const gtsam::Cal3_S2::shared_ptr& K, const gtsam::Pose3& body_P_cam);

    /**
     * @brief Destroy the backend and release its GTSAM and preintegration resources.
     */
    virtual ~GTSAMBackendFixedLag() = default;

    /**
     * @brief Initialize the factor graph and initial navigation state.
     * @param timestamp Timestamp of the initial camera keyframe.
     * @param initial_pose Initial pose of the IMU/body in the global frame.
     * @param initial_vel Initial velocity in the global frame.
     * @param initial_bias Initial accelerometer and gyroscope bias.
     *
     * Adds pose, velocity, and bias priors and inserts the initial values into the smoother.
     */
    void initialize(double timestamp, const gtsam::Pose3& initial_pose, 
                    const gtsam::Vector3& initial_vel, const gtsam::imuBias::ConstantBias& initial_bias);

    /**
     * @brief Integrate an IMU measurement into the accumulated manifold preintegrator.
     * @param timestamp Measurement timestamp in seconds.
     * @param acc Acceleration measurement in the IMU frame.
     * @param gyro Angular-rate measurement in the IMU frame.
     *
     * Measurements are integrated between the previous and current keyframes.
     */
    void processImu(double timestamp, const gtsam::Vector3& acc, const gtsam::Vector3& gyro);

    /**
     * @brief Insert a visual keyframe and its feature measurements into the factor graph.
     * @param timestamp Keyframe timestamp in seconds.
     * @param features Visual feature measurements associated with this keyframe.
     *
     * This method adds the accumulated IMU factor, updates the predicted state and bias,
     * inserts smart projection factors, and performs an incremental smoother update.
     */
    void processImage(double timestamp, const std::shared_ptr<ov_core::FeatureDatabase>& feat_db, const std::vector<int>& active_sensor_ids);

    /**
     * @brief Retrieve the latest estimated navigation state.
     * @return Navigation state containing the latest pose and velocity.
     *
     * Returns an empty/default NavState if the backend has not been initialized.
     */
    gtsam::NavState getCurrentNavState() const;

    /**
     * @brief Retrieve the latest estimated IMU bias.
     * @return Constant accelerometer and gyroscope bias estimate.
     *
     * Returns a default bias if the backend has not been initialized.
     */
    gtsam::imuBias::ConstantBias getCurrentBias() const;

    /**
     * @brief Check whether the backend has completed initialization.
     * @return true if initialize() has succeeded; false otherwise.
     */
    bool isInitialized() const { return is_initialized_; }

    // Eigen::MatrixXd getCurrentCovariance() const;

    // std::optional<gtsam::NavState> getPropagatedState(double timestamp) const;

    size_t getNumStates() const;

    BackendState getBackendState() const;

    /**
     * @brief Process a GPS position measurement in ENU / Global coordinates.
     * @param timestamp Timestamp of the GPS packet.
     * @param gps_position 3D point in ENU (East, North, Up).
     * @param max_time_diff Maximum allowable temporal difference with the nearest keyframe (e.g., 0.05s).
     */
    bool processGps(double timestamp, const gtsam::Point3& gps_position, double max_time_diff = 0.05);

    /**
     * @brief Process a GPS position measurement in ENU / Global coordinates.
     * @param timestamp Timestamp of the GPS packet.
     * @param gps_position 3D point in ENU (East, North, Up).
     * @param body_P_antenna Position vector of the GPS relative to the robot's center of mass (Lever Arm).
     * @param max_time_diff Maximum allowable temporal difference with the nearest keyframe (e.g., 0.05s).
     */
    bool processGps(double timestamp, const gtsam::Point3& gps_position, const gtsam::Point3& body_P_antenna, double max_time_diff = 0.05); 

private:

    /**
     * @brief Factory for the IMU preintegrator and smoother's noise models
     *
     */
    void setupNoiseModels();

    void extractAndBuildSmartFactors(const std::shared_ptr<ov_core::FeatureDatabase>& feat_db, 
                                     double current_time, 
                                     const std::vector<int>& active_sensor_ids);
    
    double lag_;
    size_t keyframe_counter_{0};
    double current_timestamp_{0.0};

    mutable std::mutex mtx_; // Mutex for thread-safe access to the backend (
    // TODO: consider finer-grained locking for performance, e.g. imu, image, and GPS processing can be done in parallel with separate locks)

    // Camera calibration
    gtsam::Cal3_S2::shared_ptr K_;
    gtsam::Pose3 body_P_cam_;

    bool is_initialized_{false};
    double last_imu_timestamp_{-1.0};

    // Active keyframes retained within fixed-lag window: <kf_id, timestamp>
    std::deque<std::pair<size_t, double>> active_keyframe_timestamps_;
    // Fast reverse lookup: timestamp -> kf_id
    std::unordered_map<double, size_t> timestamp_to_kf_id_;

    // Position offset of the GPS antenna in the body frame (lever arm)
    gtsam::Point3 body_P_gps_{0.0, 0.0, 0.0};

    // iSAM2 Fixed Lag Smoother
    gtsam::IncrementalFixedLagSmoother smoother_;
    gtsam::FixedLagSmoother::KeyTimestampMap new_timestamps_;
    gtsam::NonlinearFactorGraph new_factors_;
    gtsam::Values new_values_;

    // Preintegrator on Manifold (Forster et al. - Maximum accuracy)
    std::shared_ptr<gtsam::PreintegratedCombinedMeasurements::Params> imu_params_;
    std::unique_ptr<gtsam::PreintegratedCombinedMeasurements> accumulated_imu_;

    // Smart Projection Factors
    //  Keeps observations without explicit 3D landmarks in state (similar approach to nullspace projection in MSCKF update)
    std::unordered_map<size_t, std::shared_ptr<SmartFactor>> smart_factors_;

    // Noises
    gtsam::noiseModel::Diagonal::shared_ptr pose_noise_;
    gtsam::noiseModel::Diagonal::shared_ptr vel_noise_;
    gtsam::noiseModel::Diagonal::shared_ptr bias_noise_;
    gtsam::noiseModel::Isotropic::shared_ptr pixel_noise_;
    gtsam::noiseModel::Diagonal::shared_ptr gps_noise_;

};

} // namespace ov_gtsam_backend

#endif // OV_GTSAM_BACKEND_FIXED_LAG_H
