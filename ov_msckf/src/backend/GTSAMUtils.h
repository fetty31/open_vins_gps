#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Point2.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam/navigation/ImuBias.h>

#include <ov_core/utils/quat_ops.h>
#include <ov_type/type_header.h>

namespace ov_gtsam_backend {

class GTSAMUtils {
public:
    GTSAMUtils() = delete; // Utility class with static functions only

    // =========================================================================
    // ROTATION & ORIENTATION CONVERSIONS
    // =========================================================================

    /**
     * @brief Convert 3x3 rotation matrix to gtsam::Rot3
     */
    static inline gtsam::Rot3 toGtsamRot(const Eigen::Matrix3d& R) {
        return gtsam::Rot3(R);
    }

    /**
     * @brief Convert gtsam::Rot3 to Eigen::Matrix3d
     */
    static inline Eigen::Matrix3d toEigenRot(const gtsam::Rot3& R) {
        return R.matrix();
    }

    /**
     * @brief Convert JPL quaternion vector [x, y, z, w]^T (OpenVINS convention) to gtsam::Rot3
     */
    static inline gtsam::Rot3 jplQuatToGtsamRot(const Eigen::Vector4d& q_jpl) {
        // OpenVINS stores quaternions as JPL [x, y, z, w].
        // Convert JPL to Rotation matrix using OpenVINS utility to avoid convention mismatch.
        Eigen::Matrix3d R = ov_core::quat_2_Rot(q_jpl);
        return gtsam::Rot3(R);
    }

    /**
     * @brief Convert Hamilton quaternion [w, x, y, z] to gtsam::Rot3
     */
    static inline gtsam::Rot3 hamiltonQuatToGtsamRot(const Eigen::Quaterniond& q) {
        return gtsam::Rot3(q);
    }

    /**
     * @brief Convert gtsam::Rot3 to OpenVINS JPL quaternion vector [x, y, z, w]^T
     */
    static inline Eigen::Vector4d toJplQuat(const gtsam::Rot3& R) {
        return ov_core::Rot2quat(R.matrix());
    }

    // =========================================================================
    // POINT & VECTOR CONVERSIONS
    // =========================================================================

    /**
     * @brief Convert Eigen::Vector3d to gtsam::Point3 / gtsam::Vector3
     */
    static inline gtsam::Point3 toGtsamPoint(const Eigen::Vector3d& p) {
        return gtsam::Point3(p);
    }

    /**
     * @brief Convert Eigen::Vector3d to gtsam::Vector3
     */
    static inline gtsam::Vector3 toGtsamVector(const Eigen::Vector3d& p) {
        return gtsam::Vector3(p);
    }

    /**
     * @brief Convert gtsam::Point3 to Eigen::Vector3d
     */
    static inline Eigen::Vector3d toEigenVector(const gtsam::Point3& p) {
        return p;
    }

    /**
     * @brief Convert Eigen::Vector2d to gtsam::Point2
     */
    static inline gtsam::Point2 toGtsamPoint2(const Eigen::Vector2d& uv) {
        return gtsam::Point2(uv.x(), uv.y());
    }

    /**
     * @brief Convert gtsam::Point2 to Eigen::Vector2d
     */
    static inline Eigen::Vector2d toEigenVector2(const gtsam::Point2& uv) {
        return Eigen::Vector2d(uv.x(), uv.y());
    }

    // =========================================================================
    // POSE CONVERSIONS
    // =========================================================================

    /**
     * @brief Build gtsam::Pose3 from rotation matrix R and position vector p
     */
    static inline gtsam::Pose3 toGtsamPose(const Eigen::Matrix3d& R, const Eigen::Vector3d& p) {
        return gtsam::Pose3(gtsam::Rot3(R), gtsam::Point3(p));
    }

    /**
     * @brief Convert 4x4 homogeneous transform matrix T to gtsam::Pose3
     */
    static inline gtsam::Pose3 toGtsamPose(const Eigen::Matrix4d& T) {
        return gtsam::Pose3(T);
    }

    /**
     * @brief Convert OpenVINS ov_type::PoseJPL state type to gtsam::Pose3
     */
    static inline gtsam::Pose3 toGtsamPose(const ov_type::PoseJPL& pose_jpl) {
        Eigen::Matrix3d R = ov_core::quat_2_Rot(pose_jpl.quat());
        Eigen::Vector3d p = pose_jpl.pos();
        return gtsam::Pose3(gtsam::Rot3(R), gtsam::Point3(p));
    }

    /**
     * @brief Convert gtsam::Pose3 to 4x4 homogeneous transform matrix T
     */
    static inline Eigen::Matrix4d toEigenMatrix4(const gtsam::Pose3& pose) {
        return pose.matrix();
    }

    /**
     * @brief Extract relative pose T_A_B (transform from frame B to frame A) between two GTSAM poses
     */
    static inline gtsam::Pose3 computeRelativePose(const gtsam::Pose3& pose_A, const gtsam::Pose3& pose_B) {
        return pose_A.between(pose_B);
    }

    /**
     * @brief Compute OpenVINS relative pose given absolute world-to-body transforms T_W_B1 and T_W_B2
     */
    static inline gtsam::Pose3 toGtsamRelativePose(const Eigen::Matrix3d& R_W_B1, const Eigen::Vector3d& p_W_B1,
                                                   const Eigen::Matrix3d& R_W_B2, const Eigen::Vector3d& p_W_B2) {
        gtsam::Pose3 T_W_B1(gtsam::Rot3(R_W_B1), gtsam::Point3(p_W_B1));
        gtsam::Pose3 T_W_B2(gtsam::Rot3(R_W_B2), gtsam::Point3(p_W_B2));
        return T_W_B1.between(T_W_B2);
    }

    // =========================================================================
    // IMU BIAS & NAVSTATE CONVERSIONS
    // =========================================================================

    /**
     * @brief Convert OpenVINS gyro & accel bias vectors to gtsam::imuBias::ConstantBias
     */
    static inline gtsam::imuBias::ConstantBias toGtsamBias(const Eigen::Vector3d& bg, const Eigen::Vector3d& ba) {
        // Note: GTSAM ConstantBias constructor takes (accel_bias, gyro_bias)
        return gtsam::imuBias::ConstantBias(ba, bg);
    }

    /**
     * @brief Extract gyro and accel bias from gtsam::imuBias::ConstantBias into Eigen vectors
     */
    static inline void toEigenBias(const gtsam::imuBias::ConstantBias& bias,
                                  Eigen::Vector3d& bg, Eigen::Vector3d& ba) {
        ba = bias.accelerometer();
        bg = bias.gyroscope();
    }

    /**
     * @brief Build gtsam::NavState from OpenVINS rotation, position, and velocity
     */
    static inline gtsam::NavState toGtsamNavState(const Eigen::Matrix3d& R_W_B,
                                                  const Eigen::Vector3d& p_W_B,
                                                  const Eigen::Vector3d& v_W_B) {
        gtsam::Pose3 pose(gtsam::Rot3(R_W_B), gtsam::Point3(p_W_B));
        return gtsam::NavState(pose, v_W_B);
    }

    /**
     * @brief Convert OpenVINS ov_type::IMU state type to gtsam::NavState and ConstantBias
     */
    static inline void toGtsamState(const ov_type::IMU& imu_state,
                                   gtsam::NavState& nav_state,
                                   gtsam::imuBias::ConstantBias& bias) {
        Eigen::Matrix3d R = ov_core::quat_2_Rot(imu_state.quat());
        gtsam::Pose3 pose(gtsam::Rot3(R), gtsam::Point3(imu_state.pos()));
        nav_state = gtsam::NavState(pose, imu_state.vel());
        bias = gtsam::imuBias::ConstantBias(imu_state.ba(), imu_state.bg());
    }

    /**
    * @brief Compute 6x6 relative pose covariance from OpenVINS joint 12x12 pose covariance.
    * 
    * @param T1 Pose of frame 1 (gtsam::Pose3)
    * @param T2 Pose of frame 2 (gtsam::Pose3)
    * @param P11 6x6 covariance of Pose 1
    * @param P12 6x6 cross-covariance between Pose 1 and Pose 2
    * @param P22 6x6 covariance of Pose 2
    * @return Eigen::Matrix6d 6x6 relative covariance matrix
    */
    static inline Eigen::Matrix6d computeRelativeCovariance(const gtsam::Pose3& T1,
                                                            const gtsam::Pose3& T2,
                                                            const Eigen::Matrix6d& P11,
                                                            const Eigen::Matrix6d& P12,
                                                            const Eigen::Matrix6d& P22) {
        gtsam::Matrix66 H1, H2;
        T1.between(T2, H1, H2);

        Eigen::Matrix6d cov_rel = H1 * P11 * H1.transpose() +
                                H1 * P12 * H2.transpose() +
                                H2 * P12.transpose() * H1.transpose() +
                                H2 * P22 * H2.transpose();

        // Symmetrize and enforce positive semi-definiteness
        cov_rel = 0.5 * (cov_rel + cov_rel.transpose());
        cov_rel.diagonal() += Eigen::Vector6d::Constant(1e-9);

        return cov_rel;
    }

    /**
    * @brief Convert an Eigen 6x6 covariance matrix to a gtsam::noiseModel::Gaussian
    */
    static inline gtsam::noiseModel::Gaussian::shared_ptr toGtsamNoiseModel(const Eigen::Matrix6d& cov_6x6) {
        // Symmetrize matrix before creating GTSAM noise model
        Eigen::Matrix6d cov_sym = 0.5 * (cov_6x6 + cov_6x6.transpose());
        cov_sym.diagonal() += Eigen::Vector6d::Constant(1e-9);
        
        return gtsam::noiseModel::Gaussian::Covariance(cov_sym);
    }
};

} // namespace ov_gtsam_backend



// // Example of how to compute relative pose covariance from OpenVINS state covariance and pass it to GTSAM backend

// // 1. Get state covariance matrix from OpenVINS
// const Eigen::MatrixXd& cov = state->_cov;

// // 2. Obtain covariance sub-matrix indices for keyframe 1 (prev) and keyframe 2 (curr)
// int id_1 = state_prev_kf->id(); // OpenVINS state ID
// int id_2 = state_curr_kf->id();

// int idx_1 = state->get_cov_location(id_1); // Starting index in state->_cov
// int idx_2 = state->get_cov_location(id_2);

// // 3. Extract 6x6 covariance blocks (Orientation: 0..2, Position: 3..5)
// Eigen::Matrix6d P11 = cov.block<6, 6>(idx_1, idx_1);
// Eigen::Matrix6d P12 = cov.block<6, 6>(idx_1, idx_2);
// Eigen::Matrix6d P22 = cov.block<6, 6>(idx_2, idx_2);

// // 4. Compute exact relative covariance via GTSAMUtils
// gtsam::Pose3 T1 = GTSAMUtils::toGtsamPose(state_prev_kf->quat_as_mat(), state_prev_kf->pos());
// gtsam::Pose3 T2 = GTSAMUtils::toGtsamPose(state_curr_kf->quat_as_mat(), state_curr_kf->pos());

// Eigen::Matrix6d rel_cov = GTSAMUtils::computeRelativeCovariance(T1, T2, P11, P12, P22);

// // 5. Compute relative pose measurement
// gtsam::Pose3 rel_pose = T1.between(T2);

// // 6. Pass to GTSAM backend
// backend_->processKeyframe(current_timestamp, rel_pose, rel_cov);