#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Point2.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam/navigation/ImuBias.h>

#include "types/IMU.h"
#include "types/PoseJPL.h"
#include "utils/quat_ops.h"

namespace ov_gtsam_backend {

class GTSAMUtils {
public:
    GTSAMUtils() = delete; // Utility class with static functions only

    // =========================================================================
    // ROTATION & ORIENTATION CONVERSIONS
    // =========================================================================

    /**
     * @brief Convert Hamilton 3x3 rotation matrix R_ItoG (body-to-world) to gtsam::Rot3
     */
    static inline gtsam::Rot3 toGtsamRot(const Eigen::Matrix3d& R_ItoG) {
        return gtsam::Rot3(R_ItoG);
    }

    /**
     * @brief Convert OpenVINS JPL 3x3 rotation matrix R_GtoI (world-to-body) to gtsam::Rot3
     */
    static inline gtsam::Rot3 jplMatToGtsamRot(const Eigen::Matrix3d& R_GtoI) {
        return gtsam::Rot3(R_GtoI.transpose());
    }

    /**
     * @brief Convert gtsam::Rot3 (R_ItoG) to Hamilton Eigen::Matrix3d
     */
    static inline Eigen::Matrix3d toEigenRot(const gtsam::Rot3& R_ItoG) {
        return R_ItoG.matrix();
    }

    /**
     * @brief Convert OpenVINS JPL quaternion [x, y, z, w]^T (q_GtoI) to gtsam::Rot3 (R_ItoG)
     */
    static inline gtsam::Rot3 jplQuatToGtsamRot(const Eigen::Vector4d& q_GtoI) {
        // ov_core::quat_2_Rot returns R_GtoI (World -> IMU); GTSAM Rot3 expects R_ItoG (IMU -> World).
        Eigen::Matrix3d R_GtoI = ov_core::quat_2_Rot(q_GtoI);
        return gtsam::Rot3(R_GtoI.transpose());
    }

    /**
     * @brief Convert Hamilton quaternion [w, x, y, z] (q_ItoG) to gtsam::Rot3
     */
    static inline gtsam::Rot3 hamiltonQuatToGtsamRot(const Eigen::Quaterniond& q_ItoG) {
        return gtsam::Rot3(q_ItoG);
    }

    /**
     * @brief Convert gtsam::Rot3 (R_ItoG) to OpenVINS JPL quaternion [x, y, z, w]^T (q_GtoI)
     */
    static inline Eigen::Vector4d toJplQuat(const gtsam::Rot3& R_ItoG) {
        // Transpose R_ItoG -> R_GtoI before calling OpenVINS rot_2_quat
        return ov_core::rot_2_quat(R_ItoG.matrix().transpose());
    }

    // =========================================================================
    // POINT & VECTOR CONVERSIONS
    // =========================================================================

    static inline gtsam::Point3 toGtsamPoint(const Eigen::Vector3d& p) {
        return gtsam::Point3(p);
    }

    static inline gtsam::Vector3 toGtsamVector(const Eigen::Vector3d& p) {
        return gtsam::Vector3(p);
    }

    static inline Eigen::Vector3d toEigenVector(const gtsam::Point3& p) {
        return p;
    }

    static inline gtsam::Point2 toGtsamPoint2(const Eigen::Vector2d& uv) {
        return gtsam::Point2(uv.x(), uv.y());
    }

    static inline Eigen::Vector2d toEigenVector2(const gtsam::Point2& uv) {
        return Eigen::Vector2d(uv.x(), uv.y());
    }

    // =========================================================================
    // POSE CONVERSIONS
    // =========================================================================

    /**
     * @brief Build gtsam::Pose3 from Hamilton rotation R_ItoG (body-to-world) and position p_IinG
     */
    static inline gtsam::Pose3 toGtsamPose(const Eigen::Matrix3d& R_ItoG, const Eigen::Vector3d& p_IinG) {
        return gtsam::Pose3(gtsam::Rot3(R_ItoG), gtsam::Point3(p_IinG));
    }

    /**
     * @brief Build gtsam::Pose3 from OpenVINS JPL rotation R_GtoI (world-to-body) and position p_IinG
     */
    static inline gtsam::Pose3 jplPoseToGtsamPose(const Eigen::Matrix3d& R_GtoI, const Eigen::Vector3d& p_IinG) {
        return gtsam::Pose3(gtsam::Rot3(R_GtoI.transpose()), gtsam::Point3(p_IinG));
    }

    /**
     * @brief Build gtsam::Pose3 from OpenVINS JPL quaternion q_GtoI and position p_IinG
     */
    static inline gtsam::Pose3 jplPoseToGtsamPose(const Eigen::Vector4d& q_GtoI, const Eigen::Vector3d& p_IinG) {
        return gtsam::Pose3(jplQuatToGtsamRot(q_GtoI), gtsam::Point3(p_IinG));
    }

    /**
     * @brief Convert 4x4 homogeneous transform matrix T_ItoG to gtsam::Pose3
     */
    static inline gtsam::Pose3 toGtsamPose(const Eigen::Matrix4d& T_ItoG) {
        return gtsam::Pose3(T_ItoG);
    }

    /**
     * @brief Convert OpenVINS ov_type::PoseJPL state type to gtsam::Pose3
     */
    static inline gtsam::Pose3 toGtsamPose(const ov_type::PoseJPL& pose_jpl) {
        // pose_jpl.Rot() returns R_GtoI (World -> Body)
        Eigen::Matrix3d R_ItoG = pose_jpl.Rot().transpose();
        Eigen::Vector3d p_IinG = pose_jpl.pos();
        return gtsam::Pose3(gtsam::Rot3(R_ItoG), gtsam::Point3(p_IinG));
    }

    /**
     * @brief Convert gtsam::Pose3 (T_ItoG) to 4x4 homogeneous transform matrix
     */
    static inline Eigen::Matrix4d toEigenMatrix4(const gtsam::Pose3& pose) {
        return pose.matrix();
    }

    /**
     * @brief Extract relative pose T_A_B (T_A^{-1} * T_B) between two GTSAM poses
     */
    static inline gtsam::Pose3 computeRelativePose(const gtsam::Pose3& pose_A, const gtsam::Pose3& pose_B) {
        return pose_A.between(pose_B);
    }

    /**
     * @brief Compute GTSAM relative pose given OpenVINS JPL transforms (R_GtoB1, p_B1inG) and (R_GtoB2, p_B2inG)
     */
    static inline gtsam::Pose3 jplToGtsamRelativePose(const Eigen::Matrix3d& R_GtoB1, const Eigen::Vector3d& p_B1inG,
                                                      const Eigen::Matrix3d& R_GtoB2, const Eigen::Vector3d& p_B2inG) {
        gtsam::Pose3 T_G_B1 = jplPoseToGtsamPose(R_GtoB1, p_B1inG);
        gtsam::Pose3 T_G_B2 = jplPoseToGtsamPose(R_GtoB2, p_B2inG);
        return T_G_B1.between(T_G_B2);
    }

    // =========================================================================
    // IMU BIAS & NAVSTATE CONVERSIONS
    // =========================================================================

    /**
     * @brief Convert OpenVINS gyro & accel bias vectors to gtsam::imuBias::ConstantBias
     */
    static inline gtsam::imuBias::ConstantBias toGtsamBias(const Eigen::Vector3d& bg, const Eigen::Vector3d& ba) {
        // GTSAM ConstantBias constructor order: (accel_bias, gyro_bias)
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
     * @brief Build gtsam::NavState from OpenVINS JPL rotation R_GtoI, world position p_IinG, and world velocity v_IinG
     */
    static inline gtsam::NavState jplToGtsamNavState(const Eigen::Matrix3d& R_GtoI,
                                                     const Eigen::Vector3d& p_IinG,
                                                     const Eigen::Vector3d& v_IinG) {
        gtsam::Pose3 pose = jplPoseToGtsamPose(R_GtoI, p_IinG);
        return gtsam::NavState(pose, v_IinG);
    }

    /**
     * @brief Convert OpenVINS ov_type::IMU state type to gtsam::NavState and ConstantBias
     */
    static inline void toGtsamState(const ov_type::IMU& imu_state,
                                    gtsam::NavState& nav_state,
                                    gtsam::imuBias::ConstantBias& bias) {
        // OpenVINS uses JPL convention: quat_2_Rot(q_GtoI) returns R_GtoI (World -> IMU).
        // GTSAM Pose3 expects Hamilton convention: R_ItoG (IMU -> World) = R_GtoI^T.
        Eigen::Matrix3d R_GtoI = ov_core::quat_2_Rot(imu_state.quat());
        Eigen::Matrix3d R_ItoG = R_GtoI.transpose();

        gtsam::Pose3 pose{gtsam::Rot3(R_ItoG), gtsam::Point3(imu_state.pos())};
        nav_state = gtsam::NavState(pose, GTSAMUtils::toGtsamVector(imu_state.vel()));
        bias = gtsam::imuBias::ConstantBias(imu_state.bias_a(), imu_state.bias_g());
    }

    // =========================================================================
    // COVARIANCE & NOISE MODEL CONVERSIONS
    // =========================================================================

    /**
     * @brief Convert OpenVINS 6x6 pose covariance [theta_local(3), p_global(3)]
     *        into GTSAM Pose3 tangent covariance [theta_local(3), p_local(3)].
     */
    static inline Eigen::Matrix<double, 6, 6> toGtsamPoseCovariance(
        const gtsam::Pose3& T_ItoG,
        const Eigen::Matrix<double, 6, 6>& P_ov) {
        // OpenVINS position error is in Global frame; GTSAM Pose3 tangent translation error is in Body frame.
        Eigen::Matrix<double, 6, 6> J = Eigen::Matrix<double, 6, 6>::Identity();
        J.block<3, 3>(3, 3) = T_ItoG.rotation().matrix().transpose(); // R_GtoI
        return J * P_ov * J.transpose();
    }

    /**
     * @brief Compute 6x6 relative pose covariance from OpenVINS joint 12x12 pose covariance.
     *
     * @param T1 Pose of frame 1 (gtsam::Pose3, T_I1toG)
     * @param T2 Pose of frame 2 (gtsam::Pose3, T_I2toG)
     * @param P11_ov 6x6 OpenVINS covariance of Pose 1 [theta_local, p_global]
     * @param P12_ov 6x6 OpenVINS cross-covariance between Pose 1 and Pose 2
     * @param P22_ov 6x6 OpenVINS covariance of Pose 2 [theta_local, p_global]
     * @return Eigen::Matrix<double, 6, 6> 6x6 GTSAM relative covariance matrix
     */
    static inline Eigen::Matrix<double, 6, 6> computeRelativeCovariance(
        const gtsam::Pose3& T1,
        const gtsam::Pose3& T2,
        const Eigen::Matrix<double, 6, 6>& P11_ov,
        const Eigen::Matrix<double, 6, 6>& P12_ov,
        const Eigen::Matrix<double, 6, 6>& P22_ov) {
        // Map OpenVINS [theta_local, p_global] covariances into GTSAM [theta_local, p_local]
        Eigen::Matrix<double, 6, 6> J1 = Eigen::Matrix<double, 6, 6>::Identity();
        J1.block<3, 3>(3, 3) = T1.rotation().matrix().transpose();

        Eigen::Matrix<double, 6, 6> J2 = Eigen::Matrix<double, 6, 6>::Identity();
        J2.block<3, 3>(3, 3) = T2.rotation().matrix().transpose();

        Eigen::Matrix<double, 6, 6> P11 = J1 * P11_ov * J1.transpose();
        Eigen::Matrix<double, 6, 6> P12 = J1 * P12_ov * J2.transpose();
        Eigen::Matrix<double, 6, 6> P22 = J2 * P22_ov * J2.transpose();

        gtsam::Matrix66 H1, H2;
        T1.between(T2, H1, H2);

        Eigen::Matrix<double, 6, 6> cov_rel = H1 * P11 * H1.transpose() +
                                              H1 * P12 * H2.transpose() +
                                              H2 * P12.transpose() * H1.transpose() +
                                              H2 * P22 * H2.transpose();

        // Symmetrize and enforce positive definiteness
        cov_rel = 0.5 * (cov_rel + cov_rel.transpose());
        cov_rel.diagonal() += Eigen::Vector<double, 6>::Constant(1e-9);

        return cov_rel;
    }

    /**
     * @brief Convert an Eigen 6x6 covariance matrix to a gtsam::noiseModel::Gaussian
     */
    static inline gtsam::noiseModel::Gaussian::shared_ptr toGtsamNoiseModel(const Eigen::Matrix<double, 6, 6>& cov_6x6) {
        Eigen::Matrix<double, 6, 6> cov_sym = 0.5 * (cov_6x6 + cov_6x6.transpose());
        cov_sym.diagonal() += Eigen::Vector<double, 6>::Constant(1e-9);

        return gtsam::noiseModel::Gaussian::Covariance(cov_sym);
    }

    /**
     * @brief Convert an Eigen 3x3 covariance matrix to a gtsam::noiseModel::Gaussian 
     *  with eigenvalue clamping
     */
    static inline gtsam::noiseModel::Gaussian::shared_ptr toGtsamNoiseModelEigClamp(const Eigen::Matrix3d& cov_3x3,
                                                                                    double min_var = 1e-6) {
        Eigen::Matrix3d cov_sym = 0.5 * (cov_3x3 + cov_3x3.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov_sym);
        Eigen::Vector3d evals = es.eigenvalues().cwiseMax(min_var);
        Eigen::Matrix3d cov_pd = es.eigenvectors() * evals.asDiagonal() * es.eigenvectors().transpose();
        cov_pd = 0.5 * (cov_pd + cov_pd.transpose());
        return gtsam::noiseModel::Gaussian::Covariance(cov_pd);
    }

    /**
     * @brief Convert an Eigen 6x6 covariance matrix to a gtsam::noiseModel::Gaussian 
     *  with eigenvalue clamping
     */
    static inline gtsam::noiseModel::Gaussian::shared_ptr toGtsamNoiseModelEigClamp(const Eigen::Matrix<double, 6, 6>& cov_6x6,
                                                                                    double min_rot_var = 1e-8,
                                                                                    double min_pos_var = 1e-6) {
        Eigen::Matrix<double, 6, 6> cov_sym = 0.5 * (cov_6x6 + cov_6x6.transpose());

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(cov_sym);
        Eigen::Matrix<double, 6, 1> evals = es.eigenvalues();
        for (int i = 0; i < 3; ++i) {
            evals(i) = std::max(evals(i), min_rot_var);
        }
        for (int i = 3; i < 6; ++i) {
            evals(i) = std::max(evals(i), min_pos_var);
        }

        Eigen::Matrix<double, 6, 6> cov_pd = es.eigenvectors() * evals.asDiagonal() * es.eigenvectors().transpose();
        cov_pd = 0.5 * (cov_pd + cov_pd.transpose());

        return gtsam::noiseModel::Gaussian::Covariance(cov_pd);
    }
};

} // namespace ov_gtsam_backend