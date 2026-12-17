#pragma once

#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

namespace ov_gtsam_backend {

class GpsEnuFactor : public gtsam::NoiseModelFactorN<gtsam::Pose3, double, gtsam::Point3> {
public:
    using Base = gtsam::NoiseModelFactorN<gtsam::Pose3, double, gtsam::Point3>;

    GpsEnuFactor(gtsam::Key pose_key,
                 gtsam::Key yaw_key,
                 gtsam::Key trans_key,
                 const gtsam::Point3& meas_enu,
                 const gtsam::Point3& p_ant_in_imu,
                 const gtsam::SharedNoiseModel& model)
        : Base(model, pose_key, yaw_key, trans_key),
          meas_enu_(meas_enu),
          p_ant_in_imu_(p_ant_in_imu) {}

    gtsam::Vector evaluateError(const gtsam::Pose3& T_ItoG,
                                const double& psi,
                                const gtsam::Point3& p_EinG,
                                gtsam::OptionalMatrixType H_pose = nullptr,
                                gtsam::OptionalMatrixType H_yaw = nullptr,
                                gtsam::OptionalMatrixType H_trans = nullptr) const override {
        const double c = std::cos(psi);
        const double s = std::sin(psi);

        // R_z(psi)^T rotates from G -> E
        Eigen::Matrix3d C;
        C <<  c,  s, 0.0,
             -s,  c, 0.0,
             0.0, 0.0, 1.0;

        const Eigen::Matrix3d R_ItoG = T_ItoG.rotation().matrix();
        const Eigen::Vector3d p_IinG = T_ItoG.translation();

        const Eigen::Vector3d u = p_IinG + R_ItoG * p_ant_in_imu_ - p_EinG;
        const Eigen::Vector3d h = C * u;

        if (H_pose) {
            gtsam::Matrix36 H;
            // d/d(delta_theta_I): right-perturbed R_ItoG * exp([dtheta]_x) * p_ant
            H.block<3, 3>(0, 0) = -C * R_ItoG * gtsam::skewSymmetric(p_ant_in_imu_);
            // d/d(delta_p_I): right-perturbed p_IinG + R_ItoG * dp
            H.block<3, 3>(0, 3) = C * R_ItoG;
            *H_pose = H;
        }
        if (H_yaw) {
            const Eigen::Vector3d e3(0.0, 0.0, 1.0);
            *H_yaw = -C * gtsam::skewSymmetric(e3) * u; // 3x1
        }
        if (H_trans) {
            *H_trans = -C; // 3x3
        }

        return h - meas_enu_;
    }

    const gtsam::Point3& measurementIn() const { return meas_enu_; }

private:
    gtsam::Point3 meas_enu_;
    gtsam::Point3 p_ant_in_imu_;
};

} // namespace ov_gtsam_backend