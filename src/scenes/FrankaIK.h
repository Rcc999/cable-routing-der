#pragma once

#include "core/Types.h"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

// 7-DOF Franka Emika Panda forward and inverse kinematics (modified DH convention).
//
// Official Panda kinematic parameters (Craig / Gaz et al. 2019):
//   Joint 1: a =  0.0000, d = 0.3330, alpha =  0
//   Joint 2: a =  0.0000, d = 0.0000, alpha = -pi/2
//   Joint 3: a =  0.0000, d = 0.3160, alpha = +pi/2
//   Joint 4: a =  0.0825, d = 0.0000, alpha = +pi/2
//   Joint 5: a = -0.0825, d = 0.3840, alpha = -pi/2
//   Joint 6: a =  0.0000, d = 0.0000, alpha = +pi/2
//   Joint 7: a =  0.0880, d = 0.0000, alpha = +pi/2
//   Flange : a =  0.0000, d = 0.1070, alpha =  0
//   TCP    : Panda Hand offset d_hand = 0.1034 along flange +Z (finger tips center)
namespace franka
{

using Vec7 = Eigen::Matrix<double, 7, 1>;
using Mat4 = Eigen::Matrix4d;

struct Pose
{
    Vec3 position = Vec3::Zero();
    Mat3 rotation = Mat3::Identity();  // columns are local (X, Y, Z) in world
};

inline constexpr std::array<double, 7> kQMin = {-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973};
inline constexpr std::array<double, 7> kQMax = {+2.8973, +1.7628, +2.8973, -0.0698, +2.8973, +3.7525, +2.8973};

inline constexpr double kD1 = 0.333;
inline constexpr double kD3 = 0.316;
inline constexpr double kA4 = 0.0825;
inline constexpr double kA5 = -0.0825;
inline constexpr double kD5 = 0.384;
inline constexpr double kA7 = 0.088;
inline constexpr double kDFlange = 0.107;
inline constexpr double kDHandTcp = 0.1034;  // flange to center between Panda fingertips

// Ergonomic Panda ready configuration (elbow bent up and back, wrist pointing down).
inline Vec7 homeJoints()
{
    Vec7 q;
    q << 0.0, -0.55, 0.0, -2.20, 0.0, 1.65, 0.785;
    return q;
}

inline Mat4 modifiedDH(double a, double d, double alpha, double theta)
{
    const double ct = std::cos(theta), st = std::sin(theta);
    const double ca = std::cos(alpha), sa = std::sin(alpha);
    Mat4 T = Mat4::Identity();
    T(0, 0) = ct;
    T(0, 1) = -st;
    T(0, 3) = a;
    T(1, 0) = st * ca;
    T(1, 1) = ct * ca;
    T(1, 2) = -sa;
    T(1, 3) = -sa * d;
    T(2, 0) = st * sa;
    T(2, 1) = ct * sa;
    T(2, 2) = ca;
    T(2, 3) = ca * d;
    return T;
}

// Returns world transforms for:
//   [0] base, [1..7] joints 1..7, [8] flange, [9] Panda Hand TCP (between fingertips).
inline std::array<Mat4, 10> forwardKinematics(const Vec7& q, const Pose& basePose = Pose{})
{
    constexpr double pi2 = 0.5 * std::numbers::pi;
    std::array<Mat4, 10> T;
    T[0] = Mat4::Identity();
    T[0].block<3, 3>(0, 0) = basePose.rotation;
    T[0].block<3, 1>(0, 3) = basePose.position;

    T[1] = T[0] * modifiedDH(0.0, kD1, 0.0, q[0]);
    T[2] = T[1] * modifiedDH(0.0, 0.0, -pi2, q[1]);
    T[3] = T[2] * modifiedDH(0.0, kD3, +pi2, q[2]);
    T[4] = T[3] * modifiedDH(kA4, 0.0, +pi2, q[3]);
    T[5] = T[4] * modifiedDH(kA5, kD5, -pi2, q[4]);
    T[6] = T[5] * modifiedDH(0.0, 0.0, +pi2, q[5]);
    T[7] = T[6] * modifiedDH(kA7, 0.0, +pi2, q[6]);
    T[8] = T[7] * modifiedDH(0.0, kDFlange, 0.0, 0.0);
    // Panda Hand is rotated -pi/4 around flange Z so fingers open along hand Y and cable runs along hand X.
    T[9] = T[8] * modifiedDH(0.0, kDHandTcp, 0.0, -0.25 * std::numbers::pi);
    return T;
}

inline Pose tcpPose(const Vec7& q, const Pose& basePose = Pose{})
{
    const Mat4 T = forwardKinematics(q, basePose)[9];
    return {T.block<3, 1>(0, 3), T.block<3, 3>(0, 0)};
}

// Compute the target TCP orientation for a top-down cable grasp:
//   local +Z points straight down (-world Z, approach axis of Panda Hand),
//   local +X aligns with the cable forward axis in XY (negating backward tip tangent so
//   Joint 7 stays centered well away from its +/-166 deg limits),
//   local +Y = Z x X is the finger opening direction (perpendicular to the cable).
inline Mat3 topDownGraspRotation(const Vec3& cableTangentXY)
{
    Vec3 x(-cableTangentXY.x(), -cableTangentXY.y(), 0.0);
    x = (x.squaredNorm() > 1e-12) ? x.normalized() : Vec3::UnitX();
    const Vec3 z(0.0, 0.0, -1.0);
    const Vec3 y = z.cross(x).normalized();
    Mat3 R;
    R.col(0) = x;
    R.col(1) = y;
    R.col(2) = z;
    return R;
}

// Damped least-squares 7-DOF IK with null-space posture regularization toward `qRest`.
// Warm-start with the previous frame's joint angles for smooth, continuous arm trajectories.
inline Vec7 solveIK(const Pose& target, const Vec7& qInit, const Pose& basePose = Pose{},
                    const Vec7& qRest = homeJoints(), int maxIters = 80)
{
    Vec7 q = qInit;
    const double lambda = 0.01;
    const double nullGain = 0.03;

    for (int iter = 0; iter < maxIters; ++iter)
    {
        const auto T = forwardKinematics(q, basePose);
        const Vec3 pCur = T[9].block<3, 1>(0, 3);
        const Mat3 RCur = T[9].block<3, 3>(0, 0);

        const Vec3 ePos = target.position - pCur;
        // Orientation error in world frame via axis-angle of R_target * R_cur^T.
        const Mat3 Rerr = target.rotation * RCur.transpose();
        const Eigen::AngleAxisd aa(Rerr);
        const Vec3 eRot = aa.angle() * aa.axis();

        if (ePos.norm() < 1e-6 && eRot.norm() < 1e-5)
            break;

        Eigen::Matrix<double, 6, 1> err;
        err.head<3>() = ePos;
        err.tail<3>() = eRot;

        // Geometric Jacobian (6 x 7) in world coordinates.
        Eigen::Matrix<double, 6, 7> J;
        for (int j = 0; j < 7; ++j)
        {
            const Vec3 pj = T[j + 1].block<3, 1>(0, 3);
            const Vec3 zj = T[j + 1].block<3, 1>(0, 2);
            J.block<3, 1>(0, j) = zj.cross(pCur - pj);
            J.block<3, 1>(3, j) = zj;
        }

        // Damped pseudoinverse J^+ = J^T (J J^T + lambda^2 I)^-1.
        const Eigen::Matrix<double, 6, 6> JJt =
            J * J.transpose() + (lambda * lambda) * Eigen::Matrix<double, 6, 6>::Identity();
        const Eigen::Matrix<double, 7, 6> Jpinv = J.transpose() * JJt.ldlt().solve(Eigen::Matrix<double, 6, 6>::Identity());

        const Eigen::Matrix<double, 7, 7> N = Eigen::Matrix<double, 7, 7>::Identity() - Jpinv * J;
        Vec7 dq = Jpinv * err + nullGain * N * (qRest - q);

        // Limit single-iteration step size for stability.
        const double maxStep = dq.cwiseAbs().maxCoeff();
        if (maxStep > 0.25)
            dq *= (0.25 / maxStep);

        q += dq;
        for (int j = 0; j < 7; ++j)
            q[j] = std::clamp(q[j], kQMin[j] + 0.02, kQMax[j] - 0.02);
    }

    return q;
}

// Default base placement of the Franka Panda behind the harness board, facing -Y across the pegs.
inline Pose defaultHarnessBasePose(const Vec3& boardOffset = Vec3::Zero())
{
    Pose base;
    base.position = boardOffset + Vec3(0.24, 0.44, -0.034);
    // Rotate -90 deg about Z so the arm's +X forward axis points along -Y (over the harness board).
    base.rotation = Eigen::AngleAxisd(-0.5 * std::numbers::pi, Vec3::UnitZ()).toRotationMatrix();
    return base;
}

}  // namespace franka
