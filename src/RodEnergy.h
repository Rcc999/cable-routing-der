#pragma once

#include "Frames.h"
#include "Rod.h"

#include <TinyAD/ScalarFunction.hh>

namespace energy
{

template <typename T>
T stretch(const Eigen::Vector3<T>& a, const Eigen::Vector3<T>& b, double restLength, double stretchStiffness)
{
    const T strain = (b - a).norm() / restLength - 1.0;
    return 0.5 * stretchStiffness * strain * strain * restLength;
}

// Bending at interior node b, between edges a->b (angle theta0) and b->c (angle theta1),
// comparing material curvature components against restCurvature in the material frames
// (Bergou et al. 2008 Eq. 11; Bergou et al. 2010 Eq. 5).
// Reduces identically to B / (2 l_i) * |kb|^2 when restCurvature == 0.
template <typename T>
T bend(const Eigen::Vector3<T>& a, const Eigen::Vector3<T>& b, const Eigen::Vector3<T>& c, const T& theta0,
       const T& theta1, const Vec3& t0Prev, const Vec3& t1Prev, const Vec3& u0Prev, const Vec3& u1Prev,
       const Vec2& restCurvature, double nodeLength, double bendStiffness)
{
    const Eigen::Vector3<T> t0 = (b - a).normalized();
    const Eigen::Vector3<T> t1 = (c - b).normalized();
    const Eigen::Vector3<T> kb = 2.0 * t0.cross(t1) / (1.0 + t0.dot(t1));

    if (restCurvature.squaredNorm() == 0.0)
        return bendStiffness / (2.0 * nodeLength) * kb.squaredNorm();

    const Eigen::Vector3<T> u0 =
        frames::parallelTransport<T>(frames::toVec3<T>(u0Prev), frames::toVec3<T>(t0Prev), t0);
    const Eigen::Vector3<T> u1 =
        frames::parallelTransport<T>(frames::toVec3<T>(u1Prev), frames::toVec3<T>(t1Prev), t1);

    const Eigen::Vector3<T> m1_0 = frames::materialDirector<T>(u0, t0, theta0);
    const Eigen::Vector3<T> m2_0 = t0.cross(m1_0);
    const Eigen::Vector3<T> m1_1 = frames::materialDirector<T>(u1, t1, theta1);
    const Eigen::Vector3<T> m2_1 = t1.cross(m1_1);

    const T d0_1 = kb.dot(m2_0) - T(restCurvature.x());
    const T d0_2 = -kb.dot(m1_0) - T(restCurvature.y());
    const T d1_1 = kb.dot(m2_1) - T(restCurvature.x());
    const T d1_2 = -kb.dot(m1_1) - T(restCurvature.y());

    return bendStiffness / (4.0 * nodeLength) * (d0_1 * d0_1 + d0_2 * d0_2 + d1_1 * d1_1 + d1_2 * d1_2);
}

// Twisting at interior node b, between edges a->b (angle theta0) and b->c (angle theta1),
// using time-parallel reference frames from the start of the step (Bergou et al. 2010).
template <typename T>
T twist(const Eigen::Vector3<T>& a, const Eigen::Vector3<T>& b, const Eigen::Vector3<T>& c, const T& theta0,
        const T& theta1, const Vec3& t0Prev, const Vec3& t1Prev, const Vec3& u0Prev, const Vec3& u1Prev,
        double mRefPrev, double nodeLength, double twistStiffness)
{
    const Eigen::Vector3<T> t0 = (b - a).normalized();
    const Eigen::Vector3<T> t1 = (c - b).normalized();
    const T mRef = frames::referenceTwist<T>(t0, t1, t0Prev, t1Prev, u0Prev, u1Prev, mRefPrev);
    const T tau = theta1 - theta0 + mRef;
    return twistStiffness / (2.0 * nodeLength) * tau * tau;
}

}  // namespace energy

// Total elastic energy E(q) of the rod (stretch + bend + twist).
// TinyAD differentiates it and assembles the global gradient and sparse Hessian.
class RodEnergy
{
public:
    explicit RodEnergy(const Rod& rod);

    double value(const VecX& q) const;

    // Individual energy components for diagnostics and validation tests.
    double stretchValue(const VecX& q) const;
    double bendValue(const VecX& q) const;
    double twistValue(const VecX& q) const;

    void evalWithGradient(const VecX& q, double& energy, VecX& gradient) const;

    void evalWithHessian(const VecX& q, double& energy, VecX& gradient, SparseMat& hessian,
                         bool projectHessian = true) const;

private:
    const Rod& rod_;
    TinyAD::ScalarFunction<kDofsPerNode, double, Eigen::Index> function_;
};
