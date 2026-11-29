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

// Bending at interior node b, between edges a->b and b->c:
// Exact for a circular cross-section that is straight at rest.
template <typename T>
T bend(const Eigen::Vector3<T>& a, const Eigen::Vector3<T>& b, const Eigen::Vector3<T>& c, double nodeLength,
       double bendStiffness)
{
    const Eigen::Vector3<T> t0 = (b - a).normalized();
    const Eigen::Vector3<T> t1 = (c - b).normalized();
    const Eigen::Vector3<T> kb = 2.0 * t0.cross(t1) / (1.0 + t0.dot(t1));
    return bendStiffness / (2.0 * nodeLength) * kb.squaredNorm();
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
