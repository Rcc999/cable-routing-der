#pragma once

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

// Bending at node b, between edges a->b and b->c:
// Assumes a round cable that is straight at rest (no frames needed for now).
template <typename T>
T bend(const Eigen::Vector3<T>& a, const Eigen::Vector3<T>& b, const Eigen::Vector3<T>& c, double nodeLength,
       double bendStiffness)
{
    const Eigen::Vector3<T> t0 = (b - a).normalized();
    const Eigen::Vector3<T> t1 = (c - b).normalized();
    const Eigen::Vector3<T> kb = 2.0 * t0.cross(t1) / (1.0 + t0.dot(t1));
    return bendStiffness / (2.0 * nodeLength) * kb.squaredNorm();
}

}

// Total elastic energy E(q) of the rod so sum of all element energies.
// TinyAD differentiates it and assembles the global gradient and sparse Hessian.
class RodEnergy
{
public:
    explicit RodEnergy(const Rod& rod);

    double value(const VecX& q) const;

    void evalWithGradient(const VecX& q, double& energy, VecX& gradient) const;

    void evalWithHessian(const VecX& q, double& energy, VecX& gradient, SparseMat& hessian,
                         bool projectHessian = true) const;

private:
    const Rod& rod_;
    TinyAD::ScalarFunction<kDofsPerNode, double, Eigen::Index> function_;
};
