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
