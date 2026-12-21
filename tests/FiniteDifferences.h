#pragma once

#include "core/Types.h"

#include <algorithm>

struct DerivativeErrors
{
    double gradient = 0.0;  // largest error / largest gradient entry
    double hessian = 0.0;   // largest error / largest Hessian entry
};

// Compare a gradient and Hessian at q against central differences.
//   value(q) -> double,  gradient(q) -> VecX
template <typename Value, typename Gradient>
DerivativeErrors finiteDifferenceErrors(const VecX& q, const VecX& g, const SparseMat& H, const Value& value,
                                        const Gradient& gradient, double h = 1e-7)
{
    DerivativeErrors err;
    for (int k = 0; k < q.size(); ++k)
    {
        VecX qp = q, qm = q;
        qp[k] += h;
        qm[k] -= h;
        err.gradient = std::max(err.gradient, std::abs((value(qp) - value(qm)) / (2.0 * h) - g[k]));
        const VecX column = (gradient(qp) - gradient(qm)) / (2.0 * h);
        err.hessian = std::max(err.hessian, (column - VecX(H.col(k))).cwiseAbs().maxCoeff());
    }
    err.gradient /= g.cwiseAbs().maxCoeff();
    err.hessian /= H.coeffs().cwiseAbs().maxCoeff();
    return err;
}
