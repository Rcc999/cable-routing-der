// Toolchain check: TinyAD gradient and Hessian of a stretch energy against
// central finite differences. This is also the template for the FD checks we
// will write for every rod energy.

#include "Types.h"

#include <TinyAD/ScalarFunction.hh>

#include <cmath>
#include <cstdio>
#include <random>

int main()
{
    const int numNodes = 5;
    const double ks = 100.0;
    const double restLength = 0.01;

    // Stretch energy: one element per edge, touching nodes i and i+1.
    // 4 variables per node (x, theta); theta is ignored by stretch.
    auto func = TinyAD::scalar_function<kDofsPerNode>(TinyAD::range(numNodes));
    func.add_elements<2>(TinyAD::range(numNodes - 1), [&](auto& element) -> TINYAD_SCALAR_TYPE(element)
    {
        using T = TINYAD_SCALAR_TYPE(element);
        const int i = element.handle;
        Eigen::Vector3<T> a = element.variables(i).template head<3>();
        Eigen::Vector3<T> b = element.variables(i + 1).template head<3>();
        T strain = (b - a).norm() / restLength - 1.0;
        return 0.5 * ks * strain * strain * restLength;
    });

    // A randomly perturbed straight chain, so every edge is stretched or compressed.
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> noise(-0.2 * restLength, 0.2 * restLength);
    VecX q = VecX::Zero(kDofsPerNode * numNodes);
    for (int i = 0; i < numNodes; ++i)
    {
        q.segment<3>(kDofsPerNode * i) = Vec3(i * restLength + noise(rng), noise(rng), noise(rng));
        q[kDofsPerNode * i + 3] = noise(rng);
    }

    auto [energy, gradient, hessian] = func.eval_with_derivatives(q);

    const double h = 1e-7;
    double maxGradError = 0.0;
    double maxHessError = 0.0;
    for (int k = 0; k < q.size(); ++k)
    {
        VecX qp = q, qm = q;
        qp[k] += h;
        qm[k] -= h;
        const double fdGrad = (func.eval(qp) - func.eval(qm)) / (2.0 * h);
        maxGradError = std::max(maxGradError, std::abs(fdGrad - gradient[k]));

        const VecX gradPlus = std::get<1>(func.eval_with_gradient(qp));
        const VecX gradMinus = std::get<1>(func.eval_with_gradient(qm));
        const VecX fdHessCol = (gradPlus - gradMinus) / (2.0 * h);
        maxHessError = std::max(maxHessError, (fdHessCol - VecX(hessian.col(k))).cwiseAbs().maxCoeff());
    }

    const double scale = std::max(1.0, gradient.cwiseAbs().maxCoeff());
    const bool ok = maxGradError < 1e-5 * scale && maxHessError < 1e-3 * std::max(1.0, VecX(hessian.coeffs()).cwiseAbs().maxCoeff());

    std::printf("E = %.6e, max |grad - fd| = %.3e, max |hess - fd| = %.3e -> %s\n",
                energy, maxGradError, maxHessError, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
