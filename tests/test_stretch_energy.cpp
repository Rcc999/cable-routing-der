// Stretch energy checks:
//  1. a rod at rest has zero energy and zero force,
//  2. stretching one edge by 1 % gives exactly 1/2 k_s (0.01)^2 l,
//  3. gradient and Hessian match central finite differences on a random shape.

#include "Check.h"
#include "core/RodEnergy.h"

#include <cmath>
#include <random>

int main()
{
    const Material material;  // defaults: r = 1 mm, E = 1e8 Pa
    const int numNodes = 6;
    const double length = 0.05;
    Rod rod = Rod::straight(Vec3(0, 0, 0), Vec3(length, 0, 0), numNodes, material);
    const RodEnergy energy(rod);
    const double ks = material.stretchStiffness();
    const double restLength = rod.restEdgeLength(0);

    // 1. At rest
    {
        double E;
        VecX g;
        energy.evalWithGradient(rod.q, E, g);
        check(std::abs(E) < 1e-15, "rest: energy is zero", E);
        check(g.cwiseAbs().maxCoeff() < 1e-12, "rest: gradient is zero", g.cwiseAbs().maxCoeff());
    }

    // 2. Stretch only the last edge by 1 % (move the last node along x)
    {
        VecX q = rod.q;
        q[Rod::dofX(numNodes - 1)] += 0.01 * restLength;
        const double expected = 0.5 * ks * 0.01 * 0.01 * restLength;
        const double E = energy.value(q);
        check(std::abs(E - expected) < 1e-9 * expected, "1 % stretch: E = 1/2 k_s eps^2 l (rel. error)",
              std::abs(E - expected) / expected);
    }

    // 3. Finite differences on a random shape (every edge stretched, compressed and bent)
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> noise(-0.2 * restLength, 0.2 * restLength);
        VecX q = rod.q;
        for (int i = 0; i < q.size(); ++i)
            q[i] += noise(rng);

        double E;
        VecX g;
        SparseMat H;
        energy.evalWithHessian(q, E, g, H, /*projectHessian=*/false);

        const double h = 1e-7;
        double gradError = 0.0, hessError = 0.0;
        for (int k = 0; k < q.size(); ++k)
        {
            VecX qp = q, qm = q;
            qp[k] += h;
            qm[k] -= h;

            // gradient entry k  ~  (E(q + h e_k) - E(q - h e_k)) / 2h
            const double fdGrad = (energy.value(qp) - energy.value(qm)) / (2.0 * h);
            gradError = std::max(gradError, std::abs(fdGrad - g[k]));

            // Hessian column k  ~  (g(q + h e_k) - g(q - h e_k)) / 2h
            double Ep, Em;
            VecX gp, gm;
            energy.evalWithGradient(qp, Ep, gp);
            energy.evalWithGradient(qm, Em, gm);
            const VecX fdCol = (gp - gm) / (2.0 * h);
            hessError = std::max(hessError, (fdCol - VecX(H.col(k))).cwiseAbs().maxCoeff());
        }

        const double gScale = g.cwiseAbs().maxCoeff();
        const double hScale = VecX(H.coeffs()).cwiseAbs().maxCoeff();
        check(gradError < 1e-6 * gScale, "FD gradient (error / max |g|)", gradError / gScale);
        check(hessError < 1e-4 * hScale, "FD Hessian (error / max |H|)", hessError / hScale);
    }

    return testResult();
}
