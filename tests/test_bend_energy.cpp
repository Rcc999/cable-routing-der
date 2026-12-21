// Bending energy checks (stretch is kept at 0 by never changing edge lengths):
//  1. a straight rod has zero energy and zero force,
//  2. bending one node by phi = 30 deg gives exactly B / (2 l) * (2 tan(phi/2))^2,
//  3. rotating and moving the whole bent rod (with its frames) does not change its energy,
//  4. gradient and Hessian match central finite differences on a random shape.

#include "Check.h"
#include "core/RodEnergy.h"

#include <Eigen/Geometry>

#include <cmath>
#include <numbers>
#include <random>

int main()
{
    const Material material;  // defaults: r = 1 mm, E = 1e8 Pa
    const int numNodes = 6;
    const double length = 0.05;
    Rod rod = Rod::straight(Vec3(0, 0, 0), Vec3(length, 0, 0), numNodes, material);
    const RodEnergy energy(rod);
    const double B = material.bendStiffness();
    const double l = rod.restEdgeLength(0);

    // 1. Straight rod
    {
        double E;
        VecX g;
        energy.evalWithGradient(rod.q, E, g);
        check(std::abs(E) < 1e-15, "straight: energy is zero", E);
        check(g.cwiseAbs().maxCoeff() < 1e-12, "straight: gradient is zero", g.cwiseAbs().maxCoeff());
    }

    // 2. Bend at node 2 by 30 deg: rotate nodes 3, 4, 5 about the z axis through node 2.
    //    Edge lengths stay the same, and the bend is planar so twist stays 0.
    const double phi = 30.0 * std::numbers::pi / 180.0;
    VecX qBent = rod.q;
    {
        const Vec3 pivot = rod.position(2);
        const Mat3 R = Eigen::AngleAxisd(phi, Vec3::UnitZ()).toRotationMatrix();
        for (int i = 3; i < numNodes; ++i)
            qBent.segment<3>(Rod::dofX(i)) = pivot + R * (rod.position(i) - pivot);

        const double kb = 2.0 * std::tan(phi / 2.0);
        const double expected = B / (2.0 * rod.nodeLength(2)) * kb * kb;
        const double E = energy.value(qBent);
        check(std::abs(E - expected) < 1e-9 * expected, "30 deg bend: E = B/(2l) (2 tan(phi/2))^2 (rel. error)",
              std::abs(E - expected) / expected);
    }

    // 3. Rigid motion of the bent rod (positions + reference frames): rotate about an arbitrary axis, then translate.
    {
        const Mat3 R = Eigen::AngleAxisd(1.1, Vec3(1, 2, 3).normalized()).toRotationMatrix();
        const Vec3 shift(0.3, -0.7, 1.2);

        Rod rodMoved = rod;
        rodMoved.q = qBent;
        rodMoved.updateFrames();
        rodMoved.applyRigidMotion(R, shift);
        const RodEnergy movedEnergy(rodMoved);

        const double before = energy.value(qBent);
        const double after = movedEnergy.value(rodMoved.q);
        check(std::abs(after - before) < 1e-9 * before, "rigid motion: energy unchanged (rel. change)",
              std::abs(after - before) / before);
    }

    // 4. Finite differences on a random shape (every node bent, every edge stretched and twisted)
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> noise(-0.2 * l, 0.2 * l);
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

            const double fdGrad = (energy.value(qp) - energy.value(qm)) / (2.0 * h);
            gradError = std::max(gradError, std::abs(fdGrad - g[k]));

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
