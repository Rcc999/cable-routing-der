// Rest material curvature & plasticity validation checks:
//  1. a bent rod whose rest curvature equals its current material curvature has zero bend energy & gradient,
//  2. 3D rigid motion preserves total elastic energy when rest curvature is non-zero
//     (both moving frames with the rod and holding previous-step frames fixed),
//  3. central FD gradient & Hessian match RodEnergy with non-zero rest curvature (including theta coupling),
//  4. yield threshold: bends below yieldCurvature leave rest curvature unchanged; above yield, bend energy drops,
//  5. elastic vs semi-plastic vs plastic spring-back after bending and releasing a clamped cable.

#include "Check.h"
#include "core/Frames.h"
#include "core/Plasticity.h"
#include "core/RodEnergy.h"
#include "core/Simulator.h"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

namespace
{

// Bend a clamped horizontal cable into an arc via a temporary tip constraint, hold briefly,
// then release the tip and let it settle. Returns the residual tip y-deflection after release.
double bendAndReleaseTipY(PlasticityPreset preset, int& notConvergedOut)
{
    Material mat;
    const int numNodes = 25;
    const double L = 0.24;
    Rod rod = Rod::straight(Vec3(0, 0, 0), Vec3(L, 0, 0), numNodes, mat);

    BoundaryConditions bc(rod.numDofs());
    bc.fixNodePosition(0, rod.position(0));
    bc.fixNodePosition(1, rod.position(1));
    bc.fixEdgeTheta(0, 0.0);
    bc.fixUnusedLastTheta(numNodes);

    Simulator sim(rod, bc);
    sim.gravity = Vec3::Zero();
    sim.timeStep = 1.0 / 60.0;
    sim.plasticity = makePlasticityPreset(preset);

    const int tip = numNodes - 1;
    const Vec3 tipStart = rod.position(tip);
    // Move the tip into a tighter bend (peak curvature ~25-30 1/m near the base,
    // representative of wrapping around a harness peg).
    const Vec3 tipTarget(0.25 * L, 0.55 * L, 0.0);

    // Phase 1: bend over 1.0 s (60 steps)
    const int bendSteps = 60;
    for (int s = 1; s <= bendSteps; ++s)
    {
        const double u = static_cast<double>(s) / bendSteps;
        const double eased = u * u * (3.0 - 2.0 * u);
        sim.boundaryConditions().fixNodePosition(tip, (1.0 - eased) * tipStart + eased * tipTarget);
        sim.step();
        notConvergedOut += !sim.lastReport().converged;
    }

    // Phase 2: hold bent for 0.6 s (36 steps) so viscoplastic relaxation develops
    for (int s = 0; s < 36; ++s)
    {
        sim.step();
        notConvergedOut += !sim.lastReport().converged;
    }

    // Phase 3: release the tip and let the cable spring back and settle (large steps for fast damping)
    for (int c = 0; c < 3; ++c)
        sim.boundaryConditions().unfixDof(Rod::dofX(tip) + c);

    // Take a few normal steps first, then damped settling steps.
    for (int s = 0; s < 30; ++s)
    {
        sim.step();
        notConvergedOut += !sim.lastReport().converged;
    }
    sim.timeStep = 0.2;
    for (int s = 0; s < 40; ++s)
    {
        sim.step();
        notConvergedOut += !sim.lastReport().converged;
    }

    return sim.rod().position(tip).y();
}

}  // namespace

int main()
{
    const Material material;
    const int numNodes = 8;
    const double length = 0.07;

    // 1. Curved rod matching its rest curvature has zero bending energy & zero gradient
    {
        // Build a circular arc in the xy plane with constant edge lengths
        const double radius = 0.04;
        const double ds = length / (numNodes - 1);
        const double dPhi = ds / radius;
        MatX3 pos(numNodes, 3);
        for (int i = 0; i < numNodes; ++i)
        {
            const double ang = i * dPhi;
            pos.row(i) = Vec3(radius * std::sin(ang), radius * (1.0 - std::cos(ang)), 0.0).transpose();
        }

        Rod arc(pos, material);
        for (int i = 1; i < numNodes - 1; ++i)
            arc.setRestCurvature(i, arc.materialCurvature(i));

        const RodEnergy energy(arc);
        double E = 0.0;
        VecX g;
        energy.evalWithGradient(arc.q, E, g);

        check(std::abs(E) < 1e-15, "curved rest shape: E = 0", E);
        check(g.cwiseAbs().maxCoeff() < 1e-12, "curved rest shape: |g| = 0", g.cwiseAbs().maxCoeff());
    }

    // 2. 3D rigid motion invariance with non-zero rest curvature
    {
        MatX3 pos(numNodes, 3);
        for (int i = 0; i < numNodes; ++i)
        {
            const double s = 0.35 * i;
            pos.row(i) = Vec3(0.025 * std::cos(s), 0.025 * std::sin(s), 0.008 * i).transpose();
        }
        Rod bent(pos, material);
        for (int e = 0; e < bent.numEdges(); ++e)
            bent.q[Rod::dofTheta(e)] = 0.21 * e;
        bent.updateFrames();
        for (int i = 1; i < numNodes - 1; ++i)
            bent.setRestCurvature(i, Vec2(0.15, -0.09));

        const RodEnergy bentEnergy(bent);
        const double eBefore = bentEnergy.value(bent.q);
        const MatX3 m1Before = bent.materialDirectors();

        const Mat3 R = Eigen::AngleAxisd(1.15, Vec3(-2, 1, 3).normalized()).toRotationMatrix();
        const Vec3 shift(0.3, -0.5, 0.7);

        // 2a. Transform positions and reference frames together
        Rod movedFrames = bent;
        movedFrames.applyRigidMotion(R, shift);
        const RodEnergy movedFramesEnergy(movedFrames);
        const double eAfterA = movedFramesEnergy.value(movedFrames.q);
        check(std::abs(eAfterA - eBefore) < 1e-12 * eBefore,
              "rigid motion with rest curvature (with frames): rel err", std::abs(eAfterA - eBefore) / eBefore);

        // 2b. Hold previous-step frames fixed and update theta to match R * m1
        VecX qRot = bent.q;
        for (int i = 0; i < numNodes; ++i)
            qRot.segment<3>(Rod::dofX(i)) = R * bent.position(i) + shift;
        for (int e = 0; e < bent.numEdges(); ++e)
        {
            const Vec3 tNew = (qRot.segment<3>(Rod::dofX(e + 1)) - qRot.segment<3>(Rod::dofX(e))).normalized();
            const Vec3 uNew = frames::parallelTransport<double>(bent.refDirector(e), bent.refTangent(e), tNew);
            const Vec3 m1Target = (R * m1Before.row(e).transpose()).normalized();
            qRot[Rod::dofTheta(e)] = frames::signedAngle<double>(uNew, m1Target, tNew);
        }
        const double eAfterB = bentEnergy.value(qRot);
        check(std::abs(eAfterB - eBefore) < 1e-11 * eBefore,
              "rigid motion with rest curvature (fixed frames): rel err", std::abs(eAfterB - eBefore) / eBefore);
    }

    // 3. Central FD gradient & Hessian with non-zero rest curvature (including theta coupling)
    {
        Rod rod = Rod::straight(Vec3(0, 0, 0), Vec3(length, 0, 0), numNodes, material);
        const double l = rod.restEdgeLength(0);
        std::mt19937 rng(314);
        std::uniform_real_distribution<double> posNoise(-0.16 * l, 0.16 * l);
        std::uniform_real_distribution<double> angNoise(-0.4, 0.4);
        std::uniform_real_distribution<double> curvNoise(-0.25, 0.25);

        for (int i = 0; i < numNodes; ++i)
        {
            for (int c = 0; c < 3; ++c)
                rod.q[Rod::dofX(i) + c] += posNoise(rng);
            rod.q[Rod::dofTheta(i)] += angNoise(rng);
        }
        rod.updateFrames();

        for (int i = 1; i < numNodes - 1; ++i)
            rod.setRestCurvature(i, Vec2(curvNoise(rng), curvNoise(rng)));

        VecX q = rod.q;
        for (int i = 0; i < numNodes; ++i)
        {
            for (int c = 0; c < 3; ++c)
                q[Rod::dofX(i) + c] += 0.5 * posNoise(rng);
            q[Rod::dofTheta(i)] += angNoise(rng);
        }

        const RodEnergy energy(rod);
        double E = 0.0;
        VecX g;
        SparseMat H;
        energy.evalWithHessian(q, E, g, H, /*projectHessian=*/false);

        const double h = 1e-7;
        double gradErr = 0.0, hessErr = 0.0;
        double thetaGradErr = 0.0, thetaHessErr = 0.0;
        for (int k = 0; k < q.size(); ++k)
        {
            VecX qp = q, qm = q;
            qp[k] += h;
            qm[k] -= h;

            const double fdGrad = (energy.value(qp) - energy.value(qm)) / (2.0 * h);
            const double ge = std::abs(fdGrad - g[k]);
            gradErr = std::max(gradErr, ge);

            double Ep, Em;
            VecX gp, gm;
            energy.evalWithGradient(qp, Ep, gp);
            energy.evalWithGradient(qm, Em, gm);
            const VecX fdCol = (gp - gm) / (2.0 * h);
            const double he = (fdCol - VecX(H.col(k))).cwiseAbs().maxCoeff();
            hessErr = std::max(hessErr, he);

            if (k % kDofsPerNode == 3)
            {
                thetaGradErr = std::max(thetaGradErr, ge);
                thetaHessErr = std::max(thetaHessErr, he);
            }
        }

        const double gScale = g.cwiseAbs().maxCoeff();
        const double hScale = VecX(H.coeffs()).cwiseAbs().maxCoeff();
        check(gradErr < 1e-6 * gScale, "non-zero kappa_bar FD gradient (rel)", gradErr / gScale);
        check(hessErr < 1e-4 * hScale, "non-zero kappa_bar FD Hessian (rel)", hessErr / hScale);
        check(thetaGradErr < 1e-6 * gScale, "non-zero kappa_bar FD theta gradient (rel)", thetaGradErr / gScale);
        check(thetaHessErr < 1e-4 * hScale, "non-zero kappa_bar FD theta Hessian (rel)", thetaHessErr / hScale);
    }

    // 4. Yield threshold & energy monotonicity
    {
        // Circular arc of curvature 1 / R = 10 [1/m]
        const double R = 0.1;
        const double ds = 0.01;
        MatX3 pos(numNodes, 3);
        for (int i = 0; i < numNodes; ++i)
        {
            const double ang = i * ds / R;
            pos.row(i) = Vec3(R * std::sin(ang), R * (1.0 - std::cos(ang)), 0.0).transpose();
        }
        Rod arc(pos, material);
        const RodEnergy energy(arc);

        // Below yield (yield = 20 [1/m] > 10 [1/m])
        const PlasticityParams highYield{true, 20.0, 10.0};
        const double incBelow = plasticity::updateRestCurvature(arc, highYield, 0.1);
        check(incBelow == 0.0, "below yield: rest curvature unchanged", incBelow);
        check(arc.restCurvatureMagnitudes().maxCoeff() == 0.0, "below yield: |kappa_bar| stays 0",
              arc.restCurvatureMagnitudes().maxCoeff());

        // Above yield (yield = 4 [1/m] < 10 [1/m])
        const double bendBefore = energy.bendValue(arc.q);
        const PlasticityParams lowYield{true, 4.0, 5.0};
        const double incAbove = plasticity::updateRestCurvature(arc, lowYield, 0.2);
        const double bendAfter = energy.bendValue(arc.q);
        check(incAbove > 0.0, "above yield: rest curvature advances", incAbove);
        check(bendAfter < bendBefore, "above yield: bend energy decreases", bendAfter / bendBefore);
    }

    // 5. Elastic vs Semi-plastic vs Plastic spring-back after bend & release
    {
        int notConv = 0;
        const double yElastic = bendAndReleaseTipY(PlasticityPreset::Elastic, notConv);
        const double ySemi = bendAndReleaseTipY(PlasticityPreset::SemiPlastic, notConv);
        const double yPlastic = bendAndReleaseTipY(PlasticityPreset::Plastic, notConv);

        std::printf("       spring-back tip y: elastic = %.4f m, semi-plastic = %.4f m, plastic = %.4f m\n", yElastic,
                    ySemi, yPlastic);

        check(notConv == 0, "spring-back simulations converged", notConv);
        check(std::abs(yElastic) < 1e-3, "elastic cable springs back straight (|y| < 1 mm)", std::abs(yElastic));
        check(ySemi > 0.02 && ySemi < yPlastic - 0.015, "semi-plastic retains intermediate permanent bend", ySemi);
        check(yPlastic > 0.07, "plastic cable retains strong permanent bend", yPlastic);
    }

    return testResult();
}
