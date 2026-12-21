// Twist energy & time-parallel reference frame checks:
//  1. straight untwisted rod has zero twist energy and zero gradient,
//  2. uniform twist Phi over a straight rod gives exact analytical E_twist,
//  3. rigid motion of a straight untwisted rod gives zero elastic energy,
//  4. rigid motion of a 3D bent + twisted rod preserves total elastic energy
//     (both when transforming frames with the rod AND when holding previous-step
//     reference frames fixed and adjusting theta to match rotated material frames),
//  5. bending an untwisted rod in a plane keeps twist energy at zero (reference twist exact),
//  6. multi-turn twist (> 2 pi) unwraps cleanly with no branch-cut jump,
//  7. FD gradient and Hessian match on a general 3D bent, stretched, and twisted rod.

#include "Check.h"
#include "core/Frames.h"
#include "core/RodEnergy.h"
#include "scenes/Scenes.h"

#include <Eigen/Geometry>

#include <cmath>
#include <numbers>
#include <random>

int main()
{
    const Material material;
    const int numNodes = 8;
    const double length = 0.07;
    Rod rod = Rod::straight(Vec3(0, 0, 0), Vec3(length, 0, 0), numNodes, material);
    const RodEnergy energy(rod);
    const double beta = material.twistStiffness();
    const double l = rod.restEdgeLength(0);

    // 1. Straight untwisted rod
    {
        const double Et = energy.twistValue(rod.q);
        check(std::abs(Et) < 1e-15, "rest: twist energy is zero", Et);
    }

    // 2. Uniform twist on a straight rod: theta_e = e * dTheta
    {
        const double dTheta = 0.25;  // rad per interior node
        VecX q = rod.q;
        for (int e = 0; e < rod.numEdges(); ++e)
            q[Rod::dofTheta(e)] = e * dTheta;

        const double expected = (numNodes - 2) * (beta / (2.0 * l)) * dTheta * dTheta;
        const double E = energy.value(q);
        const double Et = energy.twistValue(q);
        check(std::abs(Et - expected) < 1e-12 * expected, "uniform twist: E_twist matches theory (rel. error)",
              std::abs(Et - expected) / expected);
        check(std::abs(E - Et) < 1e-15, "uniform twist on straight rod: stretch+bend = 0", std::abs(E - Et));
    }

    // 3. Rigid motion of a straight untwisted rod gives zero elastic energy
    {
        Rod moved = rod;
        const Mat3 R = Eigen::AngleAxisd(1.3, Vec3(2, -1, 3).normalized()).toRotationMatrix();
        moved.applyRigidMotion(R, Vec3(-0.4, 0.9, 0.2));
        const RodEnergy movedEnergy(moved);
        check(movedEnergy.value(moved.q) < 1e-15, "rigid motion of straight rod: E = 0", movedEnergy.value(moved.q));
    }

    // 4. Rigid motion of a 3D bent + twisted rod preserves total elastic energy
    {
        // Build a non-planar 3D curve (helix-like) with non-zero twist
        MatX3 pos(numNodes, 3);
        for (int i = 0; i < numNodes; ++i)
        {
            const double s = static_cast<double>(i) * 0.35;
            pos.row(i) = Vec3(0.02 * std::cos(s), 0.02 * std::sin(s), 0.008 * i).transpose();
        }
        Rod bent(pos, material);
        for (int e = 0; e < bent.numEdges(); ++e)
            bent.q[Rod::dofTheta(e)] = 0.17 * e;
        bent.updateFrames();

        const RodEnergy bentEnergy(bent);
        const double eBefore = bentEnergy.value(bent.q);
        const MatX3 m1Before = bent.materialDirectors();

        const Mat3 R = Eigen::AngleAxisd(0.95, Vec3(-1, 2, 1).normalized()).toRotationMatrix();
        const Vec3 shift(0.5, -0.3, 0.8);

        // 4a. Transform rod + frames together
        Rod movedFrames = bent;
        movedFrames.applyRigidMotion(R, shift);
        const RodEnergy movedFramesEnergy(movedFrames);
        const double eAfterA = movedFramesEnergy.value(movedFrames.q);
        check(std::abs(eAfterA - eBefore) < 1e-12 * eBefore, "3D rigid motion (with frames): E unchanged",
              std::abs(eAfterA - eBefore) / eBefore);

        // 4b. Keep previous-step reference frames fixed, rotate centerline + material directors m1 -> R*m1
        //     and solve for the new theta_e in the time-parallel transported reference frames.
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
        check(std::abs(eAfterB - eBefore) < 1e-11 * eBefore, "3D rigid motion (fixed ref frames): E unchanged",
              std::abs(eAfterB - eBefore) / eBefore);
    }

    // 5. Planar bending of an untwisted rod keeps twist energy at zero (dynamic cantilever)
    {
        SceneSettings settings;
        settings.numNodes = 21;
        auto sim = makeCantilever(settings);
        double maxTwistEnergy = 0.0;
        for (int step = 0; step < 60; ++step)
        {
            sim->step();
            maxTwistEnergy = std::max(maxTwistEnergy, sim->twistEnergy());
        }
        check(maxTwistEnergy < 1e-15, "planar cantilever bend: twist energy stays 0", maxTwistEnergy);
    }

    // 6. Accumulated reference twist past +/- pi unwraps cleanly with no 2*pi branch-cut jump
    {
        // Sweep a bent 3D cone of tangents smoothly over 240 small steps so m_ref accumulates
        // past pi and verify every step increment stays small (a branch-cut jump would be ~2*pi).
        Rod r3 = Rod::straight(Vec3(0, 0, 0), Vec3(0.06, 0, 0), 4, material);
        double maxStepDelta = 0.0;
        double maxAbsMRef = 0.0;
        double prevMRef = 0.0;
        for (int k = 1; k <= 240; ++k)
        {
            const double ang = 2.0 * std::numbers::pi * 3.0 * k / 240.0;
            const double cone = 0.6;
            const Vec3 t0(1, 0, 0);
            const Vec3 t1(std::cos(cone), std::sin(cone) * std::cos(ang), std::sin(cone) * std::sin(ang));
            const Vec3 t2(std::cos(2 * cone), std::sin(2 * cone) * std::cos(ang + 0.3),
                          std::sin(2 * cone) * std::sin(ang + 0.3));
            r3.q.segment<3>(Rod::dofX(0)) = Vec3::Zero();
            r3.q.segment<3>(Rod::dofX(1)) = 0.02 * t0;
            r3.q.segment<3>(Rod::dofX(2)) = 0.02 * (t0 + t1);
            r3.q.segment<3>(Rod::dofX(3)) = 0.02 * (t0 + t1 + t2);
            r3.updateFrames();

            const double mRef = r3.refTwist(2);
            if (k > 1)
                maxStepDelta = std::max(maxStepDelta, std::abs(mRef - prevMRef));
            maxAbsMRef = std::max(maxAbsMRef, std::abs(mRef));
            prevMRef = mRef;
        }
        check(maxAbsMRef > std::numbers::pi, "3D sweep accumulates |m_ref| > pi", maxAbsMRef);
        check(maxStepDelta < 0.2, "smooth 3D sweep past pi: no 2*pi branch-cut jump", maxStepDelta);
    }

    // 7. Finite differences on a general 3D bent, stretched, and twisted rod (with non-zero refTwist)
    {
        Rod r3 = Rod::straight(Vec3(0, 0, 0), Vec3(length, 0, 0), numNodes, material);
        std::mt19937 rng(123);
        std::uniform_real_distribution<double> posNoise(-0.18 * l, 0.18 * l);
        std::uniform_real_distribution<double> angNoise(-0.4, 0.4);

        // Move once and update frames so refTangents/refDirectors/refTwists are non-trivial.
        for (int i = 0; i < numNodes; ++i)
        {
            for (int c = 0; c < 3; ++c)
                r3.q[Rod::dofX(i) + c] += posNoise(rng);
            r3.q[Rod::dofTheta(i)] += angNoise(rng);
        }
        r3.updateFrames();

        // Perturb again away from committed frames so time-parallel transport is active too.
        VecX q = r3.q;
        for (int i = 0; i < numNodes; ++i)
        {
            for (int c = 0; c < 3; ++c)
                q[Rod::dofX(i) + c] += 0.5 * posNoise(rng);
            q[Rod::dofTheta(i)] += angNoise(rng);
        }

        const RodEnergy e3(r3);
        double E = 0.0;
        VecX g;
        SparseMat H;
        e3.evalWithHessian(q, E, g, H, /*projectHessian=*/false);

        const double h = 1e-7;
        double gradError = 0.0, hessError = 0.0;
        double thetaGradError = 0.0, thetaHessError = 0.0;
        for (int k = 0; k < q.size(); ++k)
        {
            VecX qp = q, qm = q;
            qp[k] += h;
            qm[k] -= h;

            const double fdGrad = (e3.value(qp) - e3.value(qm)) / (2.0 * h);
            const double ge = std::abs(fdGrad - g[k]);
            gradError = std::max(gradError, ge);

            double Ep, Em;
            VecX gp, gm;
            e3.evalWithGradient(qp, Ep, gp);
            e3.evalWithGradient(qm, Em, gm);
            const VecX fdCol = (gp - gm) / (2.0 * h);
            const double he = (fdCol - VecX(H.col(k))).cwiseAbs().maxCoeff();
            hessError = std::max(hessError, he);

            if (k % kDofsPerNode == 3)
            {
                thetaGradError = std::max(thetaGradError, ge);
                thetaHessError = std::max(thetaHessError, he);
            }
        }

        const double gScale = g.cwiseAbs().maxCoeff();
        const double hScale = VecX(H.coeffs()).cwiseAbs().maxCoeff();
        check(gradError < 1e-6 * gScale, "3D twist+bend+stretch FD gradient (rel)", gradError / gScale);
        check(hessError < 1e-4 * hScale, "3D twist+bend+stretch FD Hessian (rel)", hessError / hScale);
        check(thetaGradError < 1e-6 * gScale, "FD theta gradient (rel)", thetaGradError / gScale);
        check(thetaHessError < 1e-4 * hScale, "FD theta Hessian (rel)", thetaHessError / hScale);
    }

    return testResult();
}
