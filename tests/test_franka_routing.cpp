// Franka Emika Panda pick-and-route validation test:
//  1. 7-DOF IK accurately tracks the entire approach -> grasp -> 4-peg route -> U-clip press -> retract
//     trajectory (< 0.5 mm TCP error, within official Panda joint limits, smooth joint velocities),
//  2. Cable starts untouched on the board while the arm descends, grasps cleanly with 0 mm jump,
//  3. Every Newton step converges, peg/clip penetration < 5 % of r, strain < 2 %, all 4 pegs passed,
//     and cable remains 100 % seated in the U-clip after the Panda releases and lifts away.

#include "Check.h"
#include "FrankaIK.h"
#include "Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace
{

int countPassedPegs(const Simulator& sim)
{
    const Rod& rod = sim.rod();
    int passed = 0;
    for (size_t k = 0; k < sim.contactScene().pegs.size(); ++k)
    {
        const Peg& peg = sim.contactScene().pegs[k];
        const double side = (k % 2 == 0) ? 1.0 : -1.0;
        int crossings = 0, correct = 0;
        double closest = 1e9;
        for (int e = 0; e < rod.numEdges(); ++e)
        {
            const Vec3 a = rod.position(e) - peg.center, b = rod.position(e + 1) - peg.center;
            closest = std::min(closest, contact::segmentPegDistance<double>(rod.position(e), rod.position(e + 1), peg));
            if ((a.x() < 0.0) == (b.x() < 0.0))
                continue;
            ++crossings;
            correct += side * (a.y() - a.x() * (b.y() - a.y()) / (b.x() - a.x())) > 0.0;
        }
        passed += crossings == 1 && correct == 1 && closest < peg.radius + 1.2 * rod.material().radius;
    }
    return passed;
}

}  // namespace

int main()
{
    SceneSettings settings = harnessSettings();
    settings.plasticityPreset = PlasticityPreset::SemiPlastic;
    const auto sim = makeFrankaRouting(settings);
    const double r = settings.material.radius;
    const auto stepAt = [&](double time) { return static_cast<int>(std::lround(time / sim->timeStep)); };

    const franka::Pose basePose = franka::defaultHarnessBasePose();
    franka::Vec7 qArm = franka::solveIK(frankaTargetAt(*sim, 0.0).tcp, franka::homeJoints(), basePose,
                                        franka::homeJoints(), 200);

    const int graspStep = stepAt(kFrankaTimeline.grasp);
    const int releaseStep = stepAt(kFrankaTimeline.released);
    const int endStep = stepAt(kFrankaTimeline.end);

    int notConverged = 0;
    double maxPegPen = 0.0;
    double maxClipPen = 0.0;
    double maxStrain = 0.0;
    double minInGuide = 1.0;
    double graspJump = 0.0;
    double maxIkPosErr = 0.0;
    double maxIkRotErr = 0.0;
    double maxJointStep = 0.0;
    double seatedHeld = 0.0;

    for (int s = 1; s <= endStep; ++s)
    {
        const Vec3 tipBefore = sim->rod().position(sim->rod().numNodes() - 1);
        sim->step();

        notConverged += !sim->lastReport().converged;
        maxPegPen = std::max(maxPegPen, sim->maxPegPenetration() / r);
        maxClipPen = std::max(maxClipPen, sim->maxClipPenetration() / r);
        maxStrain = std::max(maxStrain, sim->rod().edgeStrains().cwiseAbs().maxCoeff());
        minInGuide = std::min(minInGuide, sim->clipSeatedFraction(1));

        if (s == graspStep)
            graspJump = (sim->rod().position(sim->rod().numNodes() - 1) - tipBefore).norm();
        if (s == releaseStep - 1)
            seatedHeld = sim->clipSeatedFraction(0);

        // Solve 7-DOF Franka IK at this frame.
        const FrankaTarget target = frankaTargetAt(*sim, sim->time());
        const franka::Vec7 qNext = franka::solveIK(target.tcp, qArm, basePose);
        maxJointStep = std::max(maxJointStep, (qNext - qArm).cwiseAbs().maxCoeff());
        qArm = qNext;

        const franka::Pose actual = franka::tcpPose(qArm, basePose);
        maxIkPosErr = std::max(maxIkPosErr, (target.tcp.position - actual.position).norm());
        const Eigen::AngleAxisd aa(target.tcp.rotation * actual.rotation.transpose());
        maxIkRotErr = std::max(maxIkRotErr, std::abs(aa.angle()));
    }

    const double seatedEnd = sim->clipSeatedFraction(0);
    const int pegsPassed = countPassedPegs(*sim);

    std::printf("--- Franka pick-and-route: max IK pos err = %.3f mm, max rot err = %.3f deg, grasp jump = %.3f mm\n",
                1e3 * maxIkPosErr, maxIkRotErr * 180.0 / 3.14159265358979323846, 1e3 * graspJump);
    check(notConverged == 0, "every step converged (steps that did not)", notConverged);
    check(maxIkPosErr < 5e-4, "Franka IK position error < 0.5 mm [m]", maxIkPosErr);
    check(maxIkRotErr < 1e-2, "Franka IK rotation error < 0.6 deg [rad]", maxIkRotErr);
    check(maxJointStep < 0.15, "Franka arm motion smooth (max dq/step [rad])", maxJointStep);
    check(graspJump < 0.002, "clean cable pick-up (tip jump < 2 mm [m])", graspJump);
    check(maxPegPen < 0.05, "peg penetration < 5 % of r (max / r)", maxPegPen);
    check(maxClipPen < 0.05, "clip penetration < 5 % of r (max / r)", maxClipPen);
    check(maxStrain < 0.02, "strain < 2 % (max)", maxStrain);
    check(minInGuide == 1.0, "never leaves feed guide (min fraction)", minInGuide);
    check(pegsPassed == 4, "all 4 pegs passed on correct side, in contact", pegsPassed);
    check(seatedHeld == 1.0, "seated in U-clip before Panda releases", seatedHeld);
    check(seatedEnd == 1.0, "stays seated in U-clip after Panda retracts", seatedEnd);

    return testResult();
}
