// Two-gripper hand-over validation test:
//  1. Gripper A (holding the cable 8 edges behind the tip) threads Pegs 1 & 2 and pauses,
//  2. Gripper B grasps the protruding tip cleanly with minimal position jump during dual hold,
//  3. Gripper A releases and Gripper B threads Pegs 3 & 4, presses into the U-clip, and releases,
//  4. Every step converges, peg/clip penetration stays < 5% of r, strain < 2%,
//     cable never leaves the feed guide, passes all 4 pegs on alternating sides, and stays seated in the clip.

#include "Check.h"
#include "PegPassing.h"
#include "scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

int main()
{
    SceneSettings settings = harnessSettings();
    settings.plasticityPreset = PlasticityPreset::SemiPlastic;
    const auto sim = makeGripperHandover(settings);
    const double r = settings.material.radius;
    const auto stepAt = [&](double time) { return static_cast<int>(std::lround(time / sim->timeStep)); };

    const int graspStep = stepAt(kHandoverTimeline.graspB);
    const int releaseAStep = stepAt(kHandoverTimeline.releaseA);
    const int releaseBStep = stepAt(kHandoverTimeline.released);
    const int endStep = stepAt(kHandoverTimeline.end);

    const auto bases = handoverFrankaBases();
    const auto initTargets = handoverFrankaTargetsAt(*sim, 0.0);
    std::array<franka::Vec7, 2> qArms = {
        franka::solveIK(initTargets[0].tcp, franka::homeJoints(), bases[0], franka::homeJoints(), 200),
        franka::solveIK(initTargets[1].tcp, franka::homeJoints(), bases[1], franka::homeJoints(), 200),
    };

    int notConverged = 0;
    int maxIterations = 0;
    double maxPegPen = 0.0;
    double maxClipPen = 0.0;
    double maxStrain = 0.0;
    double minInGuide = 1.0;
    double graspJump = 0.0;
    double maxIkPosErr = 0.0;
    double dualHoldHandDist = 0.0;
    bool bothHeldDuringOverlap = false;
    double seatedHeld = 0.0;
    double seatedEnd = 0.0;

    for (int s = 1; s <= endStep; ++s)
    {
        const Vec3 tipBefore = sim->rod().position(sim->rod().numNodes() - 1);
        sim->step();

        notConverged += !sim->lastReport().converged;
        maxIterations = std::max(maxIterations, sim->lastReport().iterations);
        maxPegPen = std::max(maxPegPen, sim->maxPegPenetration() / r);
        maxClipPen = std::max(maxClipPen, sim->maxClipPenetration() / r);
        maxStrain = std::max(maxStrain, sim->rod().edgeStrains().cwiseAbs().maxCoeff());
        minInGuide = std::min(minInGuide, sim->clipSeatedFraction(1));

        if (s == graspStep)
        {
            const Vec3 tipAfter = sim->rod().position(sim->rod().numNodes() - 1);
            graspJump = (tipAfter - tipBefore).norm();
        }
        if (s == (graspStep + releaseAStep) / 2)
        {
            const double t = sim->time();
            bothHeldDuringOverlap = sim->grippers()[0].isActive(t) && sim->grippers()[1].isActive(t);
            dualHoldHandDist =
                (franka::tcpPose(qArms[0], bases[0]).position - franka::tcpPose(qArms[1], bases[1]).position).norm();
        }
        if (s == releaseBStep - 1)
            seatedHeld = sim->clipSeatedFraction(0);

        const auto targets = handoverFrankaTargetsAt(*sim, sim->time());
        for (int a = 0; a < 2; ++a)
        {
            qArms[a] = franka::solveIK(targets[a].tcp, qArms[a], bases[a]);
            const franka::Pose actual = franka::tcpPose(qArms[a], bases[a]);
            maxIkPosErr = std::max(maxIkPosErr, (targets[a].tcp.position - actual.position).norm());
        }
    }

    seatedEnd = sim->clipSeatedFraction(0);
    const int pegsPassed = countPassedPegs(*sim);

    std::printf("--- Dual-Franka hand-over: grasp jump = %.3f mm, max IK err = %.3f mm, hand spacing = %.1f mm, pegs = %d/4\n",
                1e3 * graspJump, 1e3 * maxIkPosErr, 1e3 * dualHoldHandDist, pegsPassed);
    check(notConverged == 0, "every step converged (steps that did not)", notConverged);
    check(maxIterations <= 40, "Newton iterations per step (max)", maxIterations);
    check(maxIkPosErr < 5e-4, "dual Franka IK position error < 0.5 mm [m]", maxIkPosErr);
    check(dualHoldHandDist > 0.045, "Panda Hands clear each other during dual hold [m]", dualHoldHandDist);
    check(maxPegPen < 0.05, "peg penetration < 5 % of r (max / r)", maxPegPen);
    check(maxClipPen < 0.05, "clip penetration < 5 % of r (max / r)", maxClipPen);
    check(maxStrain < 0.02, "strain < 2 % (max)", maxStrain);
    check(minInGuide == 1.0, "never leaves the feed guide (min fraction)", minInGuide);
    check(bothHeldDuringOverlap, "both grippers hold cable during overlap", bothHeldDuringOverlap ? 1.0 : 0.0);
    check(graspJump < 0.002, "smooth hand-over (tip jump < 2 mm [m])", graspJump);
    check(pegsPassed == 4, "all 4 pegs passed on correct side, in contact", pegsPassed);
    check(seatedHeld == 1.0, "seated in U-clip before Gripper B releases", seatedHeld);
    check(seatedEnd == 1.0, "stays seated in U-clip after Gripper B releases", seatedEnd);

    return testResult();
}
