// Twist buckling validation test:
//  1. Twisting a clamped rod past the critical threshold causes it to buckle
//     out-of-plane into a 3D loop (significant deflection in both y and z),
//     with every Newton step converging and Phi monotone.
//  2. With zero twist (same axial slack and perturbation), the rod stays planar
//     in the x-z plane (no out-of-plane y deflection).
//  3. Stiffness sensitivity: increasing Young's modulus E scales elastic energy
//     proportionally, and increasing twist/bend ratio (lowering Poisson's ratio)
//     increases out-of-plane buckling response for a given twist.

#include "Check.h"
#include "scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

struct BucklingResult
{
    int notConverged = 0;
    int phiIncreases = 0;
    double maxY = 0.0;
    double maxZ = 0.0;
    double finalBend = 0.0;
    double finalTwist = 0.0;
};

static BucklingResult runBuckling(const SceneSettings& settings, int steps)
{
    auto sim = makeTwistBuckling(settings);
    BucklingResult res;

    for (int s = 0; s < steps; ++s)
    {
        sim->step();
        const StepReport& rep = sim->lastReport();
        res.notConverged += !rep.converged;
        for (size_t k = 1; k < rep.objectiveHistory.size(); ++k)
            res.phiIncreases += rep.objectiveHistory[k] > rep.objectiveHistory[k - 1] + 1e-14;

        for (int i = 0; i < sim->rod().numNodes(); ++i)
        {
            res.maxY = std::max(res.maxY, std::abs(sim->rod().position(i).y()));
            res.maxZ = std::max(res.maxZ, std::abs(sim->rod().position(i).z()));
        }
    }
    res.finalBend = sim->bendEnergy();
    res.finalTwist = sim->twistEnergy();
    return res;
}

int main()
{
    const int steps = 220;  // ~3.67 s at h = 1/60 s

    // 1. Standard twisted buckling
    SceneSettings twisted;
    twisted.twistTurns = 3.5;
    twisted.slackFraction = 0.15;
    const BucklingResult rTwisted = runBuckling(twisted, steps);

    std::printf("       twisted (3.5 turns): max |y| = %.2f mm, max |z| = %.2f mm, E_bend = %.3e J, E_twist = %.3e J\n",
                rTwisted.maxY * 1e3, rTwisted.maxZ * 1e3, rTwisted.finalBend, rTwisted.finalTwist);

    check(rTwisted.notConverged == 0, "twisted: every Newton step converged", rTwisted.notConverged);
    check(rTwisted.phiIncreases == 0, "twisted: Phi never increases", rTwisted.phiIncreases);
    check(rTwisted.maxY > 0.02 * twisted.length, "twisted: buckles out-of-plane (max |y| > 2% L)", rTwisted.maxY);
    check(rTwisted.maxZ > 0.02 * twisted.length, "twisted: large transverse loop (max |z| > 2% L)", rTwisted.maxZ);

    // 2. Zero twist comparison: should stay planar (max |y| ~ 0)
    SceneSettings untwisted = twisted;
    untwisted.twistTurns = 0.0;
    const BucklingResult rUntwisted = runBuckling(untwisted, steps);

    std::printf("       untwisted (0 turns): max |y| = %.2e mm, max |z| = %.2f mm\n", rUntwisted.maxY * 1e3,
                rUntwisted.maxZ * 1e3);

    check(rUntwisted.notConverged == 0, "untwisted: every Newton step converged", rUntwisted.notConverged);
    check(rUntwisted.maxY < 1e-6, "untwisted: stays planar (max |y| < 1e-6 m)", rUntwisted.maxY);
    check(rUntwisted.maxZ > 0.02 * untwisted.length, "untwisted: planar Euler buckle in z", rUntwisted.maxZ);

    // 3. Stiffness scaling: doubling E with same geometry scales stored elastic energy up,
    //    and raising twist-to-bend stiffness ratio GJ/EI = 1/(1+nu) increases out-of-plane
    //    buckling for an intermediate twist.
    SceneSettings stiffer = twisted;
    stiffer.material.youngsModulus = 2.0 * twisted.material.youngsModulus;
    const BucklingResult rStiffer = runBuckling(stiffer, steps);
    const double eBase = rTwisted.finalBend + rTwisted.finalTwist;
    const double eStiff = rStiffer.finalBend + rStiffer.finalTwist;
    check(rStiffer.notConverged == 0, "stiffer E: every Newton step converged", rStiffer.notConverged);
    check(eStiff > 1.5 * eBase, "stiffer E (2x): elastic energy increases significantly", eStiff / eBase);

    SceneSettings lowTwistStiff = twisted;
    lowTwistStiff.twistTurns = 0.4;
    lowTwistStiff.slackFraction = 0.08;
    lowTwistStiff.material.poissonRatio = 0.45;  // lower GJ / EI = 0.69
    SceneSettings highTwistStiff = lowTwistStiff;
    highTwistStiff.material.poissonRatio = 0.0;  // higher GJ / EI = 1.00
    const BucklingResult rLowG = runBuckling(lowTwistStiff, steps);
    const BucklingResult rHighG = runBuckling(highTwistStiff, steps);
    std::printf("       GJ/EI sensitivity (0.4 turns): max |y| = %.2f mm (nu=0.45) vs %.2f mm (nu=0.0)\n",
                rLowG.maxY * 1e3, rHighG.maxY * 1e3);
    check(rLowG.notConverged == 0 && rHighG.notConverged == 0, "GJ/EI runs: every Newton step converged",
          rLowG.notConverged + rHighG.notConverged);
    check(rHighG.maxY > 1.2 * rLowG.maxY, "higher GJ/EI gives larger out-of-plane deflection", rHighG.maxY / rLowG.maxY);

    return testResult();
}
