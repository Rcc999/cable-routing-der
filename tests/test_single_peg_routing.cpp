// Single-peg routing validation test:
//  1. Every Newton step converges and Phi never increases during the full wrap,
//  2. Maximum peg penetration stays strictly below 5% of cable radius r at every step,
//  3. No tunneling: every edge stays outside the peg core and the cable wraps
//     cleanly around the peg (> 150 deg angular contact/wrap coverage),
//  4. Strains stay realistic (cable does not explode or stretch excessively).

#include "Check.h"
#include "scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>

int main()
{
    SceneSettings settings;
    settings.wrapDegrees = 210.0;
    auto sim = makeSinglePegRouting(settings);

    const Peg& peg = sim->contactScene().pegs.front();
    const double r = sim->rod().material().radius;
    const int steps = 210;  // 3.5 s at h = 1/60 s

    int notConverged = 0;
    int phiIncreases = 0;
    int maxIter = 0;
    double maxPen = 0.0;
    double maxStrain = 0.0;
    double minCenterDist = 1e9;

    for (int s = 0; s < steps; ++s)
    {
        sim->step();
        const StepReport& rep = sim->lastReport();

        notConverged += !rep.converged;
        maxIter = std::max(maxIter, rep.iterations);
        for (size_t k = 1; k < rep.objectiveHistory.size(); ++k)
            phiIncreases += rep.objectiveHistory[k] > rep.objectiveHistory[k - 1] + 1e-14;

        maxPen = std::max(maxPen, sim->maxPegPenetration());
        maxStrain = std::max(maxStrain, sim->rod().edgeStrains().cwiseAbs().maxCoeff());

        for (int e = 0; e < sim->rod().numEdges(); ++e)
        {
            const double d =
                contact::segmentPegDistance<double>(sim->rod().position(e), sim->rod().position(e + 1), peg);
            minCenterDist = std::min(minCenterDist, d);
        }
    }

    // Measure angular wrap around the peg for nodes close to the peg surface (within 3 mm).
    double minAngle = 1e9;
    double maxAngle = -1e9;
    int nearPegCount = 0;
    for (int i = 0; i < sim->rod().numNodes(); ++i)
    {
        const Vec2 rel(sim->rod().position(i).x() - peg.center.x(), sim->rod().position(i).y() - peg.center.y());
        if (rel.norm() < peg.radius + r + 0.003)
        {
            double ang = std::atan2(rel.y(), rel.x());
            if (ang < -0.75 * std::numbers::pi)
                ang += 2.0 * std::numbers::pi;
            minAngle = std::min(minAngle, ang);
            maxAngle = std::max(maxAngle, ang);
            ++nearPegCount;
        }
    }
    const double wrapDeg = (nearPegCount >= 2) ? (maxAngle - minAngle) * 180.0 / std::numbers::pi : 0.0;
    const double penFraction = maxPen / r;

    std::printf("       maxIter = %d, maxPen = %.3f %% of r, maxStrain = %.2e, wrap = %.1f deg (%d nodes near peg)\n",
                maxIter, 100.0 * penFraction, maxStrain, wrapDeg, nearPegCount);

    check(notConverged == 0, "every Newton step converged", notConverged);
    check(phiIncreases == 0, "Phi never increases", phiIncreases);
    check(penFraction < 0.05, "max peg penetration < 5% of r (ratio pen/r)", penFraction);
    check(minCenterDist > peg.radius, "no tunneling (min dist to peg axis > R_peg)", minCenterDist);
    check(wrapDeg > 150.0, "cable wraps around peg (> 150 deg)", wrapDeg);
    check(maxStrain < 0.05, "cable strain stays small (< 5%)", maxStrain);

    return testResult();
}
