// Harness-board routing & three-material comparison validation test:
//  Runs the full 4-peg + U-clip routing, press-in, hold, and release for all three
//  material presets (Elastic, SemiPlastic, Plastic) and verifies:
//   1. every Newton step converges across all three runs,
//   2. maximum peg penetration stays below 5% of cable radius r,
//   3. cable is cleanly seated inside the U-clip at press-in time,
//   4. after gripper release, the three materials separate clearly in spring-back:
//      Plastic < SemiPlastic < Elastic (mean deviation from the routed shape).

#include "Check.h"
#include "Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace
{

struct HarnessRunMetrics
{
    int notConverged = 0;
    int maxIter = 0;
    double maxPegPen = 0.0;
    double maxStrain = 0.0;
    int clipNodesAtHold = 0;
    int clipNodesAfterRelease = 0;
    double meanSpringBack = 0.0;  // mean node displacement from routed shape after release [m]
    double tipSpringBack = 0.0;   // tip displacement from routed shape after release [m]
};

HarnessRunMetrics runHarnessPreset(PlasticityPreset preset)
{
    SceneSettings settings;
    settings.plasticityPreset = preset;
    auto sim = makeHarnessBoard(settings);

    const double dt = sim->timeStep;
    const int releaseStep = static_cast<int>(std::round(kHarnessBoardReleaseTime / dt));
    const int totalSteps = releaseStep + 120;  // 2.0 s post-release settling

    HarnessRunMetrics m;
    MatX3 routedPositions;

    for (int s = 1; s <= totalSteps; ++s)
    {
        sim->step();
        const StepReport& rep = sim->lastReport();
        m.notConverged += !rep.converged;
        m.maxIter = std::max(m.maxIter, rep.iterations);
        m.maxPegPen = std::max(m.maxPegPen, sim->maxPegPenetration());
        m.maxStrain = std::max(m.maxStrain, sim->rod().edgeStrains().cwiseAbs().maxCoeff());

        if (s == releaseStep - 1)
        {
            routedPositions = sim->rod().positions();
            for (int i = 0; i < sim->rod().numNodes(); ++i)
                if (contact::isPointInsideUClip(sim->rod().position(i), sim->contactScene().clips.front()))
                    ++m.clipNodesAtHold;
        }
    }

    const MatX3 finalPositions = sim->rod().positions();
    for (int i = 0; i < sim->rod().numNodes(); ++i)
    {
        if (contact::isPointInsideUClip(sim->rod().position(i), sim->contactScene().clips.front()))
            ++m.clipNodesAfterRelease;
        m.meanSpringBack += (finalPositions.row(i) - routedPositions.row(i)).norm();
    }
    m.meanSpringBack /= static_cast<double>(sim->rod().numNodes());
    m.tipSpringBack =
        (finalPositions.row(sim->rod().numNodes() - 1) - routedPositions.row(sim->rod().numNodes() - 1)).norm();

    std::printf("       %-12s: notConv=%d, maxIter=%2d, maxPen=%.2f%% r, maxStrain=%.2e, clipHold=%d, clipEnd=%d, "
                "meanSpring=%.4f m, tipSpring=%.4f m\n",
                plasticityPresetName(preset), m.notConverged, m.maxIter,
                100.0 * m.maxPegPen / sim->rod().material().radius, m.maxStrain, m.clipNodesAtHold,
                m.clipNodesAfterRelease, m.meanSpringBack, m.tipSpringBack);
    return m;
}

}  // namespace

int main()
{
    const HarnessRunMetrics elastic = runHarnessPreset(PlasticityPreset::Elastic);
    const HarnessRunMetrics semi = runHarnessPreset(PlasticityPreset::SemiPlastic);
    const HarnessRunMetrics plastic = runHarnessPreset(PlasticityPreset::Plastic);

    const double r = Material{}.radius;
    const int totalNotConv = elastic.notConverged + semi.notConverged + plastic.notConverged;
    const double maxPenRatio = std::max({elastic.maxPegPen, semi.maxPegPen, plastic.maxPegPen}) / r;
    const double maxStrain = std::max({elastic.maxStrain, semi.maxStrain, plastic.maxStrain});

    check(totalNotConv == 0, "all 3 harness-board runs converged every step", totalNotConv);
    check(maxPenRatio < 0.05, "max peg penetration < 5% of r (ratio pen/r)", maxPenRatio);
    check(maxStrain < 0.05, "cable strain stays small (< 5%)", maxStrain);
    check(elastic.clipNodesAtHold >= 2 && semi.clipNodesAtHold >= 2 && plastic.clipNodesAtHold >= 2,
          "cable seated inside U-clip before release",
          std::min({elastic.clipNodesAtHold, semi.clipNodesAtHold, plastic.clipNodesAtHold}));
    check(plastic.clipNodesAfterRelease >= 2, "plastic cable stays seated in U-clip after release",
          plastic.clipNodesAfterRelease);
    check(plastic.meanSpringBack < semi.meanSpringBack && semi.meanSpringBack < elastic.meanSpringBack,
          "spring-back ordering: plastic < semi-plastic < elastic", semi.meanSpringBack);
    check(elastic.meanSpringBack > 2.0 * plastic.meanSpringBack,
          "elastic springs back significantly more than plastic (ratio)",
          elastic.meanSpringBack / std::max(1e-9, plastic.meanSpringBack));

    return testResult();
}
