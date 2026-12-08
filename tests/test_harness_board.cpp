// Harness board, run start to end for the three materials:
//  - the simulation is sound: every step converges, the cable barely stretches and stays out
//    of pegs AND clip (< 5 % of its radius) at all times, also while it whips around,
//  - the cable is fed properly: it never leaves the feed guide, and its free end visibly bends
//    on the way to the first peg instead of swinging around like a stick,
//  - the routing works: the cable passes the pegs on alternating sides and touches each one,
//    lies in the clip over its full length, and is still there after the grippers let go,
//  - the materials differ: once the fixtures retract, the elastic cable straightens, the
//    semi-plastic one keeps part of the routed shape, the plastic one keeps nearly all of it.

#include "Check.h"
#include "Scenes.h"
#include "ShapeMetrics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <thread>

namespace
{

struct Result
{
    int notConverged = 0;
    int maxIterations = 0;
    double maxPegPen = 0.0;   // in cable radii
    double maxClipPen = 0.0;  // in cable radii
    double maxStrain = 0.0;
    double minInGuide = 1.0;        // fraction of the feed guide that holds the cable, over all steps
    double leadInBow = 0.0;         // sideways distance from a straight line before the first peg [m]
    int pegsPassed = 0;             // on the correct side and touching, before the fixtures retract
    double seatedHeld = 0.0;        // before the grippers open
    double seatedReleased = 0.0;    // before the fixtures retract
    double deviationReleased = 0.0;  // from the routed shape [m]
    double deviationEnd = 0.0;
    double keptBend = 0.0;
    double endSpeed = 0.0;
};

// Pegs the cable passes on the side the slalom asks for (above the 1st, below the 2nd, ...)
// while touching them.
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

// Largest distance of a node from the straight line between the cable ends.
double bow(const Rod& rod)
{
    const Vec3 a = rod.position(0), u = (rod.position(rod.numNodes() - 1) - a).normalized();
    double largest = 0.0;
    for (int i = 0; i < rod.numNodes(); ++i)
        largest = std::max(largest, (rod.position(i) - a).cross(u).norm());
    return largest;
}

Result run(PlasticityPreset preset)
{
    SceneSettings settings = harnessSettings();
    settings.plasticityPreset = preset;
    const auto sim = makeHarnessBoard(settings);
    const double r = settings.material.radius;
    const auto stepAt = [&](double time) { return static_cast<int>(std::lround(time / sim->timeStep)); };

    Result result;
    MatX3 routed;
    bool reachedPeg = false;
    for (int s = 1; s <= stepAt(kHarnessTimeline.end); ++s)
    {
        sim->step();
        result.notConverged += !sim->lastReport().converged;
        result.maxIterations = std::max(result.maxIterations, sim->lastReport().iterations);
        result.maxPegPen = std::max(result.maxPegPen, sim->maxPegPenetration() / r);
        result.maxClipPen = std::max(result.maxClipPen, sim->maxClipPenetration() / r);
        result.maxStrain = std::max(result.maxStrain, sim->rod().edgeStrains().cwiseAbs().maxCoeff());
        result.minInGuide = std::min(result.minInGuide, sim->clipSeatedFraction(1));

        const Peg& first = sim->contactScene().pegs.front();
        for (int e = 0; e < sim->rod().numEdges() && !reachedPeg; ++e)
            reachedPeg = contact::segmentPegDistance<double>(sim->rod().position(e), sim->rod().position(e + 1), first) <
                         first.radius + r;
        if (!reachedPeg)
            result.leadInBow = std::max(result.leadInBow, bow(sim->rod()));

        if (s == stepAt(kHarnessTimeline.released) - 1)
        {
            routed = sim->rod().positions();
            result.seatedHeld = sim->clipSeatedFraction(0);
        }
        if (s == stepAt(kHarnessTimeline.retracted) - 1)
        {
            result.seatedReleased = sim->clipSeatedFraction(0);
            result.pegsPassed = countPassedPegs(*sim);
            result.deviationReleased = shape::meanDeviation(routed, sim->rod().positions());
        }
    }
    result.deviationEnd = shape::meanDeviation(routed, sim->rod().positions());
    result.keptBend = shape::keptBend(routed, sim->rod().positions());
    for (int i = 0; i < sim->rod().numNodes(); ++i)
        result.endSpeed = std::max(result.endSpeed, sim->rod().v.segment<3>(Rod::dofX(i)).norm());
    return result;
}

}  // namespace

int main()
{
    constexpr std::array presets = {PlasticityPreset::Elastic, PlasticityPreset::SemiPlastic,
                                    PlasticityPreset::Plastic};
    std::array<Result, 3> results;
    std::array<std::thread, 3> threads;
    for (size_t k = 0; k < 3; ++k)
        threads[k] = std::thread([&, k] { results[k] = run(presets[k]); });
    for (std::thread& t : threads)
        t.join();

    for (size_t k = 0; k < 3; ++k)
    {
        const Result& x = results[k];
        std::printf("--- %s: moved %.1f mm after release, %.1f mm after retracting\n", plasticityPresetName(presets[k]),
                    1e3 * x.deviationReleased, 1e3 * x.deviationEnd);
        check(x.notConverged == 0, "every step converged (steps that did not)", x.notConverged);
        check(x.maxIterations <= 30, "Newton iterations per step (max)", x.maxIterations);
        check(x.maxPegPen < 0.05, "peg penetration < 5 % of r (max / r)", x.maxPegPen);
        check(x.maxClipPen < 0.05, "clip penetration < 5 % of r (max / r)", x.maxClipPen);
        check(x.maxStrain < 0.02, "strain < 2 % (max)", x.maxStrain);
        check(x.minInGuide == 1.0, "never leaves the feed guide (min fraction)", x.minInGuide);
        check(x.leadInBow > 0.03, "bends on the way to the first peg (bow > 30 mm)", x.leadInBow);
        check(x.pegsPassed == 4, "pegs passed on the correct side, in contact", x.pegsPassed);
        check(x.seatedHeld == 1.0, "seated in the clip after the press (fraction)", x.seatedHeld);
        check(x.seatedReleased == 1.0, "still seated after the grippers open (fraction)", x.seatedReleased);
        check(x.deviationReleased < 0.015, "fixtures hold the route after release (mean move [m])",
              x.deviationReleased);
        check(x.endSpeed < 0.01, "at rest at the end (max speed [m/s])", x.endSpeed);
    }

    std::printf("--- Bend kept after the fixtures retract\n");
    check(results[0].keptBend < 0.10, "elastic: straightens (fraction kept < 0.1)", results[0].keptBend);
    check(results[1].keptBend > 0.35 && results[1].keptBend < 0.65, "semi-plastic: keeps about half",
          results[1].keptBend);
    check(results[2].keptBend > 0.90, "plastic: keeps the routed shape (> 0.9)", results[2].keptBend);
    check(results[0].deviationEnd > results[1].deviationEnd && results[1].deviationEnd > 5.0 * results[2].deviationEnd,
          "spring-back: elastic > semi-plastic >> plastic [m]", results[1].deviationEnd);

    return testResult();
}
