// Newton checks on the swinging chain (10 s at h = 1/60 s):
//  1. every step converges,
//  2. Phi never goes up inside a step (the line search works),
//  3. the pinned node never moves,
//  4. the chain ends roughly below the pin (still swinging a little after 10 s).

#include "Check.h"
#include "Scenes.h"

#include <cmath>

int main()
{
    const SceneSettings settings;  // 40 cm, 41 nodes, default cable
    auto sim = makeHangingChain(settings);

    int notConverged = 0;
    int phiIncreases = 0;
    int maxIterations = 0;
    double pinDrift = 0.0;

    for (int s = 0; s < 600; ++s)
    {
        sim->step();
        const StepReport& report = sim->lastReport();

        notConverged += !report.converged;
        maxIterations = std::max(maxIterations, report.iterations);
        for (size_t k = 1; k < report.objectiveHistory.size(); ++k)
            phiIncreases += report.objectiveHistory[k] > report.objectiveHistory[k - 1];
        pinDrift = std::max(pinDrift, sim->rod().position(0).norm());
    }

    const Vec3 tip = sim->rod().position(sim->rod().numNodes() - 1);
    const double horizontalOffset = std::hypot(tip.x(), tip.y());

    check(notConverged == 0, "every step converged (steps that did not)", notConverged);
    check(maxIterations <= 30, "max Newton iterations in one step", maxIterations);
    check(phiIncreases == 0, "Phi never increases (number of increases)", phiIncreases);
    check(pinDrift == 0.0, "pinned node stays at the origin (max drift, m)", pinDrift);
    check(horizontalOffset < 0.05 * settings.length, "tip ends below the pin (horizontal offset, m)", horizontalOffset);
    check(tip.z() < -0.98 * settings.length, "tip ends ~L below the pin (z, m)", tip.z());

    return testResult();
}
