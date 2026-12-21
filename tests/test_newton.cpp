// Newton checks on the swinging chain (10 s at h = 1/60 s):
//  1. every step converges,
//  2. Phi never goes up inside a step, beyond rounding error (the line search works),
//  3. the pinned node never moves.

#include "Check.h"
#include "scenes/Scenes.h"

#include <algorithm>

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
            phiIncreases += report.objectiveHistory[k] > report.objectiveHistory[k - 1] + 1e-14;
        pinDrift = std::max(pinDrift, sim->rod().position(0).norm());
    }

    check(notConverged == 0, "every step converged (steps that did not)", notConverged);
    check(maxIterations <= 30, "max Newton iterations in one step", maxIterations);
    check(phiIncreases == 0, "Phi never increases (number of increases)", phiIncreases);
    check(pinDrift == 0.0, "pinned node stays at the origin (max drift, m)", pinDrift);

    return testResult();
}
