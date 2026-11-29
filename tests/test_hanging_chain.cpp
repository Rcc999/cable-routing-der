// Hanging chain at rest vs theory.
//
// At rest, edge j holds up everything below it, so its tension is the weight
// W_j of nodes j+1 .. N-1. The stretch energy's tension is k_s * eps, so
//   eps_j = W_j / k_s       (exact for our discrete model)
//
// We use a soft cable (E = 1e6 Pa) so the strain is clearly visible (~1 %),
// big time steps (h = 1 s) so the swing dies out quickly, and a stricter
// Newton tolerance: near the bottom the chain has almost no tension, so a
// leftover force of 1e-9 N (the default) would still leave ~1e-8 m of wobble.

#include "Check.h"
#include "Scenes.h"

#include <cmath>

int main()
{
    SceneSettings settings;
    settings.material.youngsModulus = 1e6;
    auto sim = makeHangingChain(settings);
    sim->timeStep = 1.0;
    sim->newton.gradientTolerance = 1e-12;

    // Run until the chain has stopped moving.
    int steps = 0;
    while (steps < 1000 && (steps < 5 || sim->rod().v.cwiseAbs().maxCoeff() > 1e-10))
    {
        sim->step();
        ++steps;
    }
    check(steps < 1000, "chain comes to rest (steps needed)", steps);

    const Rod& rod = sim->rod();
    const int n = rod.numNodes();
    const double ks = rod.material().stretchStiffness();
    const double g = sim->gravity.norm();
    const VecX strains = rod.edgeStrains();

    // Compare every edge with eps_j = W_j / k_s. Errors are measured relative to
    // the largest strain (top edge): bottom edges have almost no strain, so
    // dividing by their own tiny value would only amplify rounding.
    const double topExpected = (rod.totalMass() - rod.massPerDof()[Rod::dofX(0)]) * g / ks;
    double maxRelError = 0.0;
    double weightBelow = 0.0;
    for (int j = n - 2; j >= 0; --j)  // from the bottom edge up, accumulating the weight
    {
        weightBelow += rod.massPerDof()[Rod::dofX(j + 1)] * g;
        const double expected = weightBelow / ks;
        maxRelError = std::max(maxRelError, std::abs(strains[j] - expected) / topExpected);
    }
    check(maxRelError < 1e-6, "strain = weight below / k_s (max error / top strain)", maxRelError);

    // Top edge carries the whole chain minus the pinned node.
    check(std::abs(strains[0] - topExpected) < 1e-6 * topExpected, "top edge strain (value)", strains[0]);

    // Hangs straight down: no node off the vertical line through the pin.
    double maxOffset = 0.0;
    for (int i = 0; i < n; ++i)
        maxOffset = std::max(maxOffset, std::hypot(rod.position(i).x(), rod.position(i).y()));
    check(maxOffset < 1e-6, "hangs vertically (max horizontal offset, m)", maxOffset);

    // Total length = rest length stretched by every edge's strain.
    const double length = -rod.position(n - 1).z();
    double expectedLength = 0.0;
    for (int j = 0; j < n - 1; ++j)
        expectedLength += rod.restEdgeLength(j) * (1.0 + strains[j]);
    check(std::abs(length - expectedLength) < 1e-9, "length = sum of stretched edges (error, m)",
          std::abs(length - expectedLength));
    std::printf("       chain length %.5f m (rest %.5f m)\n", length, settings.length);

    return testResult();
}
