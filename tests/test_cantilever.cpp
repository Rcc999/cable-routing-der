// Cantilever under its own weight vs beam theory.
//
// A beam clamped at one end, loaded by its weight q = rho A g per metre, sags
// at the tip by   delta = q L^4 / (8 B)   (small-sag theory, B = E pi r^4 / 4).
//
// We use a stiff cable (E = 6e10 Pa, like copper wire) so the sag is ~1 % of L,
// where the formula holds.
//
// Our clamp fixes nodes 0 and 1, but node 1 can still bend, and the cable it
// "owns" starts half an edge (l/2) from the wall. So our cantilever acts like
// one clamped at x = l/2, of length L - l/2. Two checks follow from that:
//  1. against plain theory, the error shrinks in proportion to l (halves when N doubles),
//  2. against theory with length L - l/2, the error is far smaller.

#include "Check.h"
#include "scenes/Scenes.h"

#include <cmath>
#include <cstdio>

// Runs the cantilever with N nodes until it stops moving; returns the tip sag.
static double simulatedSag(int numNodes, double& clampDrift)
{
    SceneSettings settings;
    settings.material.youngsModulus = 6e10;
    settings.numNodes = numNodes;
    auto sim = makeCantilever(settings);
    sim->timeStep = 1.0;  // big steps: heavy damping, reaches rest quickly

    const Vec3 clamp0 = sim->rod().position(0);
    const Vec3 clamp1 = sim->rod().position(1);

    for (int s = 0; s < 200; ++s)
    {
        sim->step();
        if (s >= 5 && sim->rod().v.cwiseAbs().maxCoeff() < 1e-10)
            break;
    }

    clampDrift = std::max((sim->rod().position(0) - clamp0).norm(), (sim->rod().position(1) - clamp1).norm());
    return -sim->rod().position(numNodes - 1).z();
}

int main()
{
    const SceneSettings settings;
    Material m;
    m.youngsModulus = 6e10;
    const double L = settings.length;
    const double q = m.density * m.area() * 9.81;
    const double theory = q * std::pow(L, 4) / (8.0 * m.bendStiffness());

    std::printf("       theory: delta = %.4f mm (%.2f %% of L)\n", theory * 1e3, 100.0 * theory / L);
    std::printf("       %5s  %12s  %10s  %22s\n", "N", "delta [mm]", "error [%]", "error vs L - l/2 [%]");

    double previousError = 1e9;
    bool shrinking = true;
    double maxDrift = 0.0;
    double lastError = 0.0;
    double maxShiftedError = 0.0;
    for (int numNodes : {11, 21, 41, 81})
    {
        double drift;
        const double sag = simulatedSag(numNodes, drift);
        const double error = std::abs(sag - theory) / theory;

        const double edge = L / (numNodes - 1);
        const double shiftedTheory = theory * std::pow((L - 0.5 * edge) / L, 4);
        const double shiftedError = std::abs(sag - shiftedTheory) / shiftedTheory;
        maxShiftedError = std::max(maxShiftedError, shiftedError);

        std::printf("       %5d  %12.4f  %10.3f  %22.3f\n", numNodes, sag * 1e3, 100.0 * error, 100.0 * shiftedError);

        shrinking = shrinking && error < previousError;
        previousError = error;
        maxDrift = std::max(maxDrift, drift);
        lastError = error;
    }

    check(shrinking, "error shrinks every time N doubles", lastError);
    check(lastError < 0.03, "error at N = 81 below 3 %", lastError);
    check(maxShiftedError < 0.01, "error vs length L - l/2 below 1 % for every N", maxShiftedError);
    check(maxDrift == 0.0, "clamped nodes never move (max drift, m)", maxDrift);

    return testResult();
}
