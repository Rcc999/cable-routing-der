#include "Scenes.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace
{

double smoothstep(double t)
{
    const double s = std::clamp(t, 0.0, 1.0);
    return s * s * (3.0 - 2.0 * s);
}

}  // namespace

std::unique_ptr<Simulator> makeHangingChain(const SceneSettings& settings)
{
    const Rod rod = Rod::straight(Vec3(0, 0, 0), Vec3(settings.length, 0, 0), settings.numNodes, settings.material);

    BoundaryConditions bc(rod.numDofs());
    bc.fixNodePosition(0, Vec3(0, 0, 0));
    bc.fixAllThetas(rod.q);

    return std::make_unique<Simulator>(rod, bc);
}

std::unique_ptr<Simulator> makeCantilever(const SceneSettings& settings)
{
    const Rod rod = Rod::straight(Vec3(0, 0, 0), Vec3(settings.length, 0, 0), settings.numNodes, settings.material);

    BoundaryConditions bc(rod.numDofs());
    bc.fixNodePosition(0, rod.position(0));
    if (settings.clamp)
    {
        bc.fixNodePosition(1, rod.position(1));  // second node fixes the tangent direction
        bc.fixEdgeTheta(0, 0.0);                 // clamped edge cannot spin about its axis
    }
    bc.fixUnusedLastTheta(rod.numNodes());

    return std::make_unique<Simulator>(rod, bc);
}

std::unique_ptr<Simulator> makeTwistBuckling(const SceneSettings& settings)
{
    Rod rod = Rod::straight(Vec3(0, 0, 0), Vec3(settings.length, 0, 0), settings.numNodes, settings.material);

    // Tiny out-of-line perturbation (1e-4 * L) breaks perfect axial symmetry so
    // Newton leaves the unstable straight equilibrium once twist exceeds the threshold.
    const int n = rod.numNodes();
    for (int i = 2; i < n - 2; ++i)
    {
        const double s = static_cast<double>(i) / (n - 1);
        rod.q[Rod::dofX(i) + 2] += 1e-4 * settings.length * std::sin(std::numbers::pi * s);
    }
    rod.updateFrames();

    BoundaryConditions bc(rod.numDofs());
    // Left end: fixed clamp (nodes 0, 1 and edge 0 angle).
    bc.fixNodePosition(0, rod.position(0));
    bc.fixNodePosition(1, rod.position(1));
    bc.fixEdgeTheta(0, 0.0);
    bc.fixUnusedLastTheta(n);

    // Right end clamp trajectory:
    //  - Phase 1 (0 -> 1.2 s): wind up 70% of the twist at full length.
    //  - Phase 2 (1.2 -> 3.2 s): finish twisting while bringing the clamp inward to pop into a 3D loop.
    const double lEnd = rod.restEdgeLength(n - 2);
    const double totalTwist = 2.0 * std::numbers::pi * settings.twistTurns;
    const double xStart = settings.length;
    const double xEnd = settings.length * (1.0 - settings.slackFraction);

    auto updater = [n, lEnd, totalTwist, xStart, xEnd](double t, BoundaryConditions& targetBc)
    {
        double x = xStart;
        double theta = 0.0;
        if (t <= 1.2)
        {
            const double s = smoothstep(t / 1.2);
            theta = s * 0.7 * totalTwist;
        }
        else
        {
            const double s = smoothstep((t - 1.2) / 2.0);
            x = (1.0 - s) * xStart + s * xEnd;
            theta = (0.7 + 0.3 * s) * totalTwist;
        }
        targetBc.fixNodePosition(n - 1, Vec3(x, 0.0, 0.0));
        targetBc.fixNodePosition(n - 2, Vec3(x - lEnd, 0.0, 0.0));
        targetBc.fixEdgeTheta(n - 2, theta);
    };
    updater(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, updater);
    sim->gravity = Vec3::Zero();
    sim->timeStep = 1.0 / 60.0;
    return sim;
}
