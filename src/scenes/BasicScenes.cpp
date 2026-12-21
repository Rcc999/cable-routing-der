// Basic validation & progression scenes:
//   - Hanging chain (stretch + gravity)
//   - Cantilever beam (bending vs Euler-Bernoulli theory)
//   - Twist buckling (3D plectoneme loop with optional self-contact)
//   - Single-peg routing (involute wrap, friction, plasticity spring-back)

#include "scenes/SceneHelpers.h"
#include "scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <numbers>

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

    // Right end: kinematic gripper controlling nodes N-1, N-2 and edge N-2 angle.
    const double lEnd = rod.restEdgeLength(n - 2);
    Gripper gripper(n - 1, n - 2, n - 2, lEnd);
    gripper.setSmoothstep(true);

    const double totalTwist = 2.0 * std::numbers::pi * settings.twistTurns;
    const double xStart = settings.length;
    const double xEnd = settings.length * (1.0 - settings.slackFraction);

    // Phase 1 (0 -> 1.2 s): wind up most of the twist at full length.
    // Phase 2 (1.2 -> 3.2 s): finish twisting while bringing the clamp inward to pop into a 3D loop.
    gripper.addWaypoint({0.0, Vec3(xStart, 0, 0), Vec3(-1, 0, 0), 0.0});
    gripper.addWaypoint({1.2, Vec3(xStart, 0, 0), Vec3(-1, 0, 0), 0.7 * totalTwist});
    gripper.addWaypoint({3.2, Vec3(xEnd, 0, 0), Vec3(-1, 0, 0), totalTwist});
    gripper.apply(0.0, bc);

    // With a lot of twist and slack the loop closes on itself and winds up further.
    ContactScene contact;
    contact.stiffness = 2e7;
    contact.selfContact = settings.selfContact;
    contact.selfFriction = settings.selfFriction;

    auto sim = std::make_unique<Simulator>(rod, bc, contact, std::vector<Gripper>{gripper});
    sim->gravity = Vec3::Zero();
    sim->timeStep = 1.0 / 60.0;
    sim->newton.maxIterations = 100;
    sim->newton.tryInertiaShift = true;
    return sim;
}

std::unique_ptr<Simulator> makeSinglePegRouting(const SceneSettings& settings)
{
    const double L = settings.length;
    const double r = settings.material.radius;
    const double R = settings.pegRadius;
    const double zCable = r;

    Rod rod = Rod::straight(Vec3(0, 0, zCable), Vec3(L, 0, zCable), settings.numNodes, settings.material);
    const int n = rod.numNodes();

    // Left end clamped horizontally along +x.
    BoundaryConditions bc(rod.numDofs());
    bc.fixNodePosition(0, rod.position(0));
    bc.fixNodePosition(1, rod.position(1));
    bc.fixEdgeTheta(0, 0.0);
    bc.fixUnusedLastTheta(n);

    // Fixed vertical peg sitting on the harness board z = 0, positioned just above
    // the initial straight cable (+y side) with clean initial clearance.
    ContactScene contact;
    contact.board.enabled = true;
    contact.board.z = 0.0;
    contact.stiffness = 5e6;
    contact.pegFriction = settings.pegFriction;
    contact.boardFriction = settings.boardFriction;

    Peg peg;
    const double xPeg = 0.45 * L;
    const double yPeg = R + r + 0.004;  // 4 mm initial clearance above the cable
    peg.center = Vec3(xPeg, yPeg, 0.025);
    peg.axis = Vec3::UnitZ();
    peg.radius = R;
    peg.halfHeight = 0.025;
    contact.pegs.push_back(peg);

    // Compute the exact circle involute trajectory for wrapping an inextensible cable
    // of length L counter-clockwise around the peg of effective radius rEff = R + r.
    const double rEff = R + r;
    const double D = std::hypot(xPeg, yPeg);
    const double lTangent = std::sqrt(std::max(1e-12, D * D - rEff * rEff));
    const double gamma = std::atan2(yPeg, xPeg);
    const double thetaLine = gamma - std::asin(std::clamp(rEff / D, -1.0, 1.0));
    const double phi0 = thetaLine - 0.5 * std::numbers::pi;

    auto involutePoint = [&](double alpha) -> Vec3
    {
        const double phi = phi0 + alpha;
        const Vec2 normal(std::cos(phi), std::sin(phi));
        const Vec2 tangent(-std::sin(phi), std::cos(phi));
        const double lTail = std::max(0.02 * L, L - lTangent - rEff * alpha);
        const Vec2 pos = Vec2(xPeg, yPeg) + rEff * normal + lTail * tangent;
        return Vec3(pos.x(), pos.y(), zCable);
    };

    // Pinned right-end gripper: starts at the straight tip, gently makes contact at
    // alpha = 0, then sweeps along the involute up to wrapDegrees.
    Gripper gripper(n - 1);
    gripper.addWaypoint({0.0, rod.position(n - 1), Vec3(-1, 0, 0), 0.0});
    gripper.addWaypoint({0.3, involutePoint(0.0), Vec3(-1, 0, 0), 0.0});

    const double maxAlpha = settings.wrapDegrees * std::numbers::pi / 180.0;
    const int numSamples = 48;
    const double tStart = 0.3;
    const double tEnd = 3.3;
    for (int k = 1; k <= numSamples; ++k)
    {
        const double s = static_cast<double>(k) / numSamples;
        const double eased = scene_helpers::smoothstep(s);
        const double t = tStart + s * (tEnd - tStart);
        gripper.addWaypoint({t, involutePoint(eased * maxAlpha), Vec3(-1, 0, 0), 0.0});
    }
    if (settings.releaseAfterWrap)
    {
        // Hold briefly after finishing the wrap so plasticity settles, then release.
        const double tRelease = tEnd + 0.5;
        gripper.addWaypoint({tRelease, involutePoint(maxAlpha), Vec3(-1, 0, 0), 0.0});
        gripper.setReleaseTime(tRelease);
    }
    gripper.apply(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, contact, std::vector<Gripper>{gripper});
    sim->timeStep = 1.0 / 60.0;
    sim->plasticity = scene_helpers::plasticityFor(settings);
    return sim;
}
