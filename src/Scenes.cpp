#include "Scenes.h"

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

    auto sim = std::make_unique<Simulator>(rod, bc, ContactScene{}, std::vector<Gripper>{gripper});
    sim->gravity = Vec3::Zero();
    sim->timeStep = 1.0 / 60.0;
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
        // Smoothstep timing so gripper accelerates and decelerates gently.
        const double eased = s * s * (3.0 - 2.0 * s);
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
    sim->plasticity = makePlasticityPreset(settings.plasticityPreset);
    return sim;
}

std::unique_ptr<Simulator> makeHarnessBoard(const SceneSettings& settings, const Vec3& boardOffset)
{
    const double L = 0.56;
    const int numNodes = 57;
    const double r = settings.material.radius;
    const double R = 0.016;
    const double rEff = R + r;
    const double zCable = r;

    Rod rod = Rod::straight(boardOffset + Vec3(0.0, 0.0, zCable), boardOffset + Vec3(L, 0.0, zCable), numNodes,
                            settings.material);
    const int n = rod.numNodes();

    // Left end clamped horizontally along +x.
    BoundaryConditions bc(rod.numDofs());
    bc.fixNodePosition(0, rod.position(0));
    bc.fixNodePosition(1, rod.position(1));
    bc.fixEdgeTheta(0, 0.0);
    bc.fixUnusedLastTheta(n);

    ContactScene contact;
    contact.board.enabled = true;
    contact.board.z = boardOffset.z();
    contact.stiffness = 8e6;
    contact.pegFriction = settings.pegFriction;
    contact.clipFriction = settings.clipFriction;
    contact.boardFriction = settings.boardFriction;

    // 4 vertical pegs arranged in a convex CCW harness route.
    const std::vector<Vec2> pegCenters = {
        Vec2(0.110, 0.022),
        Vec2(0.205, 0.070),
        Vec2(0.225, 0.165),
        Vec2(0.165, 0.240),
    };
    for (const Vec2& c : pegCenters)
    {
        Peg peg;
        peg.center = boardOffset + Vec3(c.x(), c.y(), 0.025);
        peg.axis = Vec3::UnitZ();
        peg.radius = R;
        peg.halfHeight = 0.025;
        contact.pegs.push_back(peg);
    }

    // Compute exact CCW convex-hull involute parameters across all 4 pegs.
    const size_t numPegs = pegCenters.size();
    std::vector<double> phiIn(numPegs, 0.0);
    std::vector<double> phiOut(numPegs, 0.0);
    std::vector<double> sStart(numPegs, 0.0);  // arc length consumed up to peg entry

    const double D0 = pegCenters[0].norm();
    const double l0 = std::sqrt(std::max(1e-12, D0 * D0 - rEff * rEff));
    const double gamma0 = std::atan2(pegCenters[0].y(), pegCenters[0].x());
    phiIn[0] = gamma0 - std::asin(std::clamp(rEff / D0, -1.0, 1.0)) - 0.5 * std::numbers::pi;
    sStart[0] = l0;

    for (size_t k = 0; k + 1 < numPegs; ++k)
    {
        const Vec2 diff = pegCenters[k + 1] - pegCenters[k];
        const double dist = diff.norm();
        double phi = std::atan2(diff.y(), diff.x()) - 0.5 * std::numbers::pi;
        while (phi < phiIn[k])
            phi += 2.0 * std::numbers::pi;
        phiOut[k] = phi;
        phiIn[k + 1] = phi;
        sStart[k + 1] = sStart[k] + rEff * (phiOut[k] - phiIn[k]) + dist;
    }

    // Final exit tangent direction: 190 deg, wrapping cleanly around all 4 pegs.
    const double finalTangentDeg = 190.0;
    double phiFinal = finalTangentDeg * std::numbers::pi / 180.0 - 0.5 * std::numbers::pi;
    while (phiFinal < phiIn.back())
        phiFinal += 2.0 * std::numbers::pi;
    phiOut.back() = phiFinal;

    auto evalInvolute = [&](double phi, Vec2& tangentOut) -> Vec2
    {
        size_t k = 0;
        while (k + 1 < numPegs && phi > phiOut[k])
            ++k;
        const double sUsed = sStart[k] + rEff * (phi - phiIn[k]);
        const double lTail = std::max(0.02, L - sUsed);
        const Vec2 normal(std::cos(phi), std::sin(phi));
        tangentOut = Vec2(-std::sin(phi), std::cos(phi));
        return pegCenters[k] + rEff * normal + lTail * tangentOut;
    };

    // Place U-clip along the final exit span, 2.8 cm upstream of the gripper tip so the
    // clamped gripper guides the cable cleanly down into the U-channel.
    Vec2 exitTan;
    const Vec2 tipFinalXY = evalInvolute(phiFinal, exitTan);
    const Vec2 clipXY = tipFinalXY - 0.028 * exitTan;

    UClip clip;
    clip.center = boardOffset + Vec3(clipXY.x(), clipXY.y(), 0.0);
    clip.forward = Vec3(exitTan.x(), exitTan.y(), 0.0).normalized();
    clip.openDir = Vec3::UnitZ();
    clip.halfLength = 0.012;
    clip.innerWidth = 4.2 * r;
    clip.height = 0.014;
    clip.wallRadius = 0.002;
    contact.clips.push_back(clip);

    // Scripted gripper controls the tip node (n-1) and adjacent node (n-2) for clean alignment
    // into the U-clip, then releases at kHarnessBoardReleaseTime.
    const double lEnd = rod.restEdgeLength(n - 2);
    Gripper gripper(n - 1, n - 2, n - 2, lEnd);

    const double zLift = 0.022;   // safely clears the 14 mm U-clip walls
    const double zPress = 2.0 * r;

    // Phase 0 (0.0 -> 0.25 s): bring tip gently onto the involute start at Peg 0.
    Vec2 tan0;
    const Vec2 p0XY = evalInvolute(phiIn[0], tan0);
    gripper.addWaypoint({0.0, rod.position(n - 1), Vec3(-1, 0, 0), 0.0});
    gripper.addWaypoint({0.25, boardOffset + Vec3(p0XY.x(), p0XY.y(), zCable), Vec3(-tan0.x(), -tan0.y(), 0.0), 0.0});

    // Phase 1 (0.25 -> 3.60 s): sweep smoothly around all 4 pegs along the exact involute,
    // lifting smoothly to zLift during the final third so the tail clears the U-clip walls.
    const double tSweepStart = 0.25;
    const double tSweepEnd = 3.60;
    const int numSamples = 72;
    for (int i = 1; i <= numSamples; ++i)
    {
        const double u = static_cast<double>(i) / numSamples;
        const double eased = u * u * (3.0 - 2.0 * u);
        const double phi = phiIn[0] + eased * (phiFinal - phiIn[0]);
        Vec2 tan;
        const Vec2 xy = evalInvolute(phi, tan);

        // Smooth lift over u in [0.65, 0.92] so cable clears U-clip walls cleanly.
        double liftS = std::clamp((u - 0.65) / 0.27, 0.0, 1.0);
        liftS = liftS * liftS * (3.0 - 2.0 * liftS);
        const double z = zCable + liftS * (zLift - zCable);

        const double t = tSweepStart + u * (tSweepEnd - tSweepStart);
        gripper.addWaypoint({t, boardOffset + Vec3(xy.x(), xy.y(), z), Vec3(-tan.x(), -tan.y(), 0.0), 0.0});
    }

    // Phase 2 (3.60 -> 4.20 s): press the tail straight down into the U-clip channel.
    const int pressSamples = 12;
    for (int i = 1; i <= pressSamples; ++i)
    {
        const double u = static_cast<double>(i) / pressSamples;
        const double eased = u * u * (3.0 - 2.0 * u);
        const double z = zLift + eased * (zPress - zLift);
        const double t = tSweepEnd + u * (kHarnessBoardPressDoneTime - tSweepEnd);
        gripper.addWaypoint(
            {t, boardOffset + Vec3(tipFinalXY.x(), tipFinalXY.y(), z), Vec3(-exitTan.x(), -exitTan.y(), 0.0), 0.0});
    }

    // Phase 3 (4.20 -> 4.80 s): hold inside the U-clip so plasticity relaxes, then release.
    gripper.addWaypoint({kHarnessBoardReleaseTime, boardOffset + Vec3(tipFinalXY.x(), tipFinalXY.y(), zPress),
                         Vec3(-exitTan.x(), -exitTan.y(), 0.0), 0.0});
    gripper.setReleaseTime(kHarnessBoardReleaseTime);
    gripper.apply(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, contact, std::vector<Gripper>{gripper});
    sim->timeStep = 1.0 / 60.0;
    sim->newton.maxIterations = 80;
    sim->plasticity = makePlasticityPreset(settings.plasticityPreset);
    return sim;
}
