#include "Scenes.h"

#include "TautRoute.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace
{

PlasticityParams plasticityFor(const SceneSettings& settings)
{
    PlasticityParams params = makePlasticityPreset(settings.plasticityPreset);
    if (settings.plasticityPreset == PlasticityPreset::SemiPlastic)
        params.yieldCurvature = settings.semiPlasticYield;
    return params;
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
    sim->plasticity = plasticityFor(settings);
    return sim;
}

SceneSettings harnessSettings()
{
    SceneSettings settings;
    settings.material.radius = 2.5e-3;
    settings.material.youngsModulus = 2e7;
    settings.semiPlasticYield = 20.0;  // the pegs bend the cable to 54 1/m; this keeps about half
    return settings;
}

std::unique_ptr<Simulator> makeHarnessBoard(const SceneSettings& settings, const Vec3& boardOffset)
{
    const double r = settings.material.radius;
    const double pegRadius = 0.016;

    // Board coordinates: the cable comes out of the feed guide along +x, through `feed`.
    const auto onBoard = [&](const Vec2& p, double z) -> Vec3 { return boardOffset + Vec3(p.x(), p.y(), z); };

    const std::vector<RoutePost> pegs = {
        {Vec2(0.10, 0.035), pegRadius + r, -1},   // over
        {Vec2(0.20, -0.035), pegRadius + r, +1},  // under
        {Vec2(0.30, 0.035), pegRadius + r, -1},   // over
        {Vec2(0.40, -0.035), pegRadius + r, +1},  // under, leaving along +x
    };
    const Vec2 feed(-0.04, 0.0);
    const Vec2 exit = pegs.back().center - Vec2(0.0, pegs.back().radius);  // where the cable leaves the last peg
    const Vec2 tipEnd = exit + Vec2(0.16, 0.0);

    ContactScene contact;
    contact.board.enabled = true;
    contact.board.z = boardOffset.z();
    contact.stiffness = 0.4 * settings.material.youngsModulus;  // same penetration for any cable
    contact.pegFriction = settings.pegFriction;
    contact.clipFriction = settings.clipFriction;
    contact.boardFriction = settings.boardFriction;
    if (settings.retractFixtures)
        contact.fixtureRetractTime = kHarnessTimeline.retracted;
    for (const RoutePost& post : pegs)
    {
        Peg peg;
        peg.center = onBoard(post.center, 0.015);
        peg.radius = pegRadius;
        peg.halfHeight = 0.015;
        contact.pegs.push_back(peg);
    }

    // The clip stands on the board behind the last peg and opens upwards: its walls take the
    // sideways push of the cable trying to straighten. Its floor is raised by a plate radius.
    UClip clip;
    clip.innerWidth = 2.0 * r + 0.0015;
    clip.wallHeight = 2.0 * r;
    clip.center = onBoard(exit + Vec2(0.105, 0.0), clip.wallRadius);
    contact.clips.push_back(clip);

    // The feed guide is a channel of the same kind, let into the board so that its floor is
    // level with it. It keeps the incoming cable on its axis, so only the free end has to bend
    // towards the pegs. It stays when the other fixtures retract.
    UClip guideChannel = clip;
    guideChannel.center = onBoard(feed - Vec2(clip.halfLength + clip.wallRadius, 0.0), 0.0);
    guideChannel.retracts = false;
    contact.clips.push_back(guideChannel);
    const Vec2 tailEnd = feed - Vec2(2.0 * (clip.halfLength + clip.wallRadius) + 0.008, 0.0);  // right behind it

    const double clipOuterHalfWidth = 0.5 * clip.innerWidth + 2.0 * clip.wallRadius;
    const double zClip = clip.wallRadius + r;  // centerline height of a cable lying in the clip
    const double zHop = 0.024;                 // tip height at which the cable clears the clip walls

    // Before the press the tip waits on the board beside the clip.
    const Vec2 clipEntry = exit + Vec2(0.105 - clip.halfLength, clipOuterHalfWidth);
    const Vec2 tipWait = tipEnd + Vec2(0.0, 0.020);

    // Cable length a route needs: a little more than a tight string for every radian of wrap,
    // because a cable with bending stiffness curves onto and off a peg gradually.
    const auto neededLength = [](const TautRoute& route) { return route.length() + 1e-3 * route.totalTurn(); };
    const double length = (feed - tailEnd).norm() + std::max(neededLength(TautRoute(feed, tipEnd, pegs)),
                                                             neededLength(TautRoute(feed, tipWait, pegs)));
    const int n = static_cast<int>(std::lround(length / 0.0075)) + 1;

    // It starts straight, with the tip just past the feed guide and the rest still behind it.
    const Vec2 tipStart = feed + Vec2(0.03, 0.0);
    const Rod rod =
        Rod::straight(onBoard(tipStart - Vec2(length, 0.0), r), onBoard(tipStart, r), n, settings.material);

    Gripper tip(n - 1, n - 2, n - 2, rod.restEdgeLength(n - 2));
    Gripper tail(0, 1, 0, rod.restEdgeLength(0));

    // Given the tip position and the pegs it has passed, let the tail follow along the feed axis
    // so that just enough cable has come out of the guide. The tip gripper is aligned with the
    // last span so that it does not bend the cable.
    const auto addWaypoints = [&](double time, const Vec2& tipXY, const std::vector<RoutePost>& passed)
    {
        const TautRoute route(feed, tipXY, passed);
        const double tailX = std::min(feed.x() + neededLength(route) - length, tailEnd.x());
        const Vec2 back = -route.tangent(route.length());
        tip.addWaypoint({time, onBoard(tipXY, r), Vec3(back.x(), back.y(), 0.0), 0.0});
        tail.addWaypoint({time, onBoard(Vec2(tailX, 0.0), r), Vec3::UnitX(), 0.0});
    };
    const auto smoothstep = [](double x) { return x * x * (3.0 - 2.0 * x); };

    // Thread the pegs. The tip follows the same slalom as the cable, but further out so that the
    // gripper itself clears the pegs, and then passes beside the clip.
    std::vector<RoutePost> guidePosts = pegs;
    for (RoutePost& post : guidePosts)
        post.radius += 0.008;
    guidePosts.push_back({clipEntry, r + 0.004, -1});
    const TautRoute guide(tipStart, tipWait, guidePosts);

    const int routeSamples = 300;
    for (int i = 0; i <= routeSamples; ++i)
    {
        const double u = static_cast<double>(i) / routeSamples;
        const double s = guide.length() * smoothstep(u);
        std::vector<RoutePost> passed;
        for (size_t k = 0; k < pegs.size(); ++k)
            if (s > guide.contactStart(static_cast<int>(k)))
                passed.push_back(pegs[k]);
        addWaypoints(u * kHarnessTimeline.routed, guide.point(s), passed);
    }

    // Press: lift the tip, move it sideways over the clip wall, push it down. The tail stays
    // where it is for good: it is the fixed end of the finished harness.
    const int pressSamples = 60;
    for (int i = 1; i <= pressSamples; ++i)
    {
        const double u = static_cast<double>(i) / pressSamples;
        const double up = smoothstep(std::min(u / 0.4, 1.0));
        const double across = smoothstep(std::clamp((u - 0.25) / 0.4, 0.0, 1.0));
        const double down = smoothstep(std::clamp((u - 0.6) / 0.4, 0.0, 1.0));
        const double z = r + up * (zHop - r) + down * (zClip - zHop);

        // Rising by dz along an S-shaped curve takes 0.6 dz^2 / span more cable than lying flat,
        // so pull the tip back by that much instead of stretching the cable. The gripper stays
        // level: that lifts the cable over the wall with the least height at the tip, and with
        // little pull on the last peg, where the cable would otherwise climb and get stuck.
        const Vec2 target = tipWait + across * (tipEnd - tipWait);
        const Vec2 back = (exit - target).normalized();
        const Vec2 xy = target + 0.6 * (z - r) * (z - r) / (target - exit).norm() * back;
        const double time = kHarnessTimeline.routed + u * (kHarnessTimeline.pressed - kHarnessTimeline.routed);
        tip.addWaypoint({time, onBoard(xy, z), Vec3(back.x(), back.y(), 0.0), 0.0});
    }
    tip.setReleaseTime(kHarnessTimeline.released);

    BoundaryConditions bc(rod.numDofs());
    tip.apply(0.0, bc);
    tail.apply(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, contact, std::vector<Gripper>{tip, tail});
    sim->plasticity = plasticityFor(settings);
    return sim;
}
