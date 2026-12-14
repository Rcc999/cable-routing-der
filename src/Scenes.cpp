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

std::unique_ptr<Simulator> makeGripperHandover(const SceneSettings& settings, const Vec3& boardOffset)
{
    const double r = settings.material.radius;
    const double pegRadius = 0.016;
    const auto onBoard = [&](const Vec2& p, double z) -> Vec3 { return boardOffset + Vec3(p.x(), p.y(), z); };

    const std::vector<RoutePost> pegs = {
        {Vec2(0.10, 0.035), pegRadius + r, -1},   // over peg 1
        {Vec2(0.20, -0.035), pegRadius + r, +1},  // under peg 2
        {Vec2(0.30, 0.035), pegRadius + r, -1},   // over peg 3
        {Vec2(0.40, -0.035), pegRadius + r, +1},  // under peg 4
    };
    const Vec2 feed(-0.04, 0.0);
    const Vec2 exit = pegs.back().center - Vec2(0.0, pegs.back().radius);
    const Vec2 tipEnd = exit + Vec2(0.16, 0.0);

    ContactScene contact;
    contact.board.enabled = true;
    contact.board.z = boardOffset.z();
    contact.stiffness = 0.4 * settings.material.youngsModulus;
    contact.pegFriction = settings.pegFriction;
    contact.clipFriction = settings.clipFriction;
    contact.boardFriction = settings.boardFriction;
    for (const RoutePost& post : pegs)
    {
        Peg peg;
        peg.center = onBoard(post.center, 0.015);
        peg.radius = pegRadius;
        peg.halfHeight = 0.015;
        contact.pegs.push_back(peg);
    }

    UClip clip;
    clip.innerWidth = 2.0 * r + 0.0015;
    clip.wallHeight = 2.0 * r;
    clip.center = onBoard(exit + Vec2(0.105, 0.0), clip.wallRadius);
    contact.clips.push_back(clip);

    UClip guideChannel = clip;
    guideChannel.center = onBoard(feed - Vec2(clip.halfLength + clip.wallRadius, 0.0), 0.0);
    guideChannel.retracts = false;
    contact.clips.push_back(guideChannel);
    const Vec2 tailEnd = feed - Vec2(2.0 * (clip.halfLength + clip.wallRadius) + 0.008, 0.0);

    const double clipOuterHalfWidth = 0.5 * clip.innerWidth + 2.0 * clip.wallRadius;
    const double zClip = clip.wallRadius + r;
    const double zHop = 0.024;
    const Vec2 clipEntry = exit + Vec2(0.105 - clip.halfLength, clipOuterHalfWidth);
    const Vec2 tipWait = tipEnd + Vec2(0.0, 0.020);

    const auto neededLength = [](const TautRoute& route) { return route.length() + 1e-3 * route.totalTurn(); };
    const double length = (feed - tailEnd).norm() + std::max(neededLength(TautRoute(feed, tipEnd, pegs)),
                                                             neededLength(TautRoute(feed, tipWait, pegs)));
    const int n = static_cast<int>(std::lround(length / 0.0075)) + 1;

    // Gripper A grasps 8 edges (~60 mm) behind the tip so two full-size Franka Panda Hands
    // hold the cable side-by-side during dual hold with clear visible cable between them.
    const int stubEdges = 8;
    const int nodeA = n - 1 - stubEdges;
    const double lEdge = length / (n - 1);
    const double stub = stubEdges * lEdge;
    const double lengthA = length - stub;

    const Vec2 startA = feed + Vec2(0.025, 0.0);
    const Rod rod = Rod::straight(onBoard(startA - Vec2(lengthA, 0.0), r), onBoard(startA + Vec2(stub, 0.0), r), n,
                                  settings.material);

    // grippers()[0] = Gripper A (left Panda), grippers()[1] = Gripper B (right Panda), grippers()[2] = Tail feeder.
    Gripper gripperA(nodeA, nodeA + 1, nodeA, rod.restEdgeLength(nodeA));
    Gripper gripperB(n - 1, n - 2, n - 2, rod.restEdgeLength(n - 2));
    Gripper tail(0, 1, 0, rod.restEdgeLength(0));

    std::vector<RoutePost> guidePosts = pegs;
    for (RoutePost& post : guidePosts)
        post.radius += 0.008;
    guidePosts.push_back({clipEntry, r + 0.004, -1});
    const TautRoute guide(startA, tipWait, guidePosts);

    // Hand-over happens on the ~110 mm straight span between Peg 2 and Peg 3.
    const double sHandoverTip = guide.contactStart(2) - 0.012;
    const double sHandoverA = sHandoverTip - stub;

    const auto smoothstep = [](double x) { return x * x * (3.0 - 2.0 * x); };
    const auto passedPegsAt = [&](double s)
    {
        std::vector<RoutePost> passed;
        for (size_t k = 0; k < pegs.size(); ++k)
            if (s > guide.contactStart(static_cast<int>(k)))
                passed.push_back(pegs[k]);
        return passed;
    };

    // Phase 1 (0 -> handoverStart): Gripper A threads Pegs 1 & 2 to sHandoverA.
    const int phase1Samples = 160;
    double tailXHandover = 0.0;
    for (int i = 0; i <= phase1Samples; ++i)
    {
        const double u = static_cast<double>(i) / phase1Samples;
        const double s = sHandoverA * smoothstep(u);
        const Vec2 pA = guide.point(s);
        const TautRoute routeA(feed, pA, passedPegsAt(s));
        const double tailX = std::min(feed.x() + neededLength(routeA) - lengthA, tailEnd.x());
        tailXHandover = tailX;

        // Blend Gripper A's orientation smoothly from +x at t=0 to guide's forward tangent.
        const double blend = smoothstep(std::min(u / 0.12, 1.0));
        const Vec2 fwd = ((1.0 - blend) * Vec2(1.0, 0.0) + blend * guide.tangent(s)).normalized();
        const double t = u * kHandoverTimeline.handoverStart;
        gripperA.addWaypoint({t, onBoard(pA, r), Vec3(fwd.x(), fwd.y(), 0.0), 0.0});
        tail.addWaypoint({t, onBoard(Vec2(tailX, 0.0), r), Vec3::UnitX(), 0.0});
    }

    // Phase 2 (handoverStart -> releaseA): Gripper A holds steady; Gripper B grasps the protruding tip
    // at graspB, both hold together during [graspB, releaseA], then Gripper A opens and lifts away.
    const Vec2 pAHandover = guide.point(sHandoverA);
    const Vec2 fwdHandover = guide.tangent(sHandoverA);
    const Vec2 pBHandover = pAHandover + stub * fwdHandover;

    gripperA.addWaypoint({kHandoverTimeline.releaseA, onBoard(pAHandover, r),
                          Vec3(fwdHandover.x(), fwdHandover.y(), 0.0), 0.0});
    gripperA.setReleaseTime(kHandoverTimeline.releaseA);

    gripperB.addWaypoint({kHandoverTimeline.graspB, onBoard(pBHandover, r),
                          Vec3(-fwdHandover.x(), -fwdHandover.y(), 0.0), 0.0});
    gripperB.addWaypoint({kHandoverTimeline.releaseA, onBoard(pBHandover, r),
                          Vec3(-fwdHandover.x(), -fwdHandover.y(), 0.0), 0.0});
    gripperB.setGraspTime(kHandoverTimeline.graspB);

    tail.addWaypoint({kHandoverTimeline.releaseA, onBoard(Vec2(tailXHandover, 0.0), r), Vec3::UnitX(), 0.0});

    // Phase 3 (releaseA -> routed): Gripper B leads the tip from sHandoverTip through Pegs 3 & 4 to tipWait.
    const int phase3Samples = 180;
    const TautRoute routeB0(feed, pBHandover, passedPegsAt(sHandoverTip));
    const double tailXRaw0 = std::min(feed.x() + neededLength(routeB0) - length, tailEnd.x());
    const double tailOffset0 = tailXHandover - tailXRaw0;

    for (int i = 1; i <= phase3Samples; ++i)
    {
        const double u = static_cast<double>(i) / phase3Samples;
        const double s = sHandoverTip + (guide.length() - sHandoverTip) * smoothstep(u);
        const Vec2 tipXY = guide.point(s);
        const TautRoute routeB(feed, tipXY, passedPegsAt(s));
        const double fade = 1.0 - smoothstep(std::min(u / 0.15, 1.0));
        const double tailX = std::min(feed.x() + neededLength(routeB) - length + fade * tailOffset0, tailEnd.x());

        const Vec2 routeBack = -routeB.tangent(routeB.length());
        const Vec2 back = ((fade) * (-fwdHandover) + (1.0 - fade) * routeBack).normalized();
        const double t = kHandoverTimeline.releaseA + u * (kHandoverTimeline.routed - kHandoverTimeline.releaseA);
        gripperB.addWaypoint({t, onBoard(tipXY, r), Vec3(back.x(), back.y(), 0.0), 0.0});
        tail.addWaypoint({t, onBoard(Vec2(tailX, 0.0), r), Vec3::UnitX(), 0.0});
    }

    // Phase 4 (routed -> pressed): Gripper B lifts over the clip wall and presses down into the U-clip.
    const int pressSamples = 60;
    for (int i = 1; i <= pressSamples; ++i)
    {
        const double u = static_cast<double>(i) / pressSamples;
        const double up = smoothstep(std::min(u / 0.4, 1.0));
        const double across = smoothstep(std::clamp((u - 0.25) / 0.4, 0.0, 1.0));
        const double down = smoothstep(std::clamp((u - 0.6) / 0.4, 0.0, 1.0));
        const double z = r + up * (zHop - r) + down * (zClip - zHop);

        const Vec2 target = tipWait + across * (tipEnd - tipWait);
        const Vec2 back = (exit - target).normalized();
        const Vec2 xy = target + 0.6 * (z - r) * (z - r) / (target - exit).norm() * back;
        const double t = kHandoverTimeline.routed + u * (kHandoverTimeline.pressed - kHandoverTimeline.routed);
        gripperB.addWaypoint({t, onBoard(xy, z), Vec3(back.x(), back.y(), 0.0), 0.0});
    }
    gripperB.setReleaseTime(kHandoverTimeline.released);

    BoundaryConditions bc(rod.numDofs());
    gripperA.apply(0.0, bc);
    gripperB.apply(0.0, bc);
    tail.apply(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, contact, std::vector<Gripper>{gripperA, gripperB, tail});
    sim->plasticity = plasticityFor(settings);
    sim->newton.tryInertiaShift = true;
    return sim;
}

std::unique_ptr<Simulator> makeFrankaRouting(const SceneSettings& settings, const Vec3& boardOffset)
{
    const double r = settings.material.radius;
    const double pegRadius = 0.016;
    const auto onBoard = [&](const Vec2& p, double z) -> Vec3 { return boardOffset + Vec3(p.x(), p.y(), z); };

    const std::vector<RoutePost> pegs = {
        {Vec2(0.10, 0.035), pegRadius + r, -1},
        {Vec2(0.20, -0.035), pegRadius + r, +1},
        {Vec2(0.30, 0.035), pegRadius + r, -1},
        {Vec2(0.40, -0.035), pegRadius + r, +1},
    };
    const Vec2 feed(-0.04, 0.0);
    const Vec2 exit = pegs.back().center - Vec2(0.0, pegs.back().radius);
    const Vec2 tipEnd = exit + Vec2(0.16, 0.0);

    ContactScene contact;
    contact.board.enabled = true;
    contact.board.z = boardOffset.z();
    contact.stiffness = 0.4 * settings.material.youngsModulus;
    contact.pegFriction = settings.pegFriction;
    contact.clipFriction = settings.clipFriction;
    contact.boardFriction = settings.boardFriction;
    for (const RoutePost& post : pegs)
    {
        Peg peg;
        peg.center = onBoard(post.center, 0.015);
        peg.radius = pegRadius;
        peg.halfHeight = 0.015;
        contact.pegs.push_back(peg);
    }

    UClip clip;
    clip.innerWidth = 2.0 * r + 0.0015;
    clip.wallHeight = 2.0 * r;
    clip.center = onBoard(exit + Vec2(0.105, 0.0), clip.wallRadius);
    contact.clips.push_back(clip);

    UClip guideChannel = clip;
    guideChannel.center = onBoard(feed - Vec2(clip.halfLength + clip.wallRadius, 0.0), 0.0);
    guideChannel.retracts = false;
    contact.clips.push_back(guideChannel);
    const Vec2 tailEnd = feed - Vec2(2.0 * (clip.halfLength + clip.wallRadius) + 0.008, 0.0);

    const double clipOuterHalfWidth = 0.5 * clip.innerWidth + 2.0 * clip.wallRadius;
    const double zClip = clip.wallRadius + r;
    const double zHop = 0.024;
    const Vec2 clipEntry = exit + Vec2(0.105 - clip.halfLength, clipOuterHalfWidth);
    const Vec2 tipWait = tipEnd + Vec2(0.0, 0.020);

    const auto neededLength = [](const TautRoute& route) { return route.length() + 1e-3 * route.totalTurn(); };
    const double length = (feed - tailEnd).norm() + std::max(neededLength(TautRoute(feed, tipEnd, pegs)),
                                                             neededLength(TautRoute(feed, tipWait, pegs)));
    const int n = static_cast<int>(std::lround(length / 0.0075)) + 1;

    const Vec2 tipStart = feed + Vec2(0.03, 0.0);
    const Rod rod =
        Rod::straight(onBoard(tipStart - Vec2(length, 0.0), r), onBoard(tipStart, r), n, settings.material);

    Gripper tip(n - 1, n - 2, n - 2, rod.restEdgeLength(n - 2));
    Gripper tail(0, 1, 0, rod.restEdgeLength(0));

    // Hold the tail stationary while the Franka approaches and grasps the cable tip.
    const double tailStartX = tipStart.x() - length;
    tail.addWaypoint({0.0, onBoard(Vec2(tailStartX, 0.0), r), Vec3::UnitX(), 0.0});
    tip.setGraspTime(kFrankaTimeline.grasp);

    const auto smoothstep = [](double x) { return x * x * (3.0 - 2.0 * x); };
    const auto addWaypoints = [&](double time, const Vec2& tipXY, const std::vector<RoutePost>& passed)
    {
        const TautRoute route(feed, tipXY, passed);
        const double tailX = std::min(feed.x() + neededLength(route) - length, tailEnd.x());
        const Vec2 back = -route.tangent(route.length());
        tip.addWaypoint({time, onBoard(tipXY, r), Vec3(back.x(), back.y(), 0.0), 0.0});
        tail.addWaypoint({time, onBoard(Vec2(tailX, 0.0), r), Vec3::UnitX(), 0.0});
    };

    std::vector<RoutePost> guidePosts = pegs;
    for (RoutePost& post : guidePosts)
        post.radius += 0.008;
    guidePosts.push_back({clipEntry, r + 0.004, -1});
    const TautRoute guide(tipStart, tipWait, guidePosts);

    const int routeSamples = 300;
    const double routeDur = kFrankaTimeline.routed - kFrankaTimeline.grasp;
    for (int i = 0; i <= routeSamples; ++i)
    {
        const double u = static_cast<double>(i) / routeSamples;
        const double s = guide.length() * smoothstep(u);
        std::vector<RoutePost> passed;
        for (size_t k = 0; k < pegs.size(); ++k)
            if (s > guide.contactStart(static_cast<int>(k)))
                passed.push_back(pegs[k]);
        addWaypoints(kFrankaTimeline.grasp + u * routeDur, guide.point(s), passed);
    }

    const int pressSamples = 60;
    const double pressDur = kFrankaTimeline.pressed - kFrankaTimeline.routed;
    for (int i = 1; i <= pressSamples; ++i)
    {
        const double u = static_cast<double>(i) / pressSamples;
        const double up = smoothstep(std::min(u / 0.4, 1.0));
        const double across = smoothstep(std::clamp((u - 0.25) / 0.4, 0.0, 1.0));
        const double down = smoothstep(std::clamp((u - 0.6) / 0.4, 0.0, 1.0));
        const double z = r + up * (zHop - r) + down * (zClip - zHop);

        const Vec2 target = tipWait + across * (tipEnd - tipWait);
        const Vec2 back = (exit - target).normalized();
        const Vec2 xy = target + 0.6 * (z - r) * (z - r) / (target - exit).norm() * back;
        tip.addWaypoint({kFrankaTimeline.routed + u * pressDur, onBoard(xy, z), Vec3(back.x(), back.y(), 0.0), 0.0});
    }
    tip.setReleaseTime(kFrankaTimeline.released);

    BoundaryConditions bc(rod.numDofs());
    tip.apply(0.0, bc);
    tail.apply(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, contact, std::vector<Gripper>{tip, tail});
    sim->plasticity = plasticityFor(settings);
    sim->newton.tryInertiaShift = true;
    return sim;
}

FrankaTarget frankaTargetAt(const Simulator& sim, double time, const Vec3& boardOffset)
{
    const auto smoothstep = [](double x)
    {
        x = std::clamp(x, 0.0, 1.0);
        return x * x * (3.0 - 2.0 * x);
    };

    const Gripper& tip = sim.grippers()[0];
    const GripperWaypoint graspWp = tip.evaluate(kFrankaTimeline.grasp);
    const GripperWaypoint releaseWp = tip.evaluate(kFrankaTimeline.released);

    const Vec3 startHover = boardOffset + Vec3(0.08, 0.06, 0.20);
    const Vec3 endHover = releaseWp.position + Vec3(-0.08, 0.08, 0.19);
    const double maxOpen = 0.018;

    FrankaTarget out;
    if (time < kFrankaTimeline.descend)
    {
        // Swoop smoothly from poised hover down to the cable tip with fingers open.
        const double u = smoothstep(time / kFrankaTimeline.descend);
        const Vec3 mid = graspWp.position + Vec3(0.0, 0.0, 0.09);
        // Quadratic Bezier: startHover -> mid -> graspWp.position (clean vertical final approach!)
        out.tcp.position = (1.0 - u) * (1.0 - u) * startHover + 2.0 * (1.0 - u) * u * mid + u * u * graspWp.position;
        out.tcp.rotation = franka::topDownGraspRotation(graspWp.tangent);
        out.fingerOpen = maxOpen;
    }
    else if (time < kFrankaTimeline.grasp)
    {
        // Hold at the cable tip while closing the Panda Hand fingers smoothly.
        const double u = smoothstep((time - kFrankaTimeline.descend) / (kFrankaTimeline.grasp - kFrankaTimeline.descend));
        out.tcp.position = graspWp.position;
        out.tcp.rotation = franka::topDownGraspRotation(graspWp.tangent);
        out.fingerOpen = (1.0 - u) * maxOpen;
    }
    else if (time < kFrankaTimeline.released)
    {
        // Actively routing the cable through pegs and pressing into the U-clip.
        const GripperWaypoint wp = tip.evaluate(time);
        out.tcp.position = wp.position;
        out.tcp.rotation = franka::topDownGraspRotation(wp.tangent);
        out.fingerOpen = 0.0;
    }
    else
    {
        // Open fingers (0.25 s), then lift cleanly straight up and glide to poised hover.
        const double since = time - kFrankaTimeline.released;
        const double openU = smoothstep(since / 0.25);
        const double liftU = smoothstep((since - 0.22) / 1.05);
        const Vec3 liftMid = releaseWp.position + Vec3(0.0, 0.0, 0.11);
        out.tcp.position =
            (1.0 - liftU) * (1.0 - liftU) * releaseWp.position + 2.0 * (1.0 - liftU) * liftU * liftMid + liftU * liftU * endHover;
        out.tcp.rotation = franka::topDownGraspRotation(releaseWp.tangent);
        out.fingerOpen = openU * maxOpen;
    }
    return out;
}

std::array<franka::Pose, 2> handoverFrankaBases(const Vec3& boardOffset)
{
    const Mat3 faceBoard = Eigen::AngleAxisd(-0.5 * std::numbers::pi, Vec3::UnitZ()).toRotationMatrix();
    franka::Pose leftBase{boardOffset + Vec3(-0.04, 0.46, -0.034), faceBoard};
    franka::Pose rightBase{boardOffset + Vec3(0.54, 0.46, -0.034), faceBoard};
    return {leftBase, rightBase};
}

std::array<FrankaTarget, 2> handoverFrankaTargetsAt(const Simulator& sim, double time, const Vec3& boardOffset)
{
    const auto smoothstep = [](double x)
    {
        x = std::clamp(x, 0.0, 1.0);
        return x * x * (3.0 - 2.0 * x);
    };
    // Tilt the Panda Hand by `leanRad` around its finger-opening axis (local Y) so the bulky wrists
    // lean away from each other in a clean V during the hand-over while fingers stay parallel to the cable.
    const auto leanedGrasp = [](const Vec3& backTangent, double leanRad) -> Mat3
    {
        return franka::topDownGraspRotation(backTangent) *
               Eigen::AngleAxisd(leanRad, Vec3::UnitY()).toRotationMatrix();
    };

    const Gripper& gA = sim.grippers()[0];
    const Gripper& gB = sim.grippers()[1];
    const double maxOpen = 0.020;
    const double leanHandover = 0.42;  // ~24 deg outward wrist lean for crisp dual-arm clearance

    // --- Left Panda (Arm A): routes Pegs 1 & 2, leans left for hand-over, then retracts left-rear ---
    FrankaTarget targetA;
    if (time < kHandoverTimeline.releaseA)
    {
        const GripperWaypoint wp = gA.evaluate(time);
        const double leanA = 0.16 + (leanHandover - 0.16) * smoothstep((time - 1.8) / 1.0);
        targetA.tcp.position = wp.position;
        targetA.tcp.rotation = leanedGrasp(-wp.tangent, +leanA);
        targetA.fingerOpen = 0.0;
    }
    else
    {
        const GripperWaypoint rel = gA.evaluate(kHandoverTimeline.releaseA);
        const double since = time - kHandoverTimeline.releaseA;
        const double openU = smoothstep(since / 0.25);
        const double liftU = smoothstep((since - 0.22) / 1.15);
        const Vec3 mid = rel.position + Vec3(-0.07, 0.04, 0.15);
        const Vec3 homeA = boardOffset + Vec3(-0.04, 0.14, 0.26);
        targetA.tcp.position = (1.0 - liftU) * (1.0 - liftU) * rel.position + 2.0 * (1.0 - liftU) * liftU * mid +
                               liftU * liftU * homeA;
        targetA.tcp.rotation = leanedGrasp(-rel.tangent, +(1.0 - liftU) * leanHandover);
        targetA.fingerOpen = openU * maxOpen;
    }

    // --- Right Panda (Arm B): hovers right-rear, descends leaned right onto tip, routes Pegs 3 & 4 + U-clip ---
    FrankaTarget targetB;
    const GripperWaypoint graspWp = gB.evaluate(kHandoverTimeline.graspB);
    const Vec3 homeB = boardOffset + Vec3(0.48, 0.14, 0.26);
    const double approachStart = kHandoverTimeline.graspB - 1.15;
    const double closeStart = kHandoverTimeline.graspB - 0.22;

    if (time < approachStart)
    {
        targetB.tcp.position = homeB;
        targetB.tcp.rotation = leanedGrasp(graspWp.tangent, -leanHandover);
        targetB.fingerOpen = maxOpen;
    }
    else if (time < closeStart)
    {
        const double u = smoothstep((time - approachStart) / (closeStart - approachStart));
        const Vec3 mid = graspWp.position + Vec3(0.06, 0.03, 0.13);
        targetB.tcp.position =
            (1.0 - u) * (1.0 - u) * homeB + 2.0 * (1.0 - u) * u * mid + u * u * graspWp.position;
        targetB.tcp.rotation = leanedGrasp(graspWp.tangent, -leanHandover);
        targetB.fingerOpen = maxOpen;
    }
    else if (time < kHandoverTimeline.graspB)
    {
        const double u = smoothstep((time - closeStart) / (kHandoverTimeline.graspB - closeStart));
        targetB.tcp.position = graspWp.position;
        targetB.tcp.rotation = leanedGrasp(graspWp.tangent, -leanHandover);
        targetB.fingerOpen = (1.0 - u) * maxOpen;
    }
    else if (time < kHandoverTimeline.released)
    {
        const GripperWaypoint wp = gB.evaluate(time);
        // Smoothly straighten wrist from -24 deg back to vertical after Arm A releases.
        const double straighten = smoothstep((time - kHandoverTimeline.releaseA) / 1.2);
        targetB.tcp.position = wp.position;
        targetB.tcp.rotation = leanedGrasp(wp.tangent, -(1.0 - straighten) * leanHandover);
        targetB.fingerOpen = 0.0;
    }
    else
    {
        const GripperWaypoint rel = gB.evaluate(kHandoverTimeline.released);
        const double since = time - kHandoverTimeline.released;
        const double openU = smoothstep(since / 0.25);
        const double liftU = smoothstep((since - 0.22) / 1.05);
        const Vec3 mid = rel.position + Vec3(0.0, 0.04, 0.12);
        targetB.tcp.position =
            (1.0 - liftU) * (1.0 - liftU) * rel.position + 2.0 * (1.0 - liftU) * liftU * mid + liftU * liftU * homeB;
        targetB.tcp.rotation = franka::topDownGraspRotation(rel.tangent);
        targetB.fingerOpen = openU * maxOpen;
    }

    return {targetA, targetB};
}

namespace
{

// Nodes spaced evenly along a polyline, about `spacing` apart.
MatX3 resampleEvenly(const std::vector<Vec3>& points, double spacing)
{
    std::vector<double> arc(points.size(), 0.0);
    for (size_t i = 1; i < points.size(); ++i)
        arc[i] = arc[i - 1] + (points[i] - points[i - 1]).norm();

    const int numEdges = static_cast<int>(std::lround(arc.back() / spacing));
    MatX3 nodes(numEdges + 1, 3);
    size_t k = 0;
    for (int i = 0; i <= numEdges; ++i)
    {
        const double s = arc.back() * i / numEdges;
        while (k + 2 < points.size() && arc[k + 1] < s)
            ++k;
        const double w = (s - arc[k]) / (arc[k + 1] - arc[k]);
        nodes.row(i) = ((1.0 - w) * points[k] + w * points[k + 1]).transpose();
    }
    return nodes;
}

}  // namespace

std::unique_ptr<Simulator> makeOverhandKnot(const SceneSettings& settings)
{
    const double r = settings.material.radius;
    const double spacing = 3.0 * r;       // node spacing, fine enough for the tight loop
    const double loopRadius = 0.028;      // of the loose knot [m]
    const double braidLength = 0.040;     // x-range over which the two strands wind around each other [m]
    const double halfSpan = 0.11;         // x of the grippers at the start [m]
    const double halfSpanPulled = 0.175;  // and at the end [m]

    // An elastic overhand knot is a circular loop in the xz-plane closed by a braid: where the
    // incoming strand A and the outgoing strand B run side by side, they wind around each other by
    // three half-turns (a single one would be a plain curl that opens when pulled). On the left A
    // is the straight tail and B belongs to the loop; on the right it is the other way round.
    const double half = 0.5 * braidLength;
    const double gap = 1.5 * r;  // half the distance of the strands in the middle of the braid
    const auto braid = [&](double x, double phase)
    {
        const double u = x / braidLength + 0.5;
        const double turns = u * u * (3.0 - 2.0 * u);  // starts and ends smoothly
        const double psi = phase + (3.0 * turns - 0.5) * std::numbers::pi;
        const double halfRise = 0.5 * (loopRadius - std::sqrt(loopRadius * loopRadius - x * x));
        const double offset = gap + halfRise;
        return Vec3(x, offset * std::cos(psi), halfRise + offset * std::sin(psi));
    };

    std::vector<Vec3> points;
    const int samples = 400;
    points.push_back(Vec3(-halfSpan, 0.0, -gap));
    for (int i = 0; i <= samples; ++i)
        points.push_back(braid(braidLength * i / samples - half, 0.0));  // strand A
    const double open = std::asin(half / loopRadius);
    for (int i = 1; i < samples; ++i)
    {
        const double phi = open + (2.0 * std::numbers::pi - 2.0 * open) * i / samples;
        points.push_back(Vec3(loopRadius * std::sin(phi), 0.0, gap + loopRadius * (1.0 - std::cos(phi))));
    }
    for (int i = 0; i <= samples; ++i)
        points.push_back(braid(braidLength * i / samples - half, std::numbers::pi));  // strand B
    points.push_back(Vec3(halfSpan, 0.0, -gap));

    const Rod rod(resampleEvenly(points, spacing), settings.material);
    const int n = rod.numNodes();

    ContactScene contact;
    contact.stiffness = 2e7;
    contact.selfContact = settings.selfContact;
    contact.selfFriction = settings.selfFriction;

    // Pull both ends outwards. The right gripper leaves its edge free to spin, so that no twist
    // builds up.
    Gripper left(0, 1, 0, rod.restEdgeLength(0));
    Gripper right(n - 1, n - 2, -1, rod.restEdgeLength(n - 2));
    BoundaryConditions bc(rod.numDofs());
    for (Gripper* g : {&left, &right})
    {
        const double side = (g == &left) ? -1.0 : 1.0;
        const Vec3 inward(-side, 0.0, 0.0);
        g->setSmoothstep(true);
        g->addWaypoint({0.0, Vec3(side * halfSpan, 0.0, -gap), inward, 0.0});
        g->addWaypoint({0.5, Vec3(side * halfSpan, 0.0, -gap), inward, 0.0});
        g->addWaypoint({kKnotPullEnd, Vec3(side * halfSpanPulled, 0.0, -gap), inward, 0.0});
        g->apply(0.0, bc);
    }

    auto sim = std::make_unique<Simulator>(rod, bc, contact, std::vector<Gripper>{left, right});
    sim->gravity = Vec3::Zero();
    sim->newton.maxIterations = 100;
    sim->newton.tryInertiaShift = true;
    return sim;
}

SceneSettings ringClipSettings()
{
    SceneSettings settings;
    settings.material.youngsModulus = 2e6;
    return settings;
}

std::unique_ptr<Simulator> makeRingClip(const SceneSettings& settings)
{
    const double r = settings.material.radius;
    const double spacing = 0.002;     // less than the contact radius of the wire [m]
    const double leftLength = 0.28;   // hanging left of the ring at the start [m]
    const double rightLength = 0.08;  // hanging right of it [m]
    // Pulled through before the release: leaves the left side 1.5 times as long as the right one.
    const double pull = leftLength - 0.6 * (leftLength + rightLength);

    // The cable rests on the lowest point of the wire, which is put at the origin.
    ContactScene contact;
    contact.stiffness = 2e7;
    contact.ringFriction = settings.ringFriction;
    contact.frictionEpsV = 1e-4;  // the cable should hold still after the release, not creep
    RingClip ring;
    ring.center = Vec3(0.0, 0.0, ring.ringRadius);
    contact.rings.push_back(ring);

    // Start as an arch over the wire with both sides hanging straight down.
    const double archRadius = 0.012;
    const double top = ring.wireRadius + r;
    const double halfArch = 0.5 * std::numbers::pi * archRadius;
    std::vector<Vec3> points = {Vec3(-archRadius, 0.0, top - archRadius - (leftLength - halfArch))};
    for (int i = 0; i <= 100; ++i)
    {
        const double phi = std::numbers::pi * (1.0 - i / 100.0);
        points.push_back(Vec3(archRadius * std::cos(phi), 0.0, top - archRadius + archRadius * std::sin(phi)));
    }
    points.push_back(Vec3(archRadius, 0.0, top - archRadius - (rightLength - halfArch)));
    const Rod rod(resampleEvenly(points, spacing), settings.material);
    const int n = rod.numNodes();

    Gripper gripper(n - 1);
    gripper.setSmoothstep(true);
    const Vec3 start = rod.position(n - 1);
    gripper.addWaypoint({0.0, start, Vec3::UnitZ(), 0.0});
    gripper.addWaypoint({0.5, start, Vec3::UnitZ(), 0.0});
    gripper.addWaypoint({2.0, start - Vec3(0.0, 0.0, pull), Vec3::UnitZ(), 0.0});
    gripper.setReleaseTime(kRingReleaseTime);

    BoundaryConditions bc(rod.numDofs());
    gripper.apply(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, contact, std::vector<Gripper>{gripper});
    sim->newton.maxIterations = 100;
    return sim;
}
