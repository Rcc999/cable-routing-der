// Harness-board and robotics manipulation scenes:
//   - 4-peg + U-clip harness board (elastic, semi-plastic, plastic comparison)
//   - Dual-Franka Emika Panda mid-route cable hand-over
//   - Single 7-DOF Franka Emika Panda pick-and-route

#include "scenes/SceneHelpers.h"
#include "scenes/Scenes.h"
#include "scenes/TautRoute.h"

#include <algorithm>
#include <cmath>
#include <numbers>

using scene_helpers::plasticityFor;
using scene_helpers::smoothstep;

SceneSettings harnessSettings()
{
    SceneSettings settings;
    settings.material.radius = 2.5e-3;
    settings.material.youngsModulus = 2e7;
    settings.semiPlasticYield = 20.0;  // the pegs bend the cable to 54 1/m; this keeps about half
    return settings;
}

namespace
{

// Cable length a route needs: a little more than a tight string for every radian of wrap,
// because a cable with bending stiffness curves onto and off a peg gradually.
double neededLength(const TautRoute& route)
{
    return route.length() + 1e-3 * route.totalTurn();
}

// Quadratic Bezier curve from p0 through control point p1 to p2.
Vec3 quadBezier(const Vec3& p0, const Vec3& p1, const Vec3& p2, double u)
{
    const double v = 1.0 - u;
    return v * v * p0 + 2.0 * v * u * p1 + u * u * p2;
}

// The board that the harness, hand-over and Franka scenes share: a feed guide, four pegs in a
// slalom and a U-clip, plus the points the grippers pass on it.
// Board coordinates: the cable comes out of the feed guide along +x, through `feed`.
struct HarnessLayout
{
    HarnessLayout(const SceneSettings& settings, const Vec3& boardOffset);

    Vec3 onBoard(const Vec2& p, double z) const { return offset + Vec3(p.x(), p.y(), z); }

    // Path of a gripper from `start` to `tipWait`: the same slalom as the cable, but further out
    // so that the gripper itself clears the pegs, and then past the clip on its side.
    TautRoute gripperPath(const Vec2& start) const;

    // Pegs that a gripper has passed after following `path` for the arc length s.
    std::vector<RoutePost> passedPegs(const TautRoute& path, double s) const;

    // Where the tail has to be so that just enough cable has come out of the guide for `route`,
    // with `cableLength` between the tail and the end of the route.
    double tailX(const TautRoute& route, double cableLength) const
    {
        return std::min(feed.x() + neededLength(route) - cableLength, tailEnd.x());
    }

    Vec3 offset;
    double r;  // cable radius
    ContactScene contact;

    std::vector<RoutePost> pegs;
    Vec2 feed = Vec2(-0.04, 0.0);
    Vec2 exit;       // where the cable leaves the last peg
    Vec2 tipEnd;     // tip of the finished harness
    Vec2 tipWait;    // before the press the tip waits here, on the board beside the clip
    Vec2 tailEnd;    // right behind the feed guide
    Vec2 clipEntry;  // outer corner of the clip, which the gripper has to pass
    double zClip;    // centerline height of a cable lying in the clip

    double length;  // of the cable
    int numNodes;
};

HarnessLayout::HarnessLayout(const SceneSettings& settings, const Vec3& boardOffset)
    : offset(boardOffset), r(settings.material.radius)
{
    const double pegRadius = 0.016;
    pegs = {
        {Vec2(0.10, 0.035), pegRadius + r, -1},   // over
        {Vec2(0.20, -0.035), pegRadius + r, +1},  // under
        {Vec2(0.30, 0.035), pegRadius + r, -1},   // over
        {Vec2(0.40, -0.035), pegRadius + r, +1},  // under, leaving along +x
    };
    exit = pegs.back().center - Vec2(0.0, pegs.back().radius);
    tipEnd = exit + Vec2(0.16, 0.0);
    tipWait = tipEnd + Vec2(0.0, 0.020);

    contact.board.enabled = true;
    contact.board.z = offset.z();
    contact.stiffness = 0.4 * settings.material.youngsModulus;  // same penetration for any cable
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

    // The clip stands on the board behind the last peg and opens upwards: its walls take the
    // sideways push of the cable trying to straighten. Its floor is raised by a plate radius.
    UClip clip;
    clip.innerWidth = 2.0 * r + 0.0015;
    clip.wallHeight = 2.0 * r;
    clip.center = onBoard(exit + Vec2(0.105, 0.0), clip.wallRadius);
    contact.clips.push_back(clip);
    zClip = clip.wallRadius + r;
    clipEntry = exit + Vec2(0.105 - clip.halfLength, 0.5 * clip.innerWidth + 2.0 * clip.wallRadius);

    // The feed guide is a channel of the same kind, let into the board so that its floor is
    // level with it. It keeps the incoming cable on its axis, so only the free end has to bend
    // towards the pegs. It stays when the other fixtures retract.
    UClip guideChannel = clip;
    guideChannel.center = onBoard(feed - Vec2(clip.halfLength + clip.wallRadius, 0.0), 0.0);
    guideChannel.retracts = false;
    contact.clips.push_back(guideChannel);
    tailEnd = feed - Vec2(2.0 * (clip.halfLength + clip.wallRadius) + 0.008, 0.0);

    length = (feed - tailEnd).norm() + std::max(neededLength(TautRoute(feed, tipEnd, pegs)),
                                                neededLength(TautRoute(feed, tipWait, pegs)));
    numNodes = static_cast<int>(std::lround(length / 0.0075)) + 1;
}

TautRoute HarnessLayout::gripperPath(const Vec2& start) const
{
    std::vector<RoutePost> posts = pegs;
    for (RoutePost& post : posts)
        post.radius += 0.008;
    posts.push_back({clipEntry, r + 0.004, -1});
    return TautRoute(start, tipWait, posts);
}

std::vector<RoutePost> HarnessLayout::passedPegs(const TautRoute& path, double s) const
{
    std::vector<RoutePost> passed;
    for (size_t k = 0; k < pegs.size(); ++k)
        if (s > path.contactStart(static_cast<int>(k)))
            passed.push_back(pegs[k]);
    return passed;
}

// Thread the tip through the pegs from tipStart to beside the clip, between two times. The tail
// follows along the feed axis. The tip gripper is aligned with the last span of the cable so
// that it does not bend it.
void addThreading(const HarnessLayout& board, const Vec2& tipStart, double startTime, double endTime, Gripper& tip,
                  Gripper& tail)
{
    const TautRoute path = board.gripperPath(tipStart);
    const int samples = 300;
    for (int i = 0; i <= samples; ++i)
    {
        const double u = static_cast<double>(i) / samples;
        const double s = path.length() * smoothstep(u);
        const double time = startTime + u * (endTime - startTime);
        const Vec2 tipXY = path.point(s);
        const TautRoute route(board.feed, tipXY, board.passedPegs(path, s));
        const Vec2 back = -route.tangent(route.length());
        tip.addWaypoint({time, board.onBoard(tipXY, board.r), Vec3(back.x(), back.y(), 0.0), 0.0});
        tail.addWaypoint(
            {time, board.onBoard(Vec2(board.tailX(route, board.length), 0.0), board.r), Vec3::UnitX(), 0.0});
    }
}

// Press the cable into the clip between two times: lift the tip, move it sideways over the clip
// wall, push it down. The tail stays where it is for good: it is the fixed end of the finished
// harness.
void addPress(const HarnessLayout& board, double startTime, double endTime, Gripper& tip)
{
    const double zHop = 0.024;  // tip height at which the cable clears the clip walls
    const int samples = 60;
    for (int i = 1; i <= samples; ++i)
    {
        const double u = static_cast<double>(i) / samples;
        const double up = smoothstep(u / 0.4);
        const double across = smoothstep((u - 0.25) / 0.4);
        const double down = smoothstep((u - 0.6) / 0.4);
        const double z = board.r + up * (zHop - board.r) + down * (board.zClip - zHop);

        // Rising by dz along an S-shaped curve takes 0.6 dz^2 / span more cable than lying flat,
        // so pull the tip back by that much instead of stretching the cable. The gripper stays
        // level: that lifts the cable over the wall with the least height at the tip, and with
        // little pull on the last peg, where the cable would otherwise climb and get stuck.
        const Vec2 target = board.tipWait + across * (board.tipEnd - board.tipWait);
        const Vec2 back = (board.exit - target).normalized();
        const Vec2 xy = target + 0.6 * (z - board.r) * (z - board.r) / (target - board.exit).norm() * back;
        const double time = startTime + u * (endTime - startTime);
        tip.addWaypoint({time, board.onBoard(xy, z), Vec3(back.x(), back.y(), 0.0), 0.0});
    }
}

// A straight cable lying on the board along the feed axis.
Rod straightHarnessCable(const HarnessLayout& board, double tailX, double tipX, const Material& material)
{
    return Rod::straight(board.onBoard(Vec2(tailX, 0.0), board.r), board.onBoard(Vec2(tipX, 0.0), board.r),
                         board.numNodes, material);
}

}  // namespace

std::unique_ptr<Simulator> makeHarnessBoard(const SceneSettings& settings, const Vec3& boardOffset)
{
    HarnessLayout board(settings, boardOffset);
    if (settings.retractFixtures)
        board.contact.fixtureRetractTime = kHarnessTimeline.retracted;

    // It starts straight, with the tip just past the feed guide and the rest still behind it.
    const Vec2 tipStart = board.feed + Vec2(0.03, 0.0);
    const Rod rod = straightHarnessCable(board, tipStart.x() - board.length, tipStart.x(), settings.material);
    const int n = rod.numNodes();

    Gripper tip(n - 1, n - 2, n - 2, rod.restEdgeLength(n - 2));
    Gripper tail(0, 1, 0, rod.restEdgeLength(0));
    addThreading(board, tipStart, 0.0, kHarnessTimeline.routed, tip, tail);
    addPress(board, kHarnessTimeline.routed, kHarnessTimeline.pressed, tip);
    tip.setReleaseTime(kHarnessTimeline.released);

    BoundaryConditions bc(rod.numDofs());
    tip.apply(0.0, bc);
    tail.apply(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, board.contact, std::vector<Gripper>{tip, tail});
    sim->plasticity = plasticityFor(settings);
    return sim;
}

std::unique_ptr<Simulator> makeGripperHandover(const SceneSettings& settings, const Vec3& boardOffset)
{
    const HarnessLayout board(settings, boardOffset);
    const double r = board.r;

    // Gripper A grasps 8 edges (~60 mm) behind the tip so two full-size Franka Panda Hands
    // hold the cable side-by-side during dual hold with clear visible cable between them.
    const int stubEdges = 8;
    const double stub = stubEdges * (board.length / (board.numNodes - 1));
    const double lengthA = board.length - stub;

    const Vec2 startA = board.feed + Vec2(0.025, 0.0);
    const Rod rod = straightHarnessCable(board, startA.x() - lengthA, startA.x() + stub, settings.material);
    const int n = rod.numNodes();
    const int nodeA = n - 1 - stubEdges;

    // grippers()[0] = Gripper A (left Panda), grippers()[1] = Gripper B (right Panda), grippers()[2] = Tail feeder.
    Gripper gripperA(nodeA, nodeA + 1, nodeA, rod.restEdgeLength(nodeA));
    Gripper gripperB(n - 1, n - 2, n - 2, rod.restEdgeLength(n - 2));
    Gripper tail(0, 1, 0, rod.restEdgeLength(0));

    // Hand-over happens on the ~110 mm straight span between Peg 2 and Peg 3.
    const TautRoute path = board.gripperPath(startA);
    const double sHandoverTip = path.contactStart(2) - 0.012;
    const double sHandoverA = sHandoverTip - stub;

    // Phase 1 (0 -> handoverStart): Gripper A threads Pegs 1 & 2 to sHandoverA.
    const int phase1Samples = 160;
    double tailXHandover = 0.0;
    for (int i = 0; i <= phase1Samples; ++i)
    {
        const double u = static_cast<double>(i) / phase1Samples;
        const double s = sHandoverA * smoothstep(u);
        const Vec2 pA = path.point(s);
        const TautRoute routeA(board.feed, pA, board.passedPegs(path, s));
        const double tailX = board.tailX(routeA, lengthA);
        tailXHandover = tailX;

        // Blend Gripper A's orientation smoothly from +x at t=0 to the path's forward tangent.
        const double blend = smoothstep(u / 0.12);
        const Vec2 fwd = ((1.0 - blend) * Vec2(1.0, 0.0) + blend * path.tangent(s)).normalized();
        const double t = u * kHandoverTimeline.handoverStart;
        gripperA.addWaypoint({t, board.onBoard(pA, r), Vec3(fwd.x(), fwd.y(), 0.0), 0.0});
        tail.addWaypoint({t, board.onBoard(Vec2(tailX, 0.0), r), Vec3::UnitX(), 0.0});
    }

    // Phase 2 (handoverStart -> releaseA): Gripper A holds steady; Gripper B grasps the protruding tip
    // at graspB, both hold together during [graspB, releaseA], then Gripper A opens and lifts away.
    const Vec2 pAHandover = path.point(sHandoverA);
    const Vec2 fwdHandover = path.tangent(sHandoverA);
    const Vec2 pBHandover = pAHandover + stub * fwdHandover;

    gripperA.addWaypoint({kHandoverTimeline.releaseA, board.onBoard(pAHandover, r),
                          Vec3(fwdHandover.x(), fwdHandover.y(), 0.0), 0.0});
    gripperA.setReleaseTime(kHandoverTimeline.releaseA);

    gripperB.addWaypoint({kHandoverTimeline.graspB, board.onBoard(pBHandover, r),
                          Vec3(-fwdHandover.x(), -fwdHandover.y(), 0.0), 0.0});
    gripperB.addWaypoint({kHandoverTimeline.releaseA, board.onBoard(pBHandover, r),
                          Vec3(-fwdHandover.x(), -fwdHandover.y(), 0.0), 0.0});
    gripperB.setGraspTime(kHandoverTimeline.graspB);

    tail.addWaypoint({kHandoverTimeline.releaseA, board.onBoard(Vec2(tailXHandover, 0.0), r), Vec3::UnitX(), 0.0});

    // Phase 3 (releaseA -> routed): Gripper B leads the tip from sHandoverTip through Pegs 3 & 4 to tipWait.
    const int phase3Samples = 180;
    const TautRoute routeB0(board.feed, pBHandover, board.passedPegs(path, sHandoverTip));
    const double tailXRaw0 = board.tailX(routeB0, board.length);
    const double tailOffset0 = tailXHandover - tailXRaw0;

    for (int i = 1; i <= phase3Samples; ++i)
    {
        const double u = static_cast<double>(i) / phase3Samples;
        const double s = sHandoverTip + (path.length() - sHandoverTip) * smoothstep(u);
        const Vec2 tipXY = path.point(s);
        const TautRoute routeB(board.feed, tipXY, board.passedPegs(path, s));
        const double fade = 1.0 - smoothstep(u / 0.15);
        const double tailX = std::min(board.feed.x() + neededLength(routeB) - board.length + fade * tailOffset0,
                                      board.tailEnd.x());

        const Vec2 routeBack = -routeB.tangent(routeB.length());
        const Vec2 back = (fade * (-fwdHandover) + (1.0 - fade) * routeBack).normalized();
        const double t = kHandoverTimeline.releaseA + u * (kHandoverTimeline.routed - kHandoverTimeline.releaseA);
        gripperB.addWaypoint({t, board.onBoard(tipXY, r), Vec3(back.x(), back.y(), 0.0), 0.0});
        tail.addWaypoint({t, board.onBoard(Vec2(tailX, 0.0), r), Vec3::UnitX(), 0.0});
    }

    // Phase 4 (routed -> pressed): Gripper B lifts over the clip wall and presses down into the U-clip.
    addPress(board, kHandoverTimeline.routed, kHandoverTimeline.pressed, gripperB);
    gripperB.setReleaseTime(kHandoverTimeline.released);

    BoundaryConditions bc(rod.numDofs());
    gripperA.apply(0.0, bc);
    gripperB.apply(0.0, bc);
    tail.apply(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, board.contact, std::vector<Gripper>{gripperA, gripperB, tail});
    sim->plasticity = plasticityFor(settings);
    sim->newton.tryInertiaShift = true;
    return sim;
}

std::unique_ptr<Simulator> makeFrankaRouting(const SceneSettings& settings, const Vec3& boardOffset)
{
    const HarnessLayout board(settings, boardOffset);
    const Vec2 tipStart = board.feed + Vec2(0.03, 0.0);
    const Rod rod = straightHarnessCable(board, tipStart.x() - board.length, tipStart.x(), settings.material);
    const int n = rod.numNodes();

    Gripper tip(n - 1, n - 2, n - 2, rod.restEdgeLength(n - 2));
    Gripper tail(0, 1, 0, rod.restEdgeLength(0));

    // Hold the tail stationary while the Franka approaches and grasps the cable tip.
    tail.addWaypoint({0.0, rod.position(0), Vec3::UnitX(), 0.0});
    tip.setGraspTime(kFrankaTimeline.grasp);
    addThreading(board, tipStart, kFrankaTimeline.grasp, kFrankaTimeline.routed, tip, tail);
    addPress(board, kFrankaTimeline.routed, kFrankaTimeline.pressed, tip);
    tip.setReleaseTime(kFrankaTimeline.released);

    BoundaryConditions bc(rod.numDofs());
    tip.apply(0.0, bc);
    tail.apply(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, board.contact, std::vector<Gripper>{tip, tail});
    sim->plasticity = plasticityFor(settings);
    sim->newton.tryInertiaShift = true;
    return sim;
}

FrankaTarget frankaTargetAt(const Simulator& sim, double time, const Vec3& boardOffset)
{
    const Gripper& tip = sim.grippers()[0];
    const GripperWaypoint graspWp = tip.evaluate(kFrankaTimeline.grasp);
    const GripperWaypoint releaseWp = tip.evaluate(kFrankaTimeline.released);

    const Vec3 startHover = boardOffset + Vec3(0.08, 0.06, 0.20);
    const Vec3 endHover = releaseWp.position + Vec3(-0.08, 0.08, 0.19);
    const double maxOpen = 0.018;

    FrankaTarget out;
    if (time < kFrankaTimeline.descend)
    {
        const double u = smoothstep(time / kFrankaTimeline.descend);
        const Vec3 mid = graspWp.position + Vec3(0.0, 0.0, 0.09);
        out.tcp.position = quadBezier(startHover, mid, graspWp.position, u);
        out.tcp.rotation = franka::topDownGraspRotation(graspWp.tangent);
        out.fingerOpen = maxOpen;
    }
    else if (time < kFrankaTimeline.grasp)
    {
        const double u =
            smoothstep((time - kFrankaTimeline.descend) / (kFrankaTimeline.grasp - kFrankaTimeline.descend));
        out.tcp.position = graspWp.position;
        out.tcp.rotation = franka::topDownGraspRotation(graspWp.tangent);
        out.fingerOpen = (1.0 - u) * maxOpen;
    }
    else if (time < kFrankaTimeline.released)
    {
        const GripperWaypoint wp = tip.evaluate(time);
        out.tcp.position = wp.position;
        out.tcp.rotation = franka::topDownGraspRotation(wp.tangent);
        out.fingerOpen = 0.0;
    }
    else
    {
        const double since = time - kFrankaTimeline.released;
        const double openU = smoothstep(since / 0.25);
        const double liftU = smoothstep((since - 0.22) / 1.05);
        const Vec3 liftMid = releaseWp.position + Vec3(0.0, 0.0, 0.11);
        out.tcp.position = quadBezier(releaseWp.position, liftMid, endHover, liftU);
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

    // Left Panda (Arm A): routes Pegs 1 & 2, leans left for hand-over, then retracts left-rear.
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
        targetA.tcp.position = quadBezier(rel.position, mid, homeA, liftU);
        targetA.tcp.rotation = leanedGrasp(-rel.tangent, +(1.0 - liftU) * leanHandover);
        targetA.fingerOpen = openU * maxOpen;
    }

    // Right Panda (Arm B): hovers right-rear, descends leaned right onto tip, routes Pegs 3 & 4 + U-clip.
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
        targetB.tcp.position = quadBezier(homeB, mid, graspWp.position, u);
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
        targetB.tcp.position = quadBezier(rel.position, mid, homeB, liftU);
        targetB.tcp.rotation = franka::topDownGraspRotation(rel.tangent);
        targetB.fingerOpen = openU * maxOpen;
    }

    return {targetA, targetB};
}
