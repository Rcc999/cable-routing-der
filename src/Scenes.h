#pragma once

#include "Simulator.h"

#include <memory>

// The knobs shared by every scene.
struct SceneSettings
{
    Material material;
    int numNodes = 41;
    double length = 0.4;       // [m]
    bool clamp = true;         // cantilever: also fix node 1 (clamp). false = only node 0 (pin)
    double twistTurns = 3.5;   // twist buckling: total turns applied at the right clamp
    double slackFraction = 0.15;  // twist buckling: axial shortening fraction to trigger loop
    double pegRadius = 0.02;      // single-peg routing: peg radius [m]
    double wrapDegrees = 210.0;   // single-peg routing: gripper wrap angle around peg [deg]
    double pegFriction = 0.25;    // Coulomb friction mu against pegs
    double clipFriction = 0.20;   // Coulomb friction mu against U-clips
    double boardFriction = 0.10;  // Coulomb friction mu against board
    PlasticityPreset plasticityPreset = PlasticityPreset::Elastic;
    bool releaseAfterWrap = false;  // single-peg routing: release gripper after hold to inspect spring-back
};

// Hanging chain: a straight rod along +x from the origin, node 0 pinned there,
// every theta held. Starts at rest, then falls and swings under gravity.
std::unique_ptr<Simulator> makeHangingChain(const SceneSettings& settings);

// Cantilever: the same straight rod, clamped at the origin by fixing nodes 0 and 1.
// Sags under its own weight.
std::unique_ptr<Simulator> makeCantilever(const SceneSettings& settings);

// Twist buckling: a straight rod clamped at both ends (zero gravity). A scripted
// gripper twists the right clamp and brings it slightly inward so the rod buckles
// out-of-plane into a 3D loop.
std::unique_ptr<Simulator> makeTwistBuckling(const SceneSettings& settings);

// Single-peg routing: a cable resting on a harness board with one fixed peg.
// The left end is clamped; a scripted gripper wraps the right end around the peg.
std::unique_ptr<Simulator> makeSinglePegRouting(const SceneSettings& settings);

// Harness-board routing (Desired Target): a scripted gripper routes the cable around
// 4 pegs along a convex-hull involute, lifts over and presses the tail into a U-clip,
// holds briefly, then releases at t = kHarnessBoardReleaseTime.
constexpr double kHarnessBoardPressDoneTime = 4.2;
constexpr double kHarnessBoardReleaseTime = 4.8;
std::unique_ptr<Simulator> makeHarnessBoard(const SceneSettings& settings, const Vec3& boardOffset = Vec3::Zero());
