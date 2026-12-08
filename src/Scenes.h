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
    double clipFriction = 0.25;   // Coulomb friction mu against U-clips
    double boardFriction = 0.10;  // Coulomb friction mu against board
    PlasticityPreset plasticityPreset = PlasticityPreset::Elastic;
    double semiPlasticYield = 12.0;  // curvature beyond which the semi-plastic cable yields [1/m]
    bool retractFixtures = true;     // harness board: pegs and clip sink into the board at the end
    bool releaseAfterWrap = false;  // single-peg routing: release gripper after hold to inspect spring-back
    bool selfContact = true;        // overhand knot, twist buckling: the cable collides with itself
    double selfFriction = 0.10;     // Coulomb friction mu of the cable against itself
    double ringFriction = 0.50;     // Coulomb friction mu against ring clips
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

// Harness board: the cable is threaded in a slalom around four pegs, pressed into a U-clip and
// let go. The cable comes out of a fixed feed guide. Two scripted grippers do the work: one
// leads the tip through the pegs, the other holds the tail and feeds just enough cable through
// the guide (clip 1; the U-clip is clip 0). At the end the pegs and the clip retract, which shows how much of the
// routed shape each material keeps.
std::unique_ptr<Simulator> makeHarnessBoard(const SceneSettings& settings, const Vec3& boardOffset = Vec3::Zero());

// Cable and friction the harness scene is tuned for: a 5 mm thick, flexible cable.
SceneSettings harnessSettings();

// When each phase of the harness scene ends [s].
struct HarnessTimeline
{
    double routed = 5.0;      // tip past the last peg and beside the clip, tail at the clamp
    double pressed = 6.2;     // cable lifted over the clip wall and pushed down into the clip
    double released = 7.3;    // the grippers hold the cable until here, then the tip gripper opens
    double retracting = 8.4;  // pegs and clip hold the cable, then start to sink into the board
    double retracted = 8.8;   // their tops are level with the board: the cable is free
    double end = 11.0;        // the cable has come to rest
};
inline constexpr HarnessTimeline kHarnessTimeline;

// Overhand knot (zero gravity): a cable tied into a loose overhand knot. Two grippers pull its
// ends apart along x until kKnotPullEnd and the knot tightens. Without self-contact the strands
// pass through each other and the knot falls apart into a plain arc.
constexpr double kKnotPullEnd = 5.0;
std::unique_ptr<Simulator> makeOverhandKnot(const SceneSettings& settings);

// Ring clip: a soft cable hangs over the wire of a closed ring, its long side on the left. A
// gripper pulls the right end down, dragging the cable through the ring, and lets go at
// kRingReleaseTime with the left side still 1.5 times as heavy as the right one. Enough friction
// holds that; with too little, the cable slides back and runs out of the ring.
// The limit: a cable this stiff touches the wire at one point only, where friction can hold a
// weight ratio of (1 + sin b) / (1 - sin b) with tan b = mu (see test_ring_clip). That gives
// mu > 0.23, and 0.3 in practice because the release shakes the cable.
// Use ringClipSettings(): the default cable is too stiff to hang down on both sides.
constexpr double kRingReleaseTime = 2.5;
SceneSettings ringClipSettings();
std::unique_ptr<Simulator> makeRingClip(const SceneSettings& settings);
