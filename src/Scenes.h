#pragma once

#include "Simulator.h"

#include <memory>

// The knobs shared by every scene.
struct SceneSettings
{
    Material material;
    int numNodes = 41;
    double length = 0.4;          // [m]
    bool clamp = true;            // cantilever: also fix node 1 (clamp). false = only node 0 (pin)
    double twistTurns = 3.5;      // twist buckling: total turns applied at the right clamp
    double slackFraction = 0.15;  // twist buckling: axial shortening fraction to trigger loop
};

// Hanging chain: a straight rod along +x from the origin, node 0 pinned there,
// every theta held. Starts at rest, then falls and swings under gravity.
std::unique_ptr<Simulator> makeHangingChain(const SceneSettings& settings);

// Cantilever: the same straight rod, clamped at the origin by fixing nodes 0 and 1.
// Sags under its own weight.
std::unique_ptr<Simulator> makeCantilever(const SceneSettings& settings);

// Twist buckling: a straight rod clamped at both ends (zero gravity). The right clamp
// twists smoothly and moves slightly inward so the rod buckles out-of-plane into a 3D loop.
std::unique_ptr<Simulator> makeTwistBuckling(const SceneSettings& settings);
