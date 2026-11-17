#pragma once

#include "Simulator.h"

#include <memory>

// The knobs shared by every scene.
struct SceneSettings
{
    Material material;
    int numNodes = 41;
    double length = 0.4;  // [m]
};

// Hanging chain: a straight rod along +x from the origin, node 0 pinned there,
// every theta held. Starts at rest, then falls and swings under gravity.
std::unique_ptr<Simulator> makeHangingChain(const SceneSettings& settings);
