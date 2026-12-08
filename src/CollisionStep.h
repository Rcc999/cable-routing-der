#pragma once

#include <algorithm>

// Penalties only see how close two bodies are, not which side they came from: a Newton step that
// skips past the other body ends up being pushed out on the wrong side. To rule that out, the
// centerlines of two bodies in contact may never get closer than this fraction of their contact
// distance (the sum of their radii), whatever the step.
constexpr double kSolidCore = 0.2;

// Longest fraction of a step (at most alphaMax) that keeps two bodies apart, by conservative
// advancement:
//   distance(alpha)  lower bound of the distance of their centerlines at fraction alpha of the step
//   travel           upper bound of how much that distance can change over the full step
//   core             distance to keep, see kSolidCore
// The distance shrinks by at most travel * d(alpha), so advancing by (distance - core) / travel
// cannot get closer than `core`. Stops after using up 90 % of the available room.
template <typename Distance>
double collisionFreeFraction(const Distance& distance, double travel, double core, double alphaMax)
{
    const double d0 = distance(0.0);
    if (d0 <= 0.0)
        return alphaMax;  // no side left to protect

    // At the core already, or closer (pushed there by a gripper): give way by 0.2 % per step at most.
    // Not by nothing at all, so that the bodies can still slide along each other.
    const double keep = std::min(core, 0.998 * d0);
    double alpha = 0.0;
    double room = d0 - keep;
    const double minRoom = 0.1 * room;
    for (int k = 0; k < 1000 && room > minRoom; ++k)
    {
        const double next = alpha + 0.9 * room / travel;
        if (next >= alphaMax)
            return alphaMax;
        alpha = next;
        room = distance(alpha) - keep;
    }
    return alpha;
}
