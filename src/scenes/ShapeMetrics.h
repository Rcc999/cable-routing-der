#pragma once

#include "core/Types.h"

#include <cmath>

// Numbers that compare a cable's shape before and after it is let go.
namespace shape
{

// Sum of the turning angles along the cable [rad]: 0 if straight, wherever it lies.
inline double totalTurning(const MatX3& nodes)
{
    double sum = 0.0;
    for (int i = 1; i + 1 < nodes.rows(); ++i)
    {
        const Vec3 a = (nodes.row(i) - nodes.row(i - 1)).transpose();
        const Vec3 b = (nodes.row(i + 1) - nodes.row(i)).transpose();
        sum += std::atan2(a.cross(b).norm(), a.dot(b));
    }
    return sum;
}

// Fraction of the bending in `routed` that is still there in `now`.
inline double keptBend(const MatX3& routed, const MatX3& now)
{
    return totalTurning(now) / totalTurning(routed);
}

// Mean distance between corresponding nodes [m].
inline double meanDeviation(const MatX3& a, const MatX3& b)
{
    return (a - b).rowwise().norm().mean();
}

}  // namespace shape
