#pragma once

#include "scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <vector>

// Internal utilities shared across scene builders.
namespace scene_helpers
{

inline PlasticityParams plasticityFor(const SceneSettings& settings)
{
    PlasticityParams params = makePlasticityPreset(settings.plasticityPreset);
    if (settings.plasticityPreset == PlasticityPreset::SemiPlastic)
        params.yieldCurvature = settings.semiPlasticYield;
    return params;
}

// Smooth cubic ease-in / ease-out: 0 for x <= 0, 1 for x >= 1.
inline double smoothstep(double x)
{
    x = std::clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

// Resample a polyline with nodes spaced evenly along its arc length (~spacing apart).
inline MatX3 resampleEvenly(const std::vector<Vec3>& points, double spacing)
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

}  // namespace scene_helpers
