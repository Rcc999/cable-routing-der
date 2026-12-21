#pragma once

#include "Rod.h"

#include <cmath>

// Yield-based semi-permanent bending deformation (plasticity) on the rod's
// rest material curvature, inspired by the viscous rest-shape update of
// Bergou et al. (2010) "Discrete Viscous Threads".
//
// At each interior node i with Voronoi length l_i, let delta = kappa_i - kappa_bar_i
// be the elastic integrated curvature. Whenever the physical elastic curvature
// |delta| / l_i exceeds yieldCurvature [1/m], the rest curvature relaxes toward
// the yield boundary at rate `rate` [1/s] via exact exponential integration:
//   alpha = 1 - exp(-rate * dt)  in [0, 1)
//   kappa_bar_i += alpha * (|delta| - yieldCurvature * l_i) * (delta / |delta|).
//
// This guarantees unconditional stability (bending energy never increases during
// the plastic update) and mesh-resolution independence.
struct PlasticityParams
{
    bool enabled = false;
    double yieldCurvature = 20.0;  // physical yield curvature [1/m]
    double rate = 0.0;             // plastic relaxation rate [1/s] (0 = elastic, large = rate-independent)
};

enum class PlasticityPreset
{
    Elastic = 0,
    SemiPlastic = 1,
    Plastic = 2,
};

inline PlasticityParams makePlasticityPreset(PlasticityPreset preset)
{
    switch (preset)
    {
    case PlasticityPreset::Elastic:
        return PlasticityParams{false, 1e9, 0.0};
    case PlasticityPreset::SemiPlastic:
        return PlasticityParams{true, 12.0, 2.0};
    case PlasticityPreset::Plastic:
        return PlasticityParams{true, 3.0, 10.0};
    }
    return PlasticityParams{};
}

inline const char* plasticityPresetName(PlasticityPreset preset)
{
    switch (preset)
    {
    case PlasticityPreset::Elastic:
        return "Elastic";
    case PlasticityPreset::SemiPlastic:
        return "Semi-plastic";
    case PlasticityPreset::Plastic:
        return "Plastic";
    }
    return "Elastic";
}

namespace plasticity
{

// Update the rod's rest material curvature in place after a time step of size dt.
// Returns the maximum physical rest-curvature increment [1/m] applied across all nodes.
inline double updateRestCurvature(Rod& rod, const PlasticityParams& params, double dt)
{
    if (!params.enabled || params.rate <= 0.0 || dt <= 0.0)
        return 0.0;

    const double alpha = 1.0 - std::exp(-params.rate * dt);
    double maxIncrement = 0.0;

    for (int i = 1; i < rod.numNodes() - 1; ++i)
    {
        const double lNode = rod.nodeLength(i);
        const double yieldIntegrated = std::max(0.0, params.yieldCurvature) * lNode;
        const Vec2 kappa = rod.materialCurvature(i);
        const Vec2 kappaBar = rod.restCurvature(i);
        const Vec2 delta = kappa - kappaBar;
        const double deltaNorm = delta.norm();

        if (deltaNorm > yieldIntegrated)
        {
            const double excess = deltaNorm - yieldIntegrated;
            const Vec2 increment = (alpha * excess / deltaNorm) * delta;
            rod.setRestCurvature(i, kappaBar + increment);
            maxIncrement = std::max(maxIncrement, increment.norm() / lNode);
        }
    }

    return maxIncrement;
}

}  // namespace plasticity
