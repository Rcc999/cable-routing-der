#pragma once

#include "core/Simulator.h"

#include <algorithm>

// Pegs the cable passes on the side the slalom asks for (above the 1st, below the 2nd, ...)
// while touching them.
inline int countPassedPegs(const Simulator& sim)
{
    const Rod& rod = sim.rod();
    int passed = 0;
    for (size_t k = 0; k < sim.contactScene().pegs.size(); ++k)
    {
        const Peg& peg = sim.contactScene().pegs[k];
        const double side = (k % 2 == 0) ? 1.0 : -1.0;
        int crossings = 0, correct = 0;
        double closest = 1e9;
        for (int e = 0; e < rod.numEdges(); ++e)
        {
            const Vec3 a = rod.position(e) - peg.center, b = rod.position(e + 1) - peg.center;
            closest = std::min(closest, contact::segmentPegDistance<double>(rod.position(e), rod.position(e + 1), peg));
            if ((a.x() < 0.0) == (b.x() < 0.0))
                continue;
            ++crossings;
            correct += side * (a.y() - a.x() * (b.y() - a.y()) / (b.x() - a.x())) > 0.0;
        }
        passed += crossings == 1 && correct == 1 && closest < peg.radius + 1.2 * rod.material().radius;
    }
    return passed;
}
