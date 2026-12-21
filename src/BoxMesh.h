#pragma once

#include "Types.h"

#include <polyscope/surface_mesh.h>

#include <array>
#include <string>
#include <vector>

// Boxes for the viewer.

// Corners of a box with the given center, half extents and axes (rows of `axes`).
inline std::vector<Vec3> boxVertices(const Vec3& center, const Vec3& half, const Mat3& axes)
{
    std::vector<Vec3> v;
    for (double x : {-1.0, 1.0})
        for (double y : {-1.0, 1.0})
            for (double z : {-1.0, 1.0})
                v.push_back(center + axes.transpose() * half.cwiseProduct(Vec3(x, y, z)));
    return v;
}

inline polyscope::SurfaceMesh* addBox(const std::string& name, const Vec3& center, const Vec3& half, const Mat3& axes,
                                      const glm::vec3& color)
{
    const std::vector<std::array<size_t, 4>> faces = {{0, 1, 3, 2}, {4, 6, 7, 5}, {0, 4, 5, 1},
                                                      {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
    auto* mesh = polyscope::registerSurfaceMesh(name, boxVertices(center, half, axes), faces);
    mesh->setSurfaceColor(color);
    return mesh;
}
