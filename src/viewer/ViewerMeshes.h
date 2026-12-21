#pragma once

#include "core/Contact.h"
#include "core/Frames.h"
#include "core/Types.h"

#include <polyscope/surface_mesh.h>

#include <array>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

// Shared Polyscope primitive mesh builders (boxes, cylindrical pegs, toroidal rings).
namespace viewer
{

// Eight corners of an oriented box with given center, half extents, and row-basis axes.
inline std::vector<Vec3> boxVertices(const Vec3& center, const Vec3& half, const Mat3& axes)
{
    std::vector<Vec3> verts;
    verts.reserve(8);
    for (double x : {-1.0, 1.0})
        for (double y : {-1.0, 1.0})
            for (double z : {-1.0, 1.0})
                verts.push_back(center + axes.transpose() * half.cwiseProduct(Vec3(x, y, z)));
    return verts;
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

// Closed cylinder mesh aligned with `peg.axis`.
inline polyscope::SurfaceMesh* addPeg(const std::string& name, const Peg& peg,
                                      const glm::vec3& color = {0.35f, 0.42f, 0.52f}, int slices = 48)
{
    const Vec3 axis = peg.axis.normalized();
    const Vec3 u = frames::initialDirector(axis);
    const Vec3 v = axis.cross(u);

    const Vec3 bottomCenter = peg.center - peg.halfHeight * axis;
    const Vec3 topCenter = peg.center + peg.halfHeight * axis;

    std::vector<Vec3> verts;
    verts.reserve(2 * slices + 2);
    for (int i = 0; i < slices; ++i)
    {
        const double a = 2.0 * std::numbers::pi * i / slices;
        verts.push_back(bottomCenter + peg.radius * (std::cos(a) * u + std::sin(a) * v));
    }
    for (int i = 0; i < slices; ++i)
    {
        const double a = 2.0 * std::numbers::pi * i / slices;
        verts.push_back(topCenter + peg.radius * (std::cos(a) * u + std::sin(a) * v));
    }
    const size_t bottomIdx = verts.size();
    verts.push_back(bottomCenter);
    const size_t topIdx = verts.size();
    verts.push_back(topCenter);

    std::vector<std::array<size_t, 3>> faces;
    faces.reserve(4 * slices);
    for (int i = 0; i < slices; ++i)
    {
        const size_t next = (i + 1) % slices;
        const size_t b0 = i;
        const size_t b1 = next;
        const size_t t0 = slices + i;
        const size_t t1 = slices + next;
        faces.push_back({b0, b1, t1});
        faces.push_back({b0, t1, t0});
        faces.push_back({bottomIdx, b1, b0});
        faces.push_back({topIdx, t0, t1});
    }

    auto* mesh = polyscope::registerSurfaceMesh(name, verts, faces);
    mesh->setSurfaceColor(color);
    return mesh;
}

// Smooth torus mesh for a RingClip.
inline polyscope::SurfaceMesh* addRing(const std::string& name, const RingClip& ring,
                                       const glm::vec3& color = {0.22f, 0.28f, 0.36f}, int slices = 48,
                                       int sides = 16)
{
    const Vec3 axis = ring.axis.normalized();
    const Vec3 u = frames::initialDirector(axis);
    const Vec3 v = axis.cross(u);

    std::vector<Vec3> verts;
    std::vector<std::array<size_t, 4>> faces;
    verts.reserve(slices * sides);
    faces.reserve(slices * sides);
    for (int i = 0; i < slices; ++i)
    {
        const double a = 2.0 * std::numbers::pi * i / slices;
        const Vec3 radial = std::cos(a) * u + std::sin(a) * v;
        for (int j = 0; j < sides; ++j)
        {
            const double b = 2.0 * std::numbers::pi * j / sides;
            verts.push_back(ring.center + (ring.ringRadius + ring.wireRadius * std::cos(b)) * radial +
                            ring.wireRadius * std::sin(b) * axis);
            const size_t i1 = (i + 1) % slices;
            const size_t j1 = (j + 1) % sides;
            faces.push_back({static_cast<size_t>(i) * sides + j, i1 * sides + j, i1 * sides + j1,
                             static_cast<size_t>(i) * sides + j1});
        }
    }

    auto* mesh = polyscope::registerSurfaceMesh(name, verts, faces);
    mesh->setSurfaceColor(color);
    mesh->setSmoothShade(true);
    return mesh;
}

}  // namespace viewer
