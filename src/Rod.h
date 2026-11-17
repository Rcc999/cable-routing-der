#pragma once

#include "Types.h"

#include <cmath>
#include <numbers>

// Material and cross-section of a round cable.
struct Material
{
    double radius = 1e-3;        // in [m]
    double density = 2000.0;     // in  [kg/m^3]
    double youngsModulus = 1e8;  // in [Pa]

    double area() const { return std::numbers::pi * radius * radius; }

    // stretch stiffness
    double stretchStiffness() const { return youngsModulus * area(); }

    // resistance to bending
    double bendStiffness() const { return youngsModulus * std::numbers::pi * std::pow(radius, 4) / 4.0; }
};

// DER: N nodes joined by N-1 edges.
//
// Unknowns stored in q (size 4N) as (x, y, z, theta) per node, where
// theta_i is angle of edge i (from node i to i+1). The last node's theta
// belongs to no edge and stays fixed. v has the same layout as q.
//
// Rest values (rest lengths, masses) are computed once from the shape the rod
// is created in: that shape is its stress-free rest shape.
class Rod
{
public:
    Rod(const MatX3& restPositions, const Material& material);

    // A straight rod from start to end, sampled with numNodes evenly spaced nodes.
    static Rod straight(const Vec3& start, const Vec3& end, int numNodes, const Material& material);

    int numNodes() const { return static_cast<int>(nodeLengths_.size()); }
    int numEdges() const { return numNodes() - 1; }
    int numDofs() const { return kDofsPerNode * numNodes(); }

    // Index of node i's first position entry, and of its angle, in q.
    static int dofX(int node) { return kDofsPerNode * node; }
    static int dofTheta(int node) { return kDofsPerNode * node + 3; }

    Vec3 position(int node) const { return q.segment<3>(dofX(node)); }
    MatX3 positions() const;

    // Current strain |e| / |e_rest| - 1 of every edge.
    VecX edgeStrains() const;

    const Material& material() const { return material_; }
    double restEdgeLength(int edge) const { return restEdgeLengths_[edge]; }

    // Voronoi length of a node
    double nodeLength(int node) const { return nodeLengths_[node]; }

    // Diagonal of the mass matrix, one entry per dof: node mass for x, y, z
    // and  edge's rotational inertia for theta.
    const VecX& massPerDof() const { return mass_; }
    double totalMass() const;

    VecX q;  // current state
    VecX v;  // current velocity

private:
    Material material_;
    VecX restEdgeLengths_;  // size N-1
    VecX nodeLengths_;      // size N
    VecX mass_;             // size 4N
};
