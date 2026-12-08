#pragma once

#include "Types.h"

#include <cmath>
#include <numbers>

// Material and cross-section of a round cable.
struct Material
{
    double radius = 1e-3;        // in [m]
    double density = 2000.0;     // in [kg/m^3]
    double youngsModulus = 1e8;  // E in [Pa]
    double poissonRatio = 0.35;  // nu (dimensionless)

    double area() const { return std::numbers::pi * radius * radius; }
    double shearModulus() const { return youngsModulus / (2.0 * (1.0 + poissonRatio)); }

    // Stretch stiffness: E * A
    double stretchStiffness() const { return youngsModulus * area(); }

    // Bending stiffness: E * I = E * pi * r^4 / 4
    double bendStiffness() const { return youngsModulus * std::numbers::pi * std::pow(radius, 4) / 4.0; }

    // Twisting stiffness: G * J = G * pi * r^4 / 2
    double twistStiffness() const { return shearModulus() * std::numbers::pi * std::pow(radius, 4) / 2.0; }
};

// DER: N nodes joined by N-1 edges.
//
// Unknowns stored in q (size 4N) as (x, y, z, theta) per node, where
// theta_i is the angle of edge i (from node i to i+1) relative to its
// time-parallel reference frame (refTangents_[i], refDirectors_[i]).
// The last node's theta belongs to no edge and stays fixed.
//
// Rest values (rest lengths, masses) and initial space-parallel reference frames
// are computed once from the shape the rod is created in.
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
    double theta(int edge) const { return q[dofTheta(edge)]; }
    MatX3 positions() const;

    // Current strain |e| / |e_rest| - 1 of every edge.
    VecX edgeStrains() const;

    // Current material frame director m1 of every edge (size (N-1) x 3).
    MatX3 materialDirectors() const;

    // Current discrete twist tau_i = theta_i - theta_{i-1} + m_ref[i] at each node (0 at endpoints).
    VecX nodeTwists() const;

    // Current integrated material curvature kappa_i = 0.5 * (omega_i^0 + omega_i^1) at interior node i (0 at endpoints).
    Vec2 materialCurvature(int node) const;

    // Rest integrated material curvature kappa_bar_i at node i (0 at endpoints, initialized to zero).
    Vec2 restCurvature(int node) const { return restCurvatures_.row(node).transpose(); }
    void setRestCurvature(int node, const Vec2& kappaBar) { restCurvatures_.row(node) = kappaBar.transpose(); }
    const MatX2& restCurvatures() const { return restCurvatures_; }

    // Physical rest curvature magnitude |kappa_bar_i| / l_i in [1/m] at each node (0 at endpoints).
    VecX restCurvatureMagnitudes() const;

    const Material& material() const { return material_; }
    double restEdgeLength(int edge) const { return restEdgeLengths_[edge]; }

    // Voronoi length of a node.
    double nodeLength(int node) const { return nodeLengths_[node]; }

    // Reference frames committed at the end of the previous time step.
    Vec3 refTangent(int edge) const { return refTangents_.row(edge).transpose(); }
    Vec3 refDirector(int edge) const { return refDirectors_.row(edge).transpose(); }
    double refTwist(int node) const { return refTwists_[node]; }

    // Time-parallel transport reference frames to the current state q and update reference twists.
    void updateFrames();

    // Apply a rigid motion (R, shift) to node positions and reference frames (leaving theta & m_ref invariant).
    void applyRigidMotion(const Mat3& rotation, const Vec3& translation);

    // Diagonal of the mass matrix, one entry per dof: node mass for x, y, z
    // and edge's rotational inertia for theta.
    const VecX& massPerDof() const { return mass_; }
    double totalMass() const;

    VecX q;  // current state
    VecX v;  // current velocity

private:
    Material material_;
    VecX restEdgeLengths_;  // size N-1
    VecX nodeLengths_;      // size N
    VecX mass_;             // size 4N
    MatX3 refTangents_;     // size (N-1) x 3
    MatX3 refDirectors_;    // size (N-1) x 3
    VecX refTwists_;        // size N (interior nodes 1..N-2 used)
    MatX2 restCurvatures_;  // size N x 2 (integrated material rest curvature at interior nodes 1..N-2)
};
