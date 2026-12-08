#pragma once

#include "Types.h"

#include <vector>

// Unknowns held at prescribed values: pinned/clamped nodes, fixed edge angles,
// the unused last node's theta, and kinematic gripper DOFs updated over time.
//
// Newton never moves a fixed unknown: its value is written into q before
// solving, its gradient entry is set to 0, and its Hessian row and column
// become the identity, so its Newton step is exactly 0.
class BoundaryConditions
{
public:
    explicit BoundaryConditions(int numDofs);

    void fixDof(int dof, double value);
    void unfixDof(int dof);
    void fixNodePosition(int node, const Vec3& position);
    void unfixNodePosition(int node);
    void fixEdgeTheta(int edge, double value);
    void unfixEdgeTheta(int edge);

    // The last node's theta belongs to no edge and must always stay fixed.
    void fixUnusedLastTheta(int numNodes);

    // Hold every theta at its value in q (e.g. for planar scenes without twist).
    void fixAllThetas(const VecX& q);

    bool isFixed(int dof) const { return fixed_[dof] != 0; }
    double value(int dof) const { return values_[dof]; }
    int numFixed() const;

    // Write the prescribed values into q.
    void apply(VecX& q) const;

    // Set fixed entries to 0 (used on the gradient).
    void zeroFixed(VecX& vector) const;

    // Fixed rows and columns -> 0, with 1 on the diagonal.
    // Needs every diagonal entry to exist in H (the simulator adds M/h^2).
    void maskHessian(SparseMat& hessian) const;

private:
    std::vector<char> fixed_;
    VecX values_;
};
