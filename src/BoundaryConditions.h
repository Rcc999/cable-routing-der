#pragma once

#include "Types.h"

#include <vector>

// Unknowns held at prescribed values: pinned nodes, and for now every theta.
// Later, grippers will change these values over time.
//
// Newton never moves a fixed unknown: its value is written into q before
// solving, its gradient entry is set to 0, and its Hessian row and column
// become the identity, so its Newton step is exactly 0.
class BoundaryConditions
{
public:
    explicit BoundaryConditions(int numDofs);

    void fixDof(int dof, double value);
    void fixNodePosition(int node, const Vec3& position);

    // Twist is off until week 3: hold every theta at its value in q.
    void fixAllThetas(const VecX& q);

    bool isFixed(int dof) const { return fixed_[dof]; }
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
