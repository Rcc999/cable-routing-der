#include "BoundaryConditions.h"

#include "Rod.h"

// Nothing fixed at the start.
BoundaryConditions::BoundaryConditions(int numDofs)
    : fixed_(numDofs, 0), values_(VecX::Zero(numDofs))
{
}

void BoundaryConditions::fixDof(int dof, double value)
{
    fixed_[dof] = 1;
    values_[dof] = value;
}

void BoundaryConditions::unfixDof(int dof)
{
    fixed_[dof] = 0;
}

// Fix x, y and z of one node.
void BoundaryConditions::fixNodePosition(int node, const Vec3& position)
{
    for (int k = 0; k < 3; ++k)
        fixDof(Rod::dofX(node) + k, position[k]);
}

void BoundaryConditions::unfixNodePosition(int node)
{
    for (int k = 0; k < 3; ++k)
        unfixDof(Rod::dofX(node) + k);
}

void BoundaryConditions::fixEdgeTheta(int edge, double value)
{
    fixDof(Rod::dofTheta(edge), value);
}

void BoundaryConditions::unfixEdgeTheta(int edge)
{
    unfixDof(Rod::dofTheta(edge));
}

void BoundaryConditions::fixUnusedLastTheta(int numNodes)
{
    fixDof(Rod::dofTheta(numNodes - 1), 0.0);
}

void BoundaryConditions::fixAllThetas(const VecX& q)
{
    const int numNodes = static_cast<int>(q.size()) / kDofsPerNode;
    for (int i = 0; i < numNodes; ++i)
        fixDof(Rod::dofTheta(i), q[Rod::dofTheta(i)]);
}

int BoundaryConditions::numFixed() const
{
    int count = 0;
    for (char f : fixed_)
        count += f;
    return count;
}

void BoundaryConditions::apply(VecX& q) const
{
    for (int d = 0; d < static_cast<int>(fixed_.size()); ++d)
        if (fixed_[d])
            q[d] = values_[d];
}

void BoundaryConditions::zeroFixed(VecX& vector) const
{
    for (int d = 0; d < static_cast<int>(fixed_.size()); ++d)
        if (fixed_[d])
            vector[d] = 0.0;
}

// Walk over every stored entry of H; any entry in a fixed row or column
// becomes 0, except the diagonal which becomes 1.
void BoundaryConditions::maskHessian(SparseMat& hessian) const
{
    for (int col = 0; col < hessian.outerSize(); ++col)
        for (SparseMat::InnerIterator it(hessian, col); it; ++it)
            if (fixed_[it.row()] || fixed_[it.col()])
                it.valueRef() = (it.row() == it.col()) ? 1.0 : 0.0;
}
