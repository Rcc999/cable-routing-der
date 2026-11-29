#include "Rod.h"

#include <algorithm>
#include <stdexcept>

// Constructor: builds the rod from its starting node positions (an N x 3
// matrix). starting shape is taken as the rest shape so every rest
// length and mass is measured once.
Rod::Rod(const MatX3& restPositions, const Material& material)
    : material_(material)
{
    const int n = static_cast<int>(restPositions.rows());
    if (n < 2)
        throw std::invalid_argument("Rod needs at least two nodes");

    q = VecX::Zero(kDofsPerNode * n);
    v = VecX::Zero(kDofsPerNode * n);
    for (int i = 0; i < n; ++i)
        q.segment<3>(dofX(i)) = restPositions.row(i).transpose();

    restEdgeLengths_.resize(n - 1);
    for (int e = 0; e < n - 1; ++e)
    {
        restEdgeLengths_[e] = (restPositions.row(e + 1) - restPositions.row(e)).norm();
        if (restEdgeLengths_[e] <= 0.0)
            throw std::invalid_argument("Rod has a zero-length edge");
    }

    nodeLengths_ = VecX::Zero(n);
    for (int e = 0; e < n - 1; ++e)
    {
        nodeLengths_[e] += 0.5 * restEdgeLengths_[e];
        nodeLengths_[e + 1] += 0.5 * restEdgeLengths_[e];
    }

    // Mass per unknown (the diagonal of the mass matrix M):
    //  - x, y, z of node i: the mass of the cable piece it owns,
    //  - theta of edge e: rotational inertia of a solid cylinder spinning about
    //    its axis
    //  Twist is off until week 3, but theta still needs a non-zero mass so that it stays invertible.
    const double rhoA = material_.density * material_.area(); 
    const double r2 = material_.radius * material_.radius;
    mass_.resize(kDofsPerNode * n);
    for (int i = 0; i < n; ++i)
    {
        const double nodeMass = rhoA * nodeLengths_[i];
        const double edgeLength = restEdgeLengths_[std::min(i, n - 2)]; 
        mass_.segment<3>(dofX(i)).setConstant(nodeMass);
        mass_[dofTheta(i)] = 0.5 * rhoA * edgeLength * r2;
    }
}

// Builds a straight rod from start to end with numNodes evenly spaced nodes.
Rod Rod::straight(const Vec3& start, const Vec3& end, int numNodes, const Material& material)
{
    MatX3 positions(numNodes, 3);
    for (int i = 0; i < numNodes; ++i)
    {
        const double s = static_cast<double>(i) / (numNodes - 1); 
        positions.row(i) = ((1.0 - s) * start + s * end).transpose();
    }
    return Rod(positions, material);
}

// Current node positions as an N x 3 matrix (theta left out).
MatX3 Rod::positions() const
{
    MatX3 result(numNodes(), 3);
    for (int i = 0; i < numNodes(); ++i)
        result.row(i) = position(i).transpose();
    return result;
}

// Current strain of every edge
VecX Rod::edgeStrains() const
{
    VecX strains(numEdges());
    for (int e = 0; e < numEdges(); ++e)
        strains[e] = (position(e + 1) - position(e)).norm() / restEdgeLengths_[e] - 1.0;
    return strains;
}

double Rod::totalMass() const
{
    double sum = 0.0;
    for (int i = 0; i < numNodes(); ++i)
        sum += mass_[dofX(i)];
    return sum;
}
