#include "Rod.h"

#include "Frames.h"

#include <algorithm>
#include <stdexcept>

// Constructor: builds the rod from its starting node positions (an N x 3
// matrix). Starting shape is taken as the rest shape so every rest
// length, mass, and initial space-parallel reference frame is computed once.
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
    refTangents_.resize(n - 1, 3);
    for (int e = 0; e < n - 1; ++e)
    {
        const Vec3 edge = (restPositions.row(e + 1) - restPositions.row(e)).transpose();
        restEdgeLengths_[e] = edge.norm();
        if (restEdgeLengths_[e] <= 0.0)
            throw std::invalid_argument("Rod has a zero-length edge");
        refTangents_.row(e) = (edge / restEdgeLengths_[e]).transpose();
    }

    // Space-parallel reference frames along the initial curve -> initial reference twist is 0.
    refDirectors_.resize(n - 1, 3);
    refDirectors_.row(0) = frames::initialDirector(refTangent(0)).transpose();
    for (int e = 1; e < n - 1; ++e)
    {
        const Vec3 tPrev = refTangent(e - 1);
        const Vec3 tCurr = refTangent(e);
        const Vec3 uPrev = refDirector(e - 1);
        Vec3 uCurr = (1.0 + tPrev.dot(tCurr) > 1e-12)
                         ? frames::parallelTransport<double>(uPrev, tPrev, tCurr)
                         : frames::initialDirector(tCurr);
        uCurr = (uCurr - uCurr.dot(tCurr) * tCurr).normalized();
        refDirectors_.row(e) = uCurr.transpose();
    }
    refTwists_ = VecX::Zero(n);
    restCurvatures_ = MatX2::Zero(n, 2);

    nodeLengths_ = VecX::Zero(n);
    for (int e = 0; e < n - 1; ++e)
    {
        nodeLengths_[e] += 0.5 * restEdgeLengths_[e];
        nodeLengths_[e + 1] += 0.5 * restEdgeLengths_[e];
    }

    // Mass per unknown (the diagonal of the mass matrix M):
    //  - x, y, z of node i: the mass of the cable piece it owns,
    //  - theta of edge e: rotational inertia of a solid cylinder spinning about its axis.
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

// Current strain of every edge.
VecX Rod::edgeStrains() const
{
    VecX strains(numEdges());
    for (int e = 0; e < numEdges(); ++e)
        strains[e] = (position(e + 1) - position(e)).norm() / restEdgeLengths_[e] - 1.0;
    return strains;
}

// Current material director m1 of every edge, evaluated via time-parallel transport from committed frames.
MatX3 Rod::materialDirectors() const
{
    MatX3 dirs(numEdges(), 3);
    for (int e = 0; e < numEdges(); ++e)
    {
        const Vec3 tCurr = (position(e + 1) - position(e)).normalized();
        const Vec3 tOld = refTangent(e);
        const Vec3 uOld = refDirector(e);
        Vec3 uCurr = (1.0 + tOld.dot(tCurr) > 1e-12)
                         ? frames::parallelTransport<double>(uOld, tOld, tCurr)
                         : frames::initialDirector(tCurr);
        uCurr = (uCurr - uCurr.dot(tCurr) * tCurr).normalized();
        dirs.row(e) = frames::materialDirector<double>(uCurr, tCurr, theta(e)).transpose();
    }
    return dirs;
}

// Current discrete twist tau_i = theta_i - theta_{i-1} + m_ref[i] at each node.
VecX Rod::nodeTwists() const
{
    VecX twists = VecX::Zero(numNodes());
    for (int i = 1; i < numNodes() - 1; ++i)
    {
        const Vec3 t0 = (position(i) - position(i - 1)).normalized();
        const Vec3 t1 = (position(i + 1) - position(i)).normalized();
        const double mRef = frames::referenceTwist<double>(
            t0, t1, refTangent(i - 1), refTangent(i), refDirector(i - 1), refDirector(i), refTwists_[i]);
        twists[i] = theta(i) - theta(i - 1) + mRef;
    }
    return twists;
}

Vec2 Rod::materialCurvature(int node) const
{
    if (node <= 0 || node >= numNodes() - 1)
        return Vec2::Zero();

    const Vec3 t0 = (position(node) - position(node - 1)).normalized();
    const Vec3 t1 = (position(node + 1) - position(node)).normalized();
    const double denom = 1.0 + t0.dot(t1);
    if (denom <= 1e-12)
        return Vec2::Zero();
    const Vec3 kb = 2.0 * t0.cross(t1) / denom;

    auto edgeMaterialFrame = [&](int edge, const Vec3& tCurr, Vec3& m1, Vec3& m2)
    {
        const Vec3 tOld = refTangent(edge);
        const Vec3 uOld = refDirector(edge);
        Vec3 uCurr = (1.0 + tOld.dot(tCurr) > 1e-12)
                         ? frames::parallelTransport<double>(uOld, tOld, tCurr)
                         : frames::initialDirector(tCurr);
        uCurr = (uCurr - uCurr.dot(tCurr) * tCurr).normalized();
        m1 = frames::materialDirector<double>(uCurr, tCurr, theta(edge));
        m2 = tCurr.cross(m1);
    };

    Vec3 m1_0, m2_0, m1_1, m2_1;
    edgeMaterialFrame(node - 1, t0, m1_0, m2_0);
    edgeMaterialFrame(node, t1, m1_1, m2_1);

    const Vec2 omega0(kb.dot(m2_0), -kb.dot(m1_0));
    const Vec2 omega1(kb.dot(m2_1), -kb.dot(m1_1));
    return 0.5 * (omega0 + omega1);
}

VecX Rod::restCurvatureMagnitudes() const
{
    VecX mag = VecX::Zero(numNodes());
    for (int i = 1; i < numNodes() - 1; ++i)
        mag[i] = restCurvature(i).norm() / nodeLengths_[i];
    return mag;
}

void Rod::updateFrames()
{
    const int numE = numEdges();
    MatX3 newTangents(numE, 3);
    MatX3 newDirectors(numE, 3);

    for (int e = 0; e < numE; ++e)
    {
        const Vec3 tNew = (position(e + 1) - position(e)).normalized();
        const Vec3 tOld = refTangent(e);
        const Vec3 uOld = refDirector(e);

        Vec3 uNew = (1.0 + tOld.dot(tNew) > 1e-12)
                        ? frames::parallelTransport<double>(uOld, tOld, tNew)
                        : frames::initialDirector(tNew);
        uNew = (uNew - uNew.dot(tNew) * tNew).normalized();

        newTangents.row(e) = tNew.transpose();
        newDirectors.row(e) = uNew.transpose();
    }

    for (int i = 1; i < numNodes() - 1; ++i)
    {
        const Vec3 t0 = newTangents.row(i - 1).transpose();
        const Vec3 t1 = newTangents.row(i).transpose();
        const Vec3 u0 = newDirectors.row(i - 1).transpose();
        const Vec3 u1 = newDirectors.row(i).transpose();

        const Vec3 u0On1 = (1.0 + t0.dot(t1) > 1e-12)
                               ? frames::parallelTransport<double>(u0, t0, t1)
                               : (u0 - u0.dot(t1) * t1).normalized();
        const Vec3 uPred = frames::rotateAroundAxis<double>(u0On1, t1, refTwists_[i]);
        refTwists_[i] += frames::signedAngle<double>(uPred, u1, t1);
    }

    refTangents_ = newTangents;
    refDirectors_ = newDirectors;
}

void Rod::applyRigidMotion(const Mat3& rotation, const Vec3& translation)
{
    for (int i = 0; i < numNodes(); ++i)
        q.segment<3>(dofX(i)) = rotation * position(i) + translation;

    for (int e = 0; e < numEdges(); ++e)
    {
        refTangents_.row(e) = (rotation * refTangent(e)).normalized().transpose();
        Vec3 u = rotation * refDirector(e);
        const Vec3 t = refTangent(e);
        u = (u - u.dot(t) * t).normalized();
        refDirectors_.row(e) = u.transpose();
    }
}

double Rod::totalMass() const
{
    double sum = 0.0;
    for (int i = 0; i < numNodes(); ++i)
        sum += mass_[dofX(i)];
    return sum;
}
