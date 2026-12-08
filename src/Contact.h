#pragma once

#include "Rod.h"

#include <TinyAD/ScalarFunction.hh>

#include <cmath>
#include <vector>

// Rigid cylindrical peg (analytic obstacle).
struct Peg
{
    Vec3 center = Vec3::Zero();
    Vec3 axis = Vec3::UnitZ();  // unit axis vector
    double radius = 0.015;      // [m]
    double halfHeight = 0.04;   // visual half-height [m]
};

// Optional horizontal harness board at z = board.z (keeps cable at z >= z + r).
struct BoardPlane
{
    bool enabled = false;
    double z = 0.0;
};

struct ContactScene
{
    std::vector<Peg> pegs;
    BoardPlane board;
    double stiffness = 5e6;      // penalty stiffness per unit cable length [N / m^2]
    double pegFriction = 0.0;    // Coulomb friction coefficient mu against pegs
    double boardFriction = 0.0;  // Coulomb friction coefficient mu against board
    double frictionEpsV = 1e-3;  // velocity regularization threshold [m/s]

    bool empty() const { return pegs.empty() && !board.enabled; }
    bool hasFriction() const { return pegFriction > 0.0 || boardFriction > 0.0; }
};

// Lagged contact snapshot frozen at the start of a time step for regularized Coulomb friction.
struct FrictionContact
{
    int nodeA = 0;
    int nodeB = -1;               // -1 for single-node contact (board); >= 0 for segment [nodeA, nodeB]
    double t = 0.0;               // interpolation weight on nodeB: p(q) = (1 - t) * xA + t * xB
    Vec3 pRef = Vec3::Zero();     // contact point at start of step
    Vec3 normal = Vec3::UnitZ();  // unit outward contact normal
    double muLambda = 0.0;        // mu * lagged normal force [N]
};

namespace contact
{

template <typename T>
Eigen::Vector3<T> toVec3(const Vec3& v)
{
    return Eigen::Vector3<T>(T(v.x()), T(v.y()), T(v.z()));
}

// Shortest distance from cable segment [a, b] to the infinite axis of `peg`.
template <typename T>
T segmentPegDistance(const Eigen::Vector3<T>& a, const Eigen::Vector3<T>& b, const Peg& peg)
{
    using std::sqrt;
    const Eigen::Vector3<T> c = toVec3<T>(peg.center);
    const Eigen::Vector3<T> axis = toVec3<T>(peg.axis.normalized());

    const Eigen::Vector3<T> ra = a - c;
    const Eigen::Vector3<T> rb = b - c;
    const Eigen::Vector3<T> da = ra - ra.dot(axis) * axis;
    const Eigen::Vector3<T> db = rb - rb.dot(axis) * axis;
    const Eigen::Vector3<T> e = db - da;

    const T eSq = e.squaredNorm();
    T t(0.0);
    if (eSq > 1e-24)
    {
        const T tRaw = -da.dot(e) / eSq;
        if (tRaw <= 0.0)
            t = T(0.0);
        else if (tRaw >= 1.0)
            t = T(1.0);
        else
            t = tRaw;
    }

    const Eigen::Vector3<T> qPerp = da + t * e;
    return sqrt(qPerp.squaredNorm() + T(1e-24));
}

// Quadratic contact penalty for cable segment [a, b] against a cylindrical peg.
template <typename T>
T segmentPegPenalty(const Eigen::Vector3<T>& a, const Eigen::Vector3<T>& b, const Peg& peg, double cableRadius,
                    double edgeLength, double stiffness)
{
    const T dist = segmentPegDistance<T>(a, b, peg);
    const T pen = T(peg.radius + cableRadius) - dist;
    if (pen <= 0.0)
        return T(0.0);
    return T(0.5 * stiffness * edgeLength) * pen * pen;
}

// Quadratic contact penalty for a node against a horizontal board plane z >= boardZ + cableRadius.
template <typename T>
T nodeBoardPenalty(const Eigen::Vector3<T>& x, double boardZ, double cableRadius, double nodeLength, double stiffness)
{
    const T pen = T(boardZ + cableRadius) - x.z();
    if (pen <= 0.0)
        return T(0.0);
    return T(0.5 * stiffness * nodeLength) * pen * pen;
}

}  // namespace contact

// Total contact penalty energy + lagged regularized Coulomb friction for a rod
// against all pegs and optional board plane.
class ContactEnergy
{
public:
    ContactEnergy(const Rod& rod, const ContactScene& scene);

    bool empty() const { return scene_.empty(); }
    const ContactScene& scene() const { return scene_; }

    double value(const VecX& q) const;

    void evalWithGradient(const VecX& q, double& energy, VecX& gradient) const;

    void evalWithHessian(const VecX& q, double& energy, VecX& gradient, SparseMat& hessian,
                         bool projectHessian = true) const;

    // Snapshot active contacts at q (start of step) to build the lagged Coulomb friction potential.
    void updateFrictionState(const VecX& q, double dt);

    bool hasActiveFriction() const { return !frictionContacts_.empty(); }
    int numActiveFrictionContacts() const { return static_cast<int>(frictionContacts_.size()); }

    double frictionValue(const VecX& q) const;
    void evalFrictionWithGradient(const VecX& q, double& energy, VecX& gradient) const;
    void evalFrictionWithHessian(const VecX& q, double& energy, VecX& gradient, SparseMat& hessian) const;

    // Maximum penetration across all edges and pegs in meters (>= 0).
    double maxPegPenetration(const VecX& q) const;

private:
    const Rod& rod_;
    ContactScene scene_;
    TinyAD::ScalarFunction<kDofsPerNode, double, Eigen::Index> function_;
    std::vector<FrictionContact> frictionContacts_;
    double frictionEpsU_ = 1e-6;
};
