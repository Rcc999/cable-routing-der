#pragma once

#include "Rod.h"
#include "SelfContact.h"

#include <TinyAD/ScalarFunction.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>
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

// Rigid U-shaped clip: a floor and two side walls, open opposite the floor.
//
// Each of the three is a flat rectangular plate thickened by `wallRadius`, so all outer
// edges are rounded and the distance to it is smooth everywhere the cable can be.
// Local axes: forward (along the channel), side (across it), openDir (out of the opening).
struct UClip
{
    Vec3 center = Vec3::Zero();    // middle of the channel floor (the surface the cable lies on)
    Vec3 forward = Vec3::UnitX();  // channel direction
    Vec3 openDir = Vec3::UnitZ();  // direction of the opening
    double halfLength = 0.012;     // half-length of the channel, without the rounded ends [m]
    double innerWidth = 0.003;     // clear gap between the walls [m]
    double wallHeight = 0.006;     // straight part of the walls above the floor [m]
    double wallRadius = 0.0015;    // half the plate thickness [m]
    bool retracts = true;          // disappears at ContactScene::fixtureRetractTime

    Vec3 sideDir() const { return openDir.cross(forward).normalized(); }
};

// Rigid closed ring clip: a torus made of round wire. The cable is threaded through the hole and
// can slide along it, but, unlike with a U-clip, it can only leave through one of its ends.
struct RingClip
{
    Vec3 center = Vec3::Zero();
    Vec3 axis = Vec3::UnitX();   // unit normal of the ring plane (direction the cable passes through)
    double ringRadius = 0.006;   // radius of the circle the wire follows [m]
    double wireRadius = 0.0015;  // radius of the wire itself [m]

    // Radius of the free hole.
    double innerRadius() const { return ringRadius - wireRadius; }
};

struct ContactScene
{
    std::vector<Peg> pegs;
    std::vector<UClip> clips;
    std::vector<RingClip> rings;
    BoardPlane board;
    double stiffness = 5e6;      // penalty stiffness per unit cable length [N / m^2]
    double pegFriction = 0.0;    // Coulomb friction coefficient mu against pegs
    double clipFriction = 0.0;   // Coulomb friction coefficient mu against U-clips
    double boardFriction = 0.0;  // Coulomb friction coefficient mu against board
    double ringFriction = 0.0;   // Coulomb friction coefficient mu against ring clips
    double selfFriction = 0.0;   // Coulomb friction coefficient mu of the cable against itself
    double frictionEpsV = 1e-3;  // velocity regularization threshold [m/s]
    bool selfContact = false;    // cable collides with itself

    // Pegs and clips (unless marked otherwise) retract into the board at this time, leaving the
    // cable lying free on it.
    double fixtureRetractTime = std::numeric_limits<double>::infinity();

    bool empty() const
    {
        return pegs.empty() && clips.empty() && rings.empty() && !board.enabled && !selfContact;
    }
    bool hasFriction() const
    {
        return pegFriction > 0.0 || clipFriction > 0.0 || boardFriction > 0.0 || ringFriction > 0.0 ||
               (selfContact && selfFriction > 0.0);
    }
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

    // Self-contact only: the other body is not at rest but the point (1 - u) * xC + u * xD of
    // segment [nodeC, nodeD], and p(q) above becomes the relative position of the two points.
    int nodeC = -1;
    int nodeD = -1;
    double u = 0.0;
};

namespace contact
{

template <typename T>
Eigen::Vector3<T> toVec3(const Vec3& v)
{
    return Eigen::Vector3<T>(T(v.x()), T(v.y()), T(v.z()));
}

// Drop the derivatives of an autodiff scalar.
template <typename T>
double passive(const T& x)
{
    if constexpr (std::is_same_v<T, double>)
        return x;
    else
        return TinyAD::to_passive(x);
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
    // Cheap check without derivatives first: almost all edges are far from the peg.
    const Vec3 aVal(passive(a.x()), passive(a.y()), passive(a.z()));
    const Vec3 bVal(passive(b.x()), passive(b.y()), passive(b.z()));
    if (segmentPegDistance<double>(aVal, bVal, peg) >= peg.radius + cableRadius)
        return T(0.0);

    const T pen = T(peg.radius + cableRadius) - segmentPegDistance<T>(a, b, peg);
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

// Mid-surface of one clip plate in clip coordinates (forward, side, openDir), measured from
// UClip::center. An axis-aligned box that is flat (half extent 0) along the plate normal.
struct Plate
{
    Vec3 center = Vec3::Zero();
    Vec3 half = Vec3::Zero();
};

// Everything contact needs to know about a clip, computed once from a UClip.
// Penalty, friction, penetration and collision checks all use this one description.
struct ClipGeometry
{
    explicit ClipGeometry(const UClip& clip);

    Vec3 toLocal(const Vec3& p) const { return axes * (p - center); }

    Vec3 center;
    Mat3 axes;                    // rows: forward, side, openDir
    std::array<Plate, 3> plates;  // floor, wall on -side, wall on +side
    double wallRadius;
    double boundingRadius;  // sphere around `center` enclosing the solid clip
    bool retracts;
};

// Vector from the closest point of the plate's mid-surface to x (both in clip coordinates).
template <typename T>
Eigen::Vector3<T> plateOffset(const Eigen::Vector3<T>& x, const Plate& plate)
{
    Eigen::Vector3<T> d;
    for (int c = 0; c < 3; ++c)
    {
        const double lo = plate.center[c] - plate.half[c];
        const double hi = plate.center[c] + plate.half[c];
        if (x[c] < lo)
            d[c] = x[c] - T(lo);
        else if (x[c] > hi)
            d[c] = x[c] - T(hi);
        else
            d[c] = T(0.0);
    }
    return d;
}

// Contact samples per edge against clips. A cable crossing a rounded clip edge between two
// samples goes unnoticed by about spacing^2 / (8 * contact radius), so a spacing of half a
// cable radius keeps that error below 2 % of the radius.
inline int numClipSamples(double edgeLength, double cableRadius)
{
    return std::max(2, static_cast<int>(std::ceil(edgeLength / (0.5 * cableRadius))));
}

// True if segment [a, b], thickened by the cable radius, might touch the clip.
inline bool nearClip(const Vec3& a, const Vec3& b, const ClipGeometry& clip, double cableRadius)
{
    const double reach = clip.boundingRadius + cableRadius + 0.5 * (b - a).norm();
    return (0.5 * (a + b) - clip.center).squaredNorm() < reach * reach;
}

// Quadratic contact penalty of segment [a, b] against a clip, sampled along the edge
// (midpoint rule). Sampling rather than the single closest point keeps the force smooth
// when the cable lies flat along a wall or the floor, its usual position in a clip.
template <typename T>
T segmentClipPenalty(const Eigen::Vector3<T>& a, const Eigen::Vector3<T>& b, const ClipGeometry& clip,
                     double cableRadius, double edgeLength, double stiffness)
{
    using std::sqrt;
    const Vec3 aVal(passive(a.x()), passive(a.y()), passive(a.z()));
    const Vec3 bVal(passive(b.x()), passive(b.y()), passive(b.z()));
    if (!nearClip(aVal, bVal, clip, cableRadius))
        return T(0.0);

    const double contactRadius = clip.wallRadius + cableRadius;
    const int n = numClipSamples(edgeLength, cableRadius);
    const double weight = 0.5 * stiffness * edgeLength / n;

    T energy(0.0);
    for (int k = 0; k < n; ++k)
    {
        const double s = (k + 0.5) / n;
        const Vec3 local = clip.toLocal((1.0 - s) * aVal + s * bVal);
        for (const Plate& plate : clip.plates)
        {
            // Cheap check without derivatives first: almost all samples are not touching.
            if (plateOffset<double>(local, plate).squaredNorm() >= contactRadius * contactRadius)
                continue;
            const Eigen::Vector3<T> p = T(1.0 - s) * a + T(s) * b - toVec3<T>(clip.center);
            const Eigen::Vector3<T> x = clip.axes.cast<T>() * p;
            const T dist = sqrt(plateOffset<T>(x, plate).squaredNorm() + T(1e-24));
            const T pen = T(contactRadius) - dist;
            energy += T(weight) * pen * pen;
        }
    }
    return energy;
}

// Exact distance from segment [a, b] (clip coordinates) to the mid-surface of a plate.
double segmentPlateDistance(const Vec3& a, const Vec3& b, const Plate& plate);

// Distance from point p to the circle the wire of `ring` follows.
template <typename T>
T pointRingDistance(const Eigen::Vector3<T>& p, const RingClip& ring)
{
    using std::sqrt;
    const Eigen::Vector3<T> axis = toVec3<T>(ring.axis);
    const Eigen::Vector3<T> rel = p - toVec3<T>(ring.center);
    const T z = rel.dot(axis);
    const Eigen::Vector3<T> radial = rel - z * axis;
    const T dr = sqrt(radial.squaredNorm() + T(1e-24)) - T(ring.ringRadius);
    return sqrt(dr * dr + z * z + T(1e-24));
}

// Contact samples per edge against a ring. The wire is thin, so the cable only touches it over a
// short patch. Samples a twentieth of the contact radius apart resolve that patch, so the penalty
// stays practically constant while the cable slides through: no bumps that would act as friction.
// (The nodes matter too: where a cable bends around the wire, edges should be no longer than the
// contact radius, or the corners of the polyline have to be pulled over it one by one.)
inline int numRingSamples(double edgeLength, const RingClip& ring, double cableRadius)
{
    return std::max(4, static_cast<int>(std::ceil(edgeLength / (0.05 * (ring.wireRadius + cableRadius)))));
}

// True if segment [a, b] might come within `margin` of the wire of `ring`.
inline bool nearRing(const Vec3& a, const Vec3& b, const RingClip& ring, double margin)
{
    const double reach = ring.ringRadius + ring.wireRadius + margin + 0.5 * (b - a).norm();
    return (0.5 * (a + b) - ring.center).squaredNorm() < reach * reach;
}

// Quadratic contact penalty of cable segment [a, b] against a ring clip, integrated along the
// edge with the midpoint rule. Integrating, rather than using the single closest point, also
// covers a steeply inclined cable that touches both sides of the hole at once.
template <typename T>
T segmentRingPenalty(const Eigen::Vector3<T>& a, const Eigen::Vector3<T>& b, const RingClip& ring,
                     double cableRadius, double edgeLength, double stiffness)
{
    const Vec3 aVal = TinyAD::to_passive(a);
    const Vec3 bVal = TinyAD::to_passive(b);
    T energy(0.0);
    if (!nearRing(aVal, bVal, ring, cableRadius))
        return energy;

    const double contactRadius = ring.wireRadius + cableRadius;
    const int n = numRingSamples(edgeLength, ring, cableRadius);
    for (int k = 0; k < n; ++k)
    {
        // Cheap check without derivatives first: almost all samples are not touching.
        const double s = (k + 0.5) / n;
        if (pointRingDistance<double>((1.0 - s) * aVal + s * bVal, ring) >= contactRadius)
            continue;
        const Eigen::Vector3<T> p = T(1.0 - s) * a + T(s) * b;
        const T pen = T(contactRadius) - pointRingDistance<T>(p, ring);
        energy += T(0.5 * stiffness * edgeLength / n) * pen * pen;
    }
    return energy;
}

}  // namespace contact

// Total contact penalty energy + lagged regularized Coulomb friction for a rod
// against all pegs, U-clips, ring clips, the optional board plane, and itself.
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

    // Pegs and retracting clips only act before scene().fixtureRetractTime.
    void setTime(double time) { fixturesActive_ = time < scene_.fixtureRetractTime; }
    bool fixturesActive() const { return fixturesActive_; }

    // Largest alpha in [0, 1] such that moving from q to q + alpha * dq takes the cable neither
    // through a peg, clip wall or ring, nor through itself. However fast it moves, it can then only
    // get past one of them by going around it.
    double collisionFreeStep(const VecX& q, const VecX& dq) const;

    // Snapshot active contacts at q (start of step) to build the lagged Coulomb friction potential.
    void updateFrictionState(const VecX& q, double dt);

    bool hasActiveFriction() const { return !frictionContacts_.empty(); }
    int numActiveFrictionContacts() const { return static_cast<int>(frictionContacts_.size()); }

    double frictionValue(const VecX& q) const;
    void evalFrictionWithGradient(const VecX& q, double& energy, VecX& gradient) const;
    void evalFrictionWithHessian(const VecX& q, double& energy, VecX& gradient, SparseMat& hessian) const;

    // Maximum penetration across all edges and pegs in meters (>= 0).
    double maxPegPenetration(const VecX& q) const;

    // Maximum penetration into any U-clip in meters (>= 0). Uses the exact segment distance,
    // not the penalty samples, so it also sees contact the samples would miss.
    double maxClipPenetration(const VecX& q) const;

    // Fraction (0 to 1) of the clip's channel length that has cable lying inside it.
    double clipSeatedFraction(const VecX& q, int clip) const;

    // Maximum penetration into the wire of any ring clip in meters (>= 0).
    double maxRingPenetration(const VecX& q) const;

    // Maximum overlap of the cable with itself in meters (>= 0); 0 if self-contact is off.
    double maxSelfPenetration(const VecX& q) const;

    // Rest arc length (from node 0) of the point where the cable passes through the hole of a
    // ring, or nothing if the cable is not threaded through it.
    std::optional<double> threadedArcLength(const VecX& q, int ring) const;

private:
    const Rod& rod_;
    ContactScene scene_;
    std::vector<contact::ClipGeometry> clipGeometry_;
    bool fixturesActive_ = true;
    bool isActive(const contact::ClipGeometry& clip) const { return fixturesActive_ || !clip.retracts; }
    SelfContact self_;
    TinyAD::ScalarFunction<kDofsPerNode, double, Eigen::Index> function_;
    std::vector<FrictionContact> frictionContacts_;
    double frictionEpsU_ = 1e-6;
};
