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

// Rigid U-shaped retaining clip (analytic obstacle).
// Local right-handed frame:
//   forward : unit axis along the cable channel, spanning [-halfLength, +halfLength]
//   openDir : unit axis pointing out the open top of the U, spanning [0, height]
//   side    : openDir x forward (lateral direction across the channel)
//
// Formed by two parallel rounded side walls at lateral offsets +/-(0.5 * innerWidth + wallRadius)
// and a rounded floor plate at u = -wallRadius, giving a smooth C^1 U-channel of clear inner width
// `innerWidth` and depth `height`.
struct UClip
{
    Vec3 center = Vec3::Zero();    // center of the inner floor of the U-channel
    Vec3 forward = Vec3::UnitX();  // unit vector along channel
    Vec3 openDir = Vec3::UnitZ();  // unit vector pointing out of the open U
    double halfLength = 0.012;     // half-length along forward [m]
    double innerWidth = 0.0026;    // clear gap between left and right walls [m]
    double height = 0.014;         // height of side walls along openDir [m]
    double wallRadius = 0.002;     // rounded wall half-thickness [m]

    Vec3 sideDir() const { return openDir.cross(forward).normalized(); }
};

struct ContactScene
{
    std::vector<Peg> pegs;
    std::vector<UClip> clips;
    BoardPlane board;
    double stiffness = 5e6;      // penalty stiffness per unit cable length [N / m^2]
    double pegFriction = 0.0;    // Coulomb friction coefficient mu against pegs
    double clipFriction = 0.0;   // Coulomb friction coefficient mu against U-clips
    double boardFriction = 0.0;  // Coulomb friction coefficient mu against board
    double frictionEpsV = 1e-3;  // velocity regularization threshold [m/s]

    bool empty() const { return pegs.empty() && clips.empty() && !board.enabled; }
    bool hasFriction() const { return pegFriction > 0.0 || clipFriction > 0.0 || boardFriction > 0.0; }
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

template <typename T>
T clampScalar(const T& x, double lo, double hi)
{
    if (x <= lo)
        return T(lo);
    if (x >= hi)
        return T(hi);
    return x;
}

// Quadratic contact penalty for a single point p against the two rounded side walls and
// rounded base plate of a U-clip.
template <typename T>
T pointUClipPenalty(const Eigen::Vector3<T>& p, const UClip& clip, double cableRadius, double weightLength,
                    double stiffness)
{
    using std::sqrt;
    const Eigen::Vector3<T> rel = p - toVec3<T>(clip.center);
    const Eigen::Vector3<T> fAxis = toVec3<T>(clip.forward);
    const Eigen::Vector3<T> uAxis = toVec3<T>(clip.openDir);
    const Eigen::Vector3<T> wAxis = toVec3<T>(clip.sideDir());

    const T f = rel.dot(fAxis);
    const T u = rel.dot(uAxis);
    const T w = rel.dot(wAxis);

    const T fClamped = clampScalar<T>(f, -clip.halfLength, clip.halfLength);
    const T uWallClamped = clampScalar<T>(u, 0.0, clip.height);
    const double wWall = 0.5 * clip.innerWidth + clip.wallRadius;
    const double contactR = clip.wallRadius + cableRadius;

    T energy(0.0);

    // Left and right rounded side walls
    for (double sideSign : {-1.0, 1.0})
    {
        const T df = f - fClamped;
        const T dw = w - T(sideSign * wWall);
        const T du = u - uWallClamped;
        const T dist = sqrt(df * df + dw * dw + du * du + T(1e-24));
        const T pen = T(contactR) - dist;
        if (pen > 0.0)
            energy += T(0.5 * stiffness * weightLength) * pen * pen;
    }

    // Rounded base plate spanning [-halfLength, halfLength] x [-wWall, wWall] at u = -wallRadius
    {
        const T wBaseClamped = clampScalar<T>(w, -wWall, wWall);
        const T df = f - fClamped;
        const T dw = w - wBaseClamped;
        const T du = u + T(clip.wallRadius);
        const T dist = sqrt(df * df + dw * dw + du * du + T(1e-24));
        const T pen = T(contactR) - dist;
        if (pen > 0.0)
            energy += T(0.5 * stiffness * weightLength) * pen * pen;
    }

    return energy;
}

// 3-point midpoint-rule quadrature penalty for cable segment [a, b] against a U-clip.
template <typename T>
T segmentUClipPenalty(const Eigen::Vector3<T>& a, const Eigen::Vector3<T>& b, const UClip& clip, double cableRadius,
                      double edgeLength, double stiffness)
{
    constexpr double kQuadS[3] = {1.0 / 6.0, 0.5, 5.0 / 6.0};
    const double wLen = edgeLength / 3.0;
    T total(0.0);
    for (double s : kQuadS)
    {
        const Eigen::Vector3<T> p = T(1.0 - s) * a + T(s) * b;
        total += pointUClipPenalty<T>(p, clip, cableRadius, wLen, stiffness);
    }
    return total;
}

// Returns true if point p lies inside the inner U-channel volume of `clip`.
inline bool isPointInsideUClip(const Vec3& p, const UClip& clip)
{
    const Vec3 rel = p - clip.center;
    const double f = rel.dot(clip.forward);
    const double u = rel.dot(clip.openDir);
    const double w = rel.dot(clip.sideDir());
    return std::abs(f) <= clip.halfLength && std::abs(w) <= 0.5 * clip.innerWidth + 1e-3 && u >= -1e-3 &&
           u <= clip.height;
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

    // Maximum penetration across all edge quadrature points and U-clips in meters (>= 0).
    double maxClipPenetration(const VecX& q) const;

private:
    const Rod& rod_;
    ContactScene scene_;
    TinyAD::ScalarFunction<kDofsPerNode, double, Eigen::Index> function_;
    std::vector<FrictionContact> frictionContacts_;
    double frictionEpsU_ = 1e-6;
};
