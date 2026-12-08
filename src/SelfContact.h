#pragma once

#include "Rod.h"

#include <cmath>
#include <vector>

// Contact of the cable with itself (loops, knots).
//
// Two edges touch when their centerlines come closer than one cable diameter 2r. Each touching
// pair gets the same quadratic penalty as the pegs, 1/2 k l pen^2 with pen = 2r - distance and
// l the mean rest length of the two edges.
namespace selfcontact
{

// Parameters s, t in [0, 1] of the closest points a0 + s (a1 - a0) and b0 + t (b1 - b0).
// `sFree` / `tFree` are false where the closest point is an end of the segment.
struct ClosestPoints
{
    double s = 0.5;
    double t = 0.5;
    bool sFree = true;
    bool tFree = true;
};

// For parallel edges the closest points are not unique: the smallest rotation makes them jump
// from one end to the other, and the contact force with them, which stalls Newton. So we
// minimize   |p(s) - p(t)|^2 + eps (la^2 (s - 1/2)^2 + lb^2 (t - 1/2)^2)
// instead, which has exactly one minimum and picks the middle of the overlap when parallel.
// The extra term raises the distance by at most eps (la^2 + lb^2) / (8 distance).
constexpr double kParallelRegularization = 1e-3;

ClosestPoints closestPoints(const Vec3& a0, const Vec3& a1, const Vec3& b0, const Vec3& b1, double la, double lb,
                            double regularization = kParallelRegularization);

// Regularized distance between two segments. `cp` only says which of s and t are free; those are
// solved for again in T, so that the derivatives account for the closest points moving.
template <typename T>
T segmentDistance(const Eigen::Vector3<T>& a0, const Eigen::Vector3<T>& a1, const Eigen::Vector3<T>& b0,
                  const Eigen::Vector3<T>& b1, double la, double lb, const ClosestPoints& cp,
                  double regularization = kParallelRegularization)
{
    using std::sqrt;
    const Eigen::Vector3<T> ea = a1 - a0;
    const Eigen::Vector3<T> eb = b1 - b0;
    const Eigen::Vector3<T> w = a0 - b0;
    const double ra = regularization * la * la;
    const double rb = regularization * lb * lb;

    const T aa = ea.squaredNorm() + T(ra);
    const T bb = eb.squaredNorm() + T(rb);
    const T ab = ea.dot(eb);
    const T ca = T(0.5 * ra) - w.dot(ea);
    const T cb = T(0.5 * rb) + w.dot(eb);

    T s(cp.s), t(cp.t);
    if (cp.sFree && cp.tFree)
    {
        const T det = aa * bb - ab * ab;
        s = (ca * bb + ab * cb) / det;
        t = (cb * aa + ab * ca) / det;
    }
    else if (cp.sFree)
        s = (ca + ab * t) / aa;
    else if (cp.tFree)
        t = (cb + ab * s) / bb;

    const Eigen::Vector3<T> delta = w + s * ea - t * eb;
    const T ds = s - T(0.5);
    const T dt = t - T(0.5);
    return sqrt(delta.squaredNorm() + T(ra) * ds * ds + T(rb) * dt * dt + T(1e-24));
}

}  // namespace selfcontact

// One touching pair of edges.
struct SelfContactPair
{
    int edgeA = 0;
    int edgeB = 0;
    selfcontact::ClosestPoints points;
    double penetration = 0.0;  // 2r - distance > 0 [m]
};

// Self-contact penalty of a rod. Which edges touch changes all the time, so the pairs are
// searched again in every evaluation and only those are differentiated and assembled:
// the Hessian stays as sparse as the rod's, plus one block per contact.
class SelfContact
{
public:
    SelfContact(const Rod& rod, double stiffness);

    std::vector<SelfContactPair> findContacts(const VecX& q) const;

    double value(const VecX& q) const;

    // Add energy and derivatives to what is already in the arguments.
    void addGradient(const VecX& q, double& energy, VecX& gradient) const;
    void addHessian(const VecX& q, double& energy, VecX& gradient, std::vector<Triplet>& hessian,
                    bool projectHessian) const;

    // Normal force of a pair [N].
    double normalForce(const SelfContactPair& pair) const;

    // Largest alpha in [0, 1] for which moving from q to q + alpha * dq lets no strand pass
    // through another one.
    double collisionFreeStep(const VecX& q, const VecX& dq) const;

    // Largest overlap of two strands [m], using the exact distance.
    double maxPenetration(const VecX& q) const;

private:
    // First edge after `edge` that can touch it. A cable cannot bend tighter than its own
    // radius, so it needs an arc of at least pi * r to come back to itself.
    int firstPartner(int edge) const { return firstPartner_[edge]; }

    double pairStiffness(int edgeA, int edgeB) const;

    const Rod& rod_;
    double stiffness_;
    std::vector<int> firstPartner_;
};
