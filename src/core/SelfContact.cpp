#include "SelfContact.h"

#include "CollisionStep.h"

#include <TinyAD/Scalar.hh>
#include <TinyAD/Utils/HessianProjection.hh>

#include <algorithm>
#include <array>
#include <limits>
#include <numbers>

namespace
{

struct Edge
{
    Vec3 x0, x1;
    Vec3 mid() const { return 0.5 * (x0 + x1); }
    double halfLength() const { return 0.5 * (x1 - x0).norm(); }
};

Edge edgeAt(const VecX& q, int e)
{
    return {q.segment<3>(Rod::dofX(e)), q.segment<3>(Rod::dofX(e + 1))};
}

// Distance of the bounding spheres: never more than the distance of the segments.
double sphereGap(const Edge& a, const Edge& b)
{
    return (a.mid() - b.mid()).norm() - a.halfLength() - b.halfLength();
}

double exactDistance(const Edge& a, const Edge& b)
{
    // A tiny regularization only keeps the 2x2 system solvable for parallel edges.
    constexpr double eps = 1e-10;
    const double la = 2.0 * a.halfLength(), lb = 2.0 * b.halfLength();
    const auto cp = selfcontact::closestPoints(a.x0, a.x1, b.x0, b.x1, la, lb, eps);
    return selfcontact::segmentDistance<double>(a.x0, a.x1, b.x0, b.x1, la, lb, cp, eps);
}

}  // namespace

selfcontact::ClosestPoints selfcontact::closestPoints(const Vec3& a0, const Vec3& a1, const Vec3& b0, const Vec3& b1,
                                                      double la, double lb, double regularization)
{
    const Vec3 ea = a1 - a0;
    const Vec3 eb = b1 - b0;
    const Vec3 w = a0 - b0;
    const double ra = regularization * la * la;
    const double rb = regularization * lb * lb;
    const double aa = ea.squaredNorm() + ra;
    const double bb = eb.squaredNorm() + rb;
    const double ab = ea.dot(eb);
    const double ca = 0.5 * ra - w.dot(ea);
    const double cb = 0.5 * rb + w.dot(eb);

    // Minimum over the whole plane; done if it lies inside the unit square.
    const double det = aa * bb - ab * ab;
    const double s = (ca * bb + ab * cb) / det;
    const double t = (cb * aa + ab * ca) / det;
    if (s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0)
        return {s, t, true, true};

    // Otherwise it is on one of the four sides: minimize along each and keep the best.
    ClosestPoints best;
    double bestValue = std::numeric_limits<double>::infinity();
    const auto consider = [&](double sTry, double tTry, bool sFree, bool tFree)
    {
        const double value = 0.5 * (aa * sTry * sTry + bb * tTry * tTry) - ab * sTry * tTry - ca * sTry - cb * tTry;
        if (value < bestValue)
        {
            bestValue = value;
            best = {sTry, tTry, sFree, tFree};
        }
    };
    for (double end : {0.0, 1.0})
    {
        const double tRaw = (cb + ab * end) / bb;
        consider(end, std::clamp(tRaw, 0.0, 1.0), false, tRaw > 0.0 && tRaw < 1.0);
        const double sRaw = (ca + ab * end) / aa;
        consider(std::clamp(sRaw, 0.0, 1.0), end, sRaw > 0.0 && sRaw < 1.0, false);
    }
    return best;
}

SelfContact::SelfContact(const Rod& rod, double stiffness) : rod_(rod), stiffness_(stiffness)
{
    const double minArc = std::numbers::pi * rod.material().radius;
    firstPartner_.resize(rod.numEdges());
    for (int e = 0; e < rod.numEdges(); ++e)
    {
        int partner = e + 2;
        double arc = (e + 1 < rod.numEdges()) ? rod.restEdgeLength(e + 1) : 0.0;
        while (partner < rod.numEdges() && arc < minArc)
            arc += rod.restEdgeLength(partner++);
        firstPartner_[e] = partner;
    }
}

double SelfContact::pairStiffness(int edgeA, int edgeB) const
{
    return stiffness_ * 0.5 * (rod_.restEdgeLength(edgeA) + rod_.restEdgeLength(edgeB));
}

double SelfContact::normalForce(const SelfContactPair& pair) const
{
    return pairStiffness(pair.edgeA, pair.edgeB) * pair.penetration;
}

std::vector<SelfContactPair> SelfContact::findContacts(const VecX& q) const
{
    const double diameter = 2.0 * rod_.material().radius;
    std::vector<SelfContactPair> contacts;
    for (int i = 0; i < rod_.numEdges(); ++i)
    {
        const Edge a = edgeAt(q, i);
        for (int j = firstPartner(i); j < rod_.numEdges(); ++j)
        {
            const Edge b = edgeAt(q, j);
            if (sphereGap(a, b) >= diameter)
                continue;

            const double la = rod_.restEdgeLength(i), lb = rod_.restEdgeLength(j);
            const auto cp = selfcontact::closestPoints(a.x0, a.x1, b.x0, b.x1, la, lb);
            const double pen =
                diameter - selfcontact::segmentDistance<double>(a.x0, a.x1, b.x0, b.x1, la, lb, cp);
            if (pen > 0.0)
                contacts.push_back({i, j, cp, pen});
        }
    }
    return contacts;
}

double SelfContact::value(const VecX& q) const
{
    double energy = 0.0;
    for (const SelfContactPair& c : findContacts(q))
        energy += 0.5 * pairStiffness(c.edgeA, c.edgeB) * c.penetration * c.penetration;
    return energy;
}

namespace
{

// Penalty of one pair as a TinyAD scalar in the 12 coordinates of its four nodes.
template <typename T>
T pairPenalty(const Rod& rod, const VecX& q, const SelfContactPair& c, double stiffness,
              const std::array<int, 4>& nodes)
{
    std::array<Eigen::Vector3<T>, 4> x;
    for (int n = 0; n < 4; ++n)
        for (int k = 0; k < 3; ++k)
            x[n][k] = T(q[Rod::dofX(nodes[n]) + k], 3 * n + k);

    const T distance = selfcontact::segmentDistance<T>(x[0], x[1], x[2], x[3], rod.restEdgeLength(c.edgeA),
                                                       rod.restEdgeLength(c.edgeB), c.points);
    const T pen = T(2.0 * rod.material().radius) - distance;
    return T(0.5 * stiffness) * pen * pen;
}

std::array<int, 4> pairNodes(const SelfContactPair& c)
{
    return {c.edgeA, c.edgeA + 1, c.edgeB, c.edgeB + 1};
}

}  // namespace

void SelfContact::addGradient(const VecX& q, double& energy, VecX& gradient) const
{
    using T = TinyAD::Double<12, /*with_hessian=*/false>;
    for (const SelfContactPair& c : findContacts(q))
    {
        const auto nodes = pairNodes(c);
        const T e = pairPenalty<T>(rod_, q, c, pairStiffness(c.edgeA, c.edgeB), nodes);
        energy += e.val;
        for (int n = 0; n < 4; ++n)
            gradient.segment<3>(Rod::dofX(nodes[n])) += e.grad.segment<3>(3 * n);
    }
}

void SelfContact::addHessian(const VecX& q, double& energy, VecX& gradient, std::vector<Triplet>& hessian,
                             bool projectHessian) const
{
    using T = TinyAD::Double<12>;
    for (const SelfContactPair& c : findContacts(q))
    {
        const auto nodes = pairNodes(c);
        T e = pairPenalty<T>(rod_, q, c, pairStiffness(c.edgeA, c.edgeB), nodes);
        if (projectHessian)
            TinyAD::project_positive_definite(e.Hess, 1e-9);

        energy += e.val;
        for (int n = 0; n < 4; ++n)
            gradient.segment<3>(Rod::dofX(nodes[n])) += e.grad.segment<3>(3 * n);
        for (int row = 0; row < 12; ++row)
            for (int col = 0; col < 12; ++col)
                hessian.emplace_back(Rod::dofX(nodes[row / 3]) + row % 3, Rod::dofX(nodes[col / 3]) + col % 3,
                                     e.Hess(row, col));
    }
}

double SelfContact::collisionFreeStep(const VecX& q, const VecX& dq) const
{
    const double core = kSolidCore * 2.0 * rod_.material().radius;
    double alpha = 1.0;
    for (int i = 0; i < rod_.numEdges(); ++i)
    {
        const Edge a = edgeAt(q, i);
        const Edge da = edgeAt(dq, i);
        for (int j = firstPartner(i); j < rod_.numEdges(); ++j)
        {
            // Only relative motion can bring the two together.
            const Edge db = edgeAt(dq, j);
            const Vec3 common = 0.5 * (da.mid() + db.mid());
            const double travel = std::max((da.x0 - common).norm(), (da.x1 - common).norm()) +
                                  std::max((db.x0 - common).norm(), (db.x1 - common).norm());
            const Edge b = edgeAt(q, j);
            if (travel == 0.0 || sphereGap(a, b) > alpha * travel + core)
                continue;

            const auto distance = [&](double s)
            { return exactDistance({a.x0 + s * da.x0, a.x1 + s * da.x1}, {b.x0 + s * db.x0, b.x1 + s * db.x1}); };
            alpha = collisionFreeFraction(distance, travel, core, alpha);
        }
    }
    return alpha;
}

double SelfContact::maxPenetration(const VecX& q) const
{
    const double diameter = 2.0 * rod_.material().radius;
    double maxPen = 0.0;
    for (int i = 0; i < rod_.numEdges(); ++i)
    {
        const Edge a = edgeAt(q, i);
        for (int j = firstPartner(i); j < rod_.numEdges(); ++j)
        {
            const Edge b = edgeAt(q, j);
            if (sphereGap(a, b) < diameter)
                maxPen = std::max(maxPen, diameter - exactDistance(a, b));
        }
    }
    return maxPen;
}
