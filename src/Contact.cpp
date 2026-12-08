#include "Contact.h"

#include "CollisionStep.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace
{

// Nodes of a friction contact with the weight of each in the slipping position (node -1: unused).
std::array<std::pair<int, double>, 4> frictionStencil(const FrictionContact& c)
{
    return {{{c.nodeA, 1.0 - c.t}, {c.nodeB, c.t}, {c.nodeC, -(1.0 - c.u)}, {c.nodeD, -c.u}}};
}

// The position whose tangential change friction resists: the contact point on the cable,
// or for self-contact its position relative to the other strand.
Vec3 slipPosition(const FrictionContact& c, const VecX& q)
{
    Vec3 p = Vec3::Zero();
    for (const auto& [node, weight] : frictionStencil(c))
        if (node >= 0)
            p += weight * q.segment<3>(Rod::dofX(node));
    return p;
}

}  // namespace

namespace contact
{

ClipGeometry::ClipGeometry(const UClip& clip)
    : center(clip.center), wallRadius(clip.wallRadius), retracts(clip.retracts)
{
    const Vec3 f = clip.forward.normalized();
    const Vec3 u = (clip.openDir - clip.openDir.dot(f) * f).normalized();
    axes.row(0) = f.transpose();
    axes.row(1) = u.cross(f).transpose();
    axes.row(2) = u.transpose();

    // Mid-surfaces sit one plate radius behind the surfaces the cable touches.
    const double wWall = 0.5 * clip.innerWidth + wallRadius;
    const double uMid = 0.5 * (clip.wallHeight - wallRadius);
    const double uHalf = 0.5 * (clip.wallHeight + wallRadius);
    plates[0] = {Vec3(0.0, 0.0, -wallRadius), Vec3(clip.halfLength, wWall, 0.0)};
    plates[1] = {Vec3(0.0, -wWall, uMid), Vec3(clip.halfLength, 0.0, uHalf)};
    plates[2] = {Vec3(0.0, wWall, uMid), Vec3(clip.halfLength, 0.0, uHalf)};

    boundingRadius = Vec3(clip.halfLength, wWall, std::max(clip.wallHeight, wallRadius)).norm() + wallRadius;
}

double segmentPlateDistance(const Vec3& a, const Vec3& b, const Plate& plate)
{
    // The squared distance is convex along the segment: bisect on the sign of its slope.
    const Vec3 d = b - a;
    double lo = 0.0, hi = 1.0;
    for (int k = 0; k < 50; ++k)
    {
        const double mid = 0.5 * (lo + hi);
        if (plateOffset<double>(a + mid * d, plate).dot(d) > 0.0)
            hi = mid;
        else
            lo = mid;
    }
    const double inner = plateOffset<double>(a + 0.5 * (lo + hi) * d, plate).norm();
    return std::min({inner, plateOffset<double>(a, plate).norm(), plateOffset<double>(b, plate).norm()});
}

namespace
{

// Conservative advancement: `distance(alpha)` is the gap between a moving segment and a fixed
// solid, and no point of the segment moves more than `travel` over alpha in [0, 1]. Returns
// how far the segment can go while keeping at least a tenth of its initial gap.
template <typename DistanceFn>
double advance(const DistanceFn& distance, double travel, double alphaMax)
{
    const double d0 = distance(0.0);
    if (d0 > travel * alphaMax)
        return alphaMax;  // cannot reach the solid at all
    if (d0 <= 0.0)
        return alphaMax;  // already inside: let the penalty push it out

    const double minGap = 0.1 * d0;
    double alpha = 0.0;
    double d = d0;
    for (int k = 0; k < 1000; ++k)
    {
        alpha += 0.9 * (d - 0.5 * minGap) / travel;
        if (alpha >= alphaMax)
            return alphaMax;
        d = distance(alpha);
        if (d <= minGap)
            return alpha;
    }
    return alpha;
}

}  // namespace
}  // namespace contact

ContactEnergy::ContactEnergy(const Rod& rod, const ContactScene& scene)
    : rod_(rod),
      scene_(scene),
      self_(rod, scene.stiffness),
      function_(TinyAD::scalar_function<kDofsPerNode>(TinyAD::range(rod.numNodes())))
{
    function_.settings.n_threads = 1;

    // Normalize peg axes once.
    for (Peg& peg : scene_.pegs)
        peg.axis.normalize();

    for (const UClip& clip : scene_.clips)
        clipGeometry_.emplace_back(clip);

    for (RingClip& ring : scene_.rings)
        ring.axis.normalize();

    const Rod* r = &rod_;
    const ContactScene* sc = &scene_;
    const bool* active = &fixturesActive_;

    // One element per edge, covering all pegs and clips.
    if (!scene_.pegs.empty() || !clipGeometry_.empty())
    {
        const std::vector<contact::ClipGeometry>* clips = &clipGeometry_;
        function_.add_elements<2>(TinyAD::range(rod.numEdges()), [r, sc, active, clips](auto& element)
                                  -> TINYAD_SCALAR_TYPE(element)
        {
            using T = TINYAD_SCALAR_TYPE(element);
            const int e = static_cast<int>(element.handle);
            const Eigen::Vector3<T> a = element.variables(e).template head<3>();
            const Eigen::Vector3<T> b = element.variables(e + 1).template head<3>();
            const double radius = r->material().radius;
            const double length = r->restEdgeLength(e);

            T energy(0.0);
            if (*active)
                for (const Peg& peg : sc->pegs)
                    energy += contact::segmentPegPenalty<T>(a, b, peg, radius, length, sc->stiffness);
            for (const contact::ClipGeometry& clip : *clips)
                if (*active || !clip.retracts)
                    energy += contact::segmentClipPenalty<T>(a, b, clip, radius, length, sc->stiffness);
            return energy;
        });
    }

    // Segment-to-ring contact elements: one per (edge, ring) pair.
    if (!scene_.rings.empty())
    {
        const int numRings = static_cast<int>(scene_.rings.size());
        function_.add_elements<2>(TinyAD::range(rod.numEdges() * numRings), [r, sc, numRings](auto& element)
                                  -> TINYAD_SCALAR_TYPE(element)
        {
            using T = TINYAD_SCALAR_TYPE(element);
            const int idx = static_cast<int>(element.handle);
            const int e = idx / numRings;
            const Eigen::Vector3<T> a = element.variables(e).template head<3>();
            const Eigen::Vector3<T> b = element.variables(e + 1).template head<3>();
            return contact::segmentRingPenalty<T>(a, b, sc->rings[idx % numRings], r->material().radius,
                                                  r->restEdgeLength(e), sc->stiffness);
        });
    }

    // Node-to-board contact elements: one per node if board plane is enabled.
    if (scene_.board.enabled)
    {
        function_.add_elements<1>(TinyAD::range(rod.numNodes()), [r, sc](auto& element) -> TINYAD_SCALAR_TYPE(element)
        {
            using T = TINYAD_SCALAR_TYPE(element);
            const int i = static_cast<int>(element.handle);
            const Eigen::Vector3<T> x = element.variables(i).template head<3>();
            return contact::nodeBoardPenalty<T>(x, sc->board.z, r->material().radius, r->nodeLength(i), sc->stiffness);
        });
    }
}

double ContactEnergy::value(const VecX& q) const
{
    if (scene_.empty())
        return 0.0;
    double energy = function_.eval(q);
    if (scene_.selfContact)
        energy += self_.value(q);
    return energy;
}

void ContactEnergy::evalWithGradient(const VecX& q, double& energy, VecX& gradient) const
{
    if (scene_.empty())
    {
        energy = 0.0;
        gradient = VecX::Zero(q.size());
        return;
    }
    function_.eval_with_gradient(q, energy, gradient);
    if (scene_.selfContact)
        self_.addGradient(q, energy, gradient);
}

void ContactEnergy::evalWithHessian(const VecX& q, double& energy, VecX& gradient, SparseMat& hessian,
                                    bool projectHessian) const
{
    if (scene_.empty())
    {
        energy = 0.0;
        gradient = VecX::Zero(q.size());
        hessian.resize(q.size(), q.size());
        return;
    }

    if (projectHessian)
        function_.eval_with_hessian_proj(q, energy, gradient, hessian);
    else
        function_.eval_with_derivatives(q, energy, gradient, hessian);

    if (scene_.selfContact)
    {
        std::vector<Triplet> triplets;
        self_.addHessian(q, energy, gradient, triplets, projectHessian);
        SparseMat selfHessian(q.size(), q.size());
        selfHessian.setFromTriplets(triplets.begin(), triplets.end());
        hessian += selfHessian;
    }
}

double ContactEnergy::maxRingPenetration(const VecX& q) const
{
    double maxPen = 0.0;
    const double r = rod_.material().radius;
    for (const RingClip& ring : scene_.rings)
    {
        for (int e = 0; e < rod_.numEdges(); ++e)
        {
            const Vec3 a = q.segment<3>(Rod::dofX(e));
            const Vec3 b = q.segment<3>(Rod::dofX(e + 1));
            if (!contact::nearRing(a, b, ring, r))
                continue;
            const int n = 4 * contact::numRingSamples(rod_.restEdgeLength(e), ring, r);
            for (int k = 0; k <= n; ++k)
            {
                const double s = static_cast<double>(k) / n;
                const double d = contact::pointRingDistance<double>((1.0 - s) * a + s * b, ring);
                maxPen = std::max(maxPen, ring.wireRadius + r - d);
            }
        }
    }
    return maxPen;
}

double ContactEnergy::maxSelfPenetration(const VecX& q) const
{
    return scene_.selfContact ? self_.maxPenetration(q) : 0.0;
}

std::optional<double> ContactEnergy::threadedArcLength(const VecX& q, int ringIndex) const
{
    const RingClip& ring = scene_.rings[ringIndex];
    double arc = 0.0;
    for (int e = 0; e < rod_.numEdges(); ++e)
    {
        const Vec3 a = q.segment<3>(Rod::dofX(e)) - ring.center;
        const Vec3 b = q.segment<3>(Rod::dofX(e + 1)) - ring.center;
        const double za = a.dot(ring.axis);
        const double zb = b.dot(ring.axis);
        if ((za < 0.0) != (zb < 0.0))
        {
            const double s = za / (za - zb);
            if (((1.0 - s) * a + s * b).norm() < ring.ringRadius)
                return arc + s * rod_.restEdgeLength(e);
        }
        arc += rod_.restEdgeLength(e);
    }
    return std::nullopt;
}

double ContactEnergy::collisionFreeStep(const VecX& q, const VecX& dq) const
{
    double alpha = scene_.selfContact ? self_.collisionFreeStep(q, dq) : 1.0;
    const double r = rod_.material().radius;
    for (int e = 0; e < rod_.numEdges(); ++e)
    {
        const Vec3 a = q.segment<3>(Rod::dofX(e));
        const Vec3 b = q.segment<3>(Rod::dofX(e + 1));
        const Vec3 da = dq.segment<3>(Rod::dofX(e));
        const Vec3 db = dq.segment<3>(Rod::dofX(e + 1));
        const double travel = std::max(da.norm(), db.norm());
        if (travel == 0.0)
            continue;

        for (const Peg& peg : scene_.pegs)
        {
            if (!fixturesActive_)
                break;
            const auto gap = [&](double s)
            { return contact::segmentPegDistance<double>(a + s * da, b + s * db, peg) - peg.radius; };
            alpha = contact::advance(gap, travel, alpha);
        }
        for (const contact::ClipGeometry& clip : clipGeometry_)
        {
            if (!isActive(clip) || !contact::nearClip(a, b, clip, travel))
                continue;
            const Vec3 aL = clip.toLocal(a), bL = clip.toLocal(b);
            const Vec3 daL = clip.axes * da, dbL = clip.axes * db;
            for (const contact::Plate& plate : clip.plates)
            {
                const auto gap = [&](double s)
                { return contact::segmentPlateDistance(aL + s * daL, bL + s * dbL, plate) - clip.wallRadius; };
                alpha = contact::advance(gap, travel, alpha);
            }
        }
        for (const RingClip& ring : scene_.rings)
        {
            if (!contact::nearRing(a, b, ring, travel))
                continue;
            // Distance from the edge to the circle the wire follows: the closest of many samples,
            // minus half their spacing so that it never overestimates.
            const int n = contact::numRingSamples(rod_.restEdgeLength(e), ring, r);
            const auto distance = [&](double s)
            {
                const Vec3 a1 = a + s * da;
                const Vec3 b1 = b + s * db;
                double d = std::numeric_limits<double>::infinity();
                for (int k = 0; k <= n; ++k)
                {
                    const double w = static_cast<double>(k) / n;
                    d = std::min(d, contact::pointRingDistance<double>((1.0 - w) * a1 + w * b1, ring));
                }
                return d - 0.5 * (b1 - a1).norm() / n;
            };
            alpha = collisionFreeFraction(distance, travel, kSolidCore * (ring.wireRadius + r), alpha);
        }
    }
    return alpha;
}

double ContactEnergy::maxClipPenetration(const VecX& q) const
{
    double maxPen = 0.0;
    const double r = rod_.material().radius;
    for (const contact::ClipGeometry& clip : clipGeometry_)
    {
        if (!isActive(clip))
            continue;
        for (int e = 0; e < rod_.numEdges(); ++e)
        {
            const Vec3 a = q.segment<3>(Rod::dofX(e));
            const Vec3 b = q.segment<3>(Rod::dofX(e + 1));
            if (!contact::nearClip(a, b, clip, r))
                continue;
            for (const contact::Plate& plate : clip.plates)
            {
                const double dist = contact::segmentPlateDistance(clip.toLocal(a), clip.toLocal(b), plate);
                maxPen = std::max(maxPen, clip.wallRadius + r - dist);
            }
        }
    }
    return maxPen;
}

double ContactEnergy::clipSeatedFraction(const VecX& q, int clip) const
{
    const UClip& c = scene_.clips[clip];
    const contact::ClipGeometry& geometry = clipGeometry_[clip];

    // Split the channel into slices and count those the centerline passes through.
    constexpr int kSlices = 50;
    std::array<bool, kSlices> filled{};
    for (int e = 0; e < rod_.numEdges(); ++e)
    {
        const Vec3 a = geometry.toLocal(q.segment<3>(Rod::dofX(e)));
        const Vec3 b = geometry.toLocal(q.segment<3>(Rod::dofX(e + 1)));
        for (int k = 0; k < kSlices; ++k)
        {
            const double f = c.halfLength * (2.0 * (k + 0.5) / kSlices - 1.0);
            if ((a.x() - f) * (b.x() - f) > 0.0 || a.x() == b.x())
                continue;
            const Vec3 x = a + (f - a.x()) / (b.x() - a.x()) * (b - a);
            if (std::abs(x.y()) < 0.5 * c.innerWidth && x.z() > 0.0 && x.z() < c.wallHeight)
                filled[k] = true;
        }
    }
    return static_cast<double>(std::count(filled.begin(), filled.end(), true)) / kSlices;
}

double ContactEnergy::maxPegPenetration(const VecX& q) const
{
    double maxPen = 0.0;
    if (!fixturesActive_)
        return maxPen;
    const double r = rod_.material().radius;
    for (const Peg& peg : scene_.pegs)
    {
        for (int e = 0; e < rod_.numEdges(); ++e)
        {
            const Vec3 a = q.segment<3>(Rod::dofX(e));
            const Vec3 b = q.segment<3>(Rod::dofX(e + 1));
            const double dist = contact::segmentPegDistance<double>(a, b, peg);
            maxPen = std::max(maxPen, (peg.radius + r) - dist);
        }
    }
    return maxPen;
}

void ContactEnergy::updateFrictionState(const VecX& q, double dt)
{
    frictionContacts_.clear();
    frictionEpsU_ = std::max(1e-12, dt * scene_.frictionEpsV);

    if (!scene_.hasFriction() || dt <= 0.0)
        return;

    const double r = rod_.material().radius;

    // Active segment-to-peg friction contacts
    if (fixturesActive_ && scene_.pegFriction > 0.0)
    {
        for (const Peg& peg : scene_.pegs)
        {
            const Vec3 axis = peg.axis;
            for (int e = 0; e < rod_.numEdges(); ++e)
            {
                const Vec3 a = q.segment<3>(Rod::dofX(e));
                const Vec3 b = q.segment<3>(Rod::dofX(e + 1));

                const Vec3 ra = a - peg.center;
                const Vec3 rb = b - peg.center;
                const Vec3 da = ra - ra.dot(axis) * axis;
                const Vec3 db = rb - rb.dot(axis) * axis;
                const Vec3 de = db - da;

                const double eSq = de.squaredNorm();
                double t = 0.0;
                if (eSq > 1e-24)
                    t = std::clamp(-da.dot(de) / eSq, 0.0, 1.0);

                const Vec3 qPerp = da + t * de;
                const double dist = std::sqrt(qPerp.squaredNorm() + 1e-24);
                const double pen = (peg.radius + r) - dist;
                if (pen <= 0.0)
                    continue;

                const double lambda = scene_.stiffness * rod_.restEdgeLength(e) * pen;
                FrictionContact fc;
                fc.nodeA = e;
                fc.nodeB = e + 1;
                fc.t = t;
                fc.pRef = (1.0 - t) * a + t * b;
                fc.normal = (qPerp.squaredNorm() > 1e-24) ? Vec3(qPerp / dist) : Vec3::UnitX().eval();
                fc.muLambda = scene_.pegFriction * lambda;
                frictionContacts_.push_back(fc);
            }
        }
    }

    // Active segment-to-clip friction contacts, at the same samples as the penalty
    if (scene_.clipFriction > 0.0)
    {
        for (const contact::ClipGeometry& clip : clipGeometry_)
        {
            if (!isActive(clip))
                continue;
            for (int e = 0; e < rod_.numEdges(); ++e)
            {
                const Vec3 a = q.segment<3>(Rod::dofX(e));
                const Vec3 b = q.segment<3>(Rod::dofX(e + 1));
                if (!contact::nearClip(a, b, clip, r))
                    continue;

                const int n = contact::numClipSamples(rod_.restEdgeLength(e), r);
                for (int k = 0; k < n; ++k)
                {
                    const double s = (k + 0.5) / n;
                    const Vec3 p = (1.0 - s) * a + s * b;
                    for (const contact::Plate& plate : clip.plates)
                    {
                        const Vec3 offset = contact::plateOffset<double>(clip.toLocal(p), plate);
                        const double dist = offset.norm();
                        const double pen = clip.wallRadius + r - dist;
                        if (pen <= 0.0 || dist <= 0.0)
                            continue;

                        FrictionContact fc;
                        fc.nodeA = e;
                        fc.nodeB = e + 1;
                        fc.t = s;
                        fc.pRef = p;
                        fc.normal = clip.axes.transpose() * offset / dist;
                        fc.muLambda = scene_.clipFriction * scene_.stiffness * rod_.restEdgeLength(e) / n * pen;
                        frictionContacts_.push_back(fc);
                    }
                }
            }
        }
    }

    // Active segment-to-ring friction contacts, at the same samples as the penalty
    if (scene_.ringFriction > 0.0)
    {
        for (const RingClip& ring : scene_.rings)
        {
            for (int e = 0; e < rod_.numEdges(); ++e)
            {
                const Vec3 a = q.segment<3>(Rod::dofX(e));
                const Vec3 b = q.segment<3>(Rod::dofX(e + 1));
                if (!contact::nearRing(a, b, ring, r))
                    continue;

                const int n = contact::numRingSamples(rod_.restEdgeLength(e), ring, r);
                for (int k = 0; k < n; ++k)
                {
                    const double s = (k + 0.5) / n;
                    const Vec3 p = (1.0 - s) * a + s * b;
                    const double dist = contact::pointRingDistance<double>(p, ring);
                    const double pen = ring.wireRadius + r - dist;
                    if (pen <= 0.0)
                        continue;

                    // Normal: from the closest point of the wire's circle to the cable.
                    const Vec3 rel = p - ring.center;
                    const Vec3 radial = rel - rel.dot(ring.axis) * ring.axis;
                    const Vec3 onCircle = ring.center + ring.ringRadius * radial.normalized();

                    FrictionContact fc;
                    fc.nodeA = e;
                    fc.nodeB = e + 1;
                    fc.t = s;
                    fc.pRef = p;
                    fc.normal = (p - onCircle).normalized();
                    fc.muLambda = scene_.ringFriction * scene_.stiffness * rod_.restEdgeLength(e) / n * pen;
                    frictionContacts_.push_back(fc);
                }
            }
        }
    }

    // Active strand-to-strand friction contacts: resist the relative motion of the two points
    if (scene_.selfContact && scene_.selfFriction > 0.0)
    {
        for (const SelfContactPair& c : self_.findContacts(q))
        {
            FrictionContact fc;
            fc.nodeA = c.edgeA;
            fc.nodeB = c.edgeA + 1;
            fc.t = c.points.s;
            fc.nodeC = c.edgeB;
            fc.nodeD = c.edgeB + 1;
            fc.u = c.points.t;
            fc.pRef = slipPosition(fc, q);
            fc.normal = fc.pRef.normalized();
            fc.muLambda = scene_.selfFriction * self_.normalForce(c);
            frictionContacts_.push_back(fc);
        }
    }

    // Active node-to-board friction contacts
    if (scene_.board.enabled && scene_.boardFriction > 0.0)
    {
        for (int i = 0; i < rod_.numNodes(); ++i)
        {
            const Vec3 x = q.segment<3>(Rod::dofX(i));
            const double pen = (scene_.board.z + r) - x.z();
            if (pen <= 0.0)
                continue;

            const double lambda = scene_.stiffness * rod_.nodeLength(i) * pen;
            FrictionContact fc;
            fc.nodeA = i;
            fc.nodeB = -1;
            fc.t = 0.0;
            fc.pRef = x;
            fc.normal = Vec3::UnitZ();
            fc.muLambda = scene_.boardFriction * lambda;
            frictionContacts_.push_back(fc);
        }
    }
}

double ContactEnergy::frictionValue(const VecX& q) const
{
    double total = 0.0;
    const double epsU = frictionEpsU_;
    for (const FrictionContact& c : frictionContacts_)
    {
        const Vec3 dp = slipPosition(c, q) - c.pRef;
        const Vec3 dpT = dp - dp.dot(c.normal) * c.normal;
        const double s = std::sqrt(dpT.squaredNorm() + epsU * epsU);
        total += c.muLambda * (s - epsU);
    }
    return total;
}

void ContactEnergy::evalFrictionWithGradient(const VecX& q, double& energy, VecX& gradient) const
{
    energy = 0.0;
    gradient = VecX::Zero(q.size());

    const double epsU = frictionEpsU_;
    for (const FrictionContact& c : frictionContacts_)
    {
        const Vec3 dp = slipPosition(c, q) - c.pRef;
        const Vec3 dpT = dp - dp.dot(c.normal) * c.normal;
        const double s = std::sqrt(dpT.squaredNorm() + epsU * epsU);

        energy += c.muLambda * (s - epsU);
        const Vec3 gP = (c.muLambda / s) * dpT;
        for (const auto& [node, weight] : frictionStencil(c))
            if (node >= 0)
                gradient.segment<3>(Rod::dofX(node)) += weight * gP;
    }
}

void ContactEnergy::evalFrictionWithHessian(const VecX& q, double& energy, VecX& gradient, SparseMat& hessian) const
{
    energy = 0.0;
    gradient = VecX::Zero(q.size());
    hessian.resize(q.size(), q.size());
    if (frictionContacts_.empty())
        return;

    const double epsU = frictionEpsU_;

    std::vector<Triplet> triplets;
    triplets.reserve(frictionContacts_.size() * 36);

    for (const FrictionContact& c : frictionContacts_)
    {
        const Vec3 dp = slipPosition(c, q) - c.pRef;
        const Vec3 dpT = dp - dp.dot(c.normal) * c.normal;
        const double s2 = dpT.squaredNorm() + epsU * epsU;
        const double s = std::sqrt(s2);

        energy += c.muLambda * (s - epsU);
        const Vec3 gP = (c.muLambda / s) * dpT;
        const Mat3 PT = Mat3::Identity() - c.normal * c.normal.transpose();
        const Mat3 Hp = (c.muLambda / s) * (PT - (dpT * dpT.transpose()) / s2);

        const auto stencil = frictionStencil(c);
        for (const auto& [nodeI, weightI] : stencil)
        {
            if (nodeI < 0)
                continue;
            gradient.segment<3>(Rod::dofX(nodeI)) += weightI * gP;
            for (const auto& [nodeJ, weightJ] : stencil)
            {
                if (nodeJ < 0)
                    continue;
                for (int row = 0; row < 3; ++row)
                    for (int col = 0; col < 3; ++col)
                        triplets.emplace_back(Rod::dofX(nodeI) + row, Rod::dofX(nodeJ) + col,
                                              weightI * weightJ * Hp(row, col));
            }
        }
    }

    hessian.setFromTriplets(triplets.begin(), triplets.end());
}
