#include "Contact.h"

#include <algorithm>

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
      function_(TinyAD::scalar_function<kDofsPerNode>(TinyAD::range(rod.numNodes())))
{
    function_.settings.n_threads = 1;

    // Normalize peg axes once.
    for (Peg& peg : scene_.pegs)
        peg.axis.normalize();

    for (const UClip& clip : scene_.clips)
        clipGeometry_.emplace_back(clip);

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
    return function_.eval(q);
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
}

double ContactEnergy::collisionFreeStep(const VecX& q, const VecX& dq) const
{
    double alpha = 1.0;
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
    if (frictionContacts_.empty())
        return 0.0;

    double total = 0.0;
    const double epsU = frictionEpsU_;
    const double epsU2 = epsU * epsU;

    for (const FrictionContact& c : frictionContacts_)
    {
        const Vec3 xA = q.segment<3>(Rod::dofX(c.nodeA));
        const Vec3 p = (c.nodeB >= 0) ? ((1.0 - c.t) * xA + c.t * q.segment<3>(Rod::dofX(c.nodeB))) : xA;
        const Vec3 dp = p - c.pRef;
        const Vec3 dpT = dp - dp.dot(c.normal) * c.normal;
        const double s = std::sqrt(dpT.squaredNorm() + epsU2);
        total += c.muLambda * (s - epsU);
    }
    return total;
}

void ContactEnergy::evalFrictionWithGradient(const VecX& q, double& energy, VecX& gradient) const
{
    energy = 0.0;
    gradient = VecX::Zero(q.size());
    if (frictionContacts_.empty())
        return;

    const double epsU = frictionEpsU_;
    const double epsU2 = epsU * epsU;

    for (const FrictionContact& c : frictionContacts_)
    {
        const int dofA = Rod::dofX(c.nodeA);
        const Vec3 xA = q.segment<3>(dofA);
        const Vec3 p = (c.nodeB >= 0) ? ((1.0 - c.t) * xA + c.t * q.segment<3>(Rod::dofX(c.nodeB))) : xA;
        const Vec3 dp = p - c.pRef;
        const Vec3 dpT = dp - dp.dot(c.normal) * c.normal;
        const double s = std::sqrt(dpT.squaredNorm() + epsU2);

        energy += c.muLambda * (s - epsU);
        const Vec3 gP = (c.muLambda / s) * dpT;

        if (c.nodeB < 0)
        {
            gradient.segment<3>(dofA) += gP;
        }
        else
        {
            const int dofB = Rod::dofX(c.nodeB);
            gradient.segment<3>(dofA) += (1.0 - c.t) * gP;
            gradient.segment<3>(dofB) += c.t * gP;
        }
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
    const double epsU2 = epsU * epsU;

    std::vector<Triplet> triplets;
    triplets.reserve(frictionContacts_.size() * 36);

    auto addBlock3x3 = [&](int row0, int col0, const Mat3& block)
    {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                triplets.emplace_back(row0 + r, col0 + c, block(r, c));
    };

    for (const FrictionContact& c : frictionContacts_)
    {
        const int dofA = Rod::dofX(c.nodeA);
        const Vec3 xA = q.segment<3>(dofA);
        const Vec3 p = (c.nodeB >= 0) ? ((1.0 - c.t) * xA + c.t * q.segment<3>(Rod::dofX(c.nodeB))) : xA;
        const Vec3 dp = p - c.pRef;
        const Vec3 dpT = dp - dp.dot(c.normal) * c.normal;
        const double s2 = dpT.squaredNorm() + epsU2;
        const double s = std::sqrt(s2);

        energy += c.muLambda * (s - epsU);
        const Vec3 gP = (c.muLambda / s) * dpT;
        const Mat3 PT = Mat3::Identity() - c.normal * c.normal.transpose();
        const Mat3 Hp = (c.muLambda / s) * (PT - (dpT * dpT.transpose()) / s2);

        if (c.nodeB < 0)
        {
            gradient.segment<3>(dofA) += gP;
            addBlock3x3(dofA, dofA, Hp);
        }
        else
        {
            const int dofB = Rod::dofX(c.nodeB);
            const double wA = 1.0 - c.t;
            const double wB = c.t;
            gradient.segment<3>(dofA) += wA * gP;
            gradient.segment<3>(dofB) += wB * gP;
            addBlock3x3(dofA, dofA, (wA * wA) * Hp);
            addBlock3x3(dofA, dofB, (wA * wB) * Hp);
            addBlock3x3(dofB, dofA, (wB * wA) * Hp);
            addBlock3x3(dofB, dofB, (wB * wB) * Hp);
        }
    }

    hessian.setFromTriplets(triplets.begin(), triplets.end());
}
