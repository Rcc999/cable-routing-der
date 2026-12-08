#include "Contact.h"

#include <algorithm>

ContactEnergy::ContactEnergy(const Rod& rod, const ContactScene& scene)
    : rod_(rod),
      scene_(scene),
      function_(TinyAD::scalar_function<kDofsPerNode>(TinyAD::range(rod.numNodes())))
{
    function_.settings.n_threads = 1;

    // Normalize peg axes and orthonormalize U-clip frames once.
    for (Peg& peg : scene_.pegs)
        peg.axis.normalize();
    for (UClip& clip : scene_.clips)
    {
        clip.forward.normalize();
        clip.openDir = (clip.openDir - clip.openDir.dot(clip.forward) * clip.forward).normalized();
    }

    const Rod* r = &rod_;
    const ContactScene* sc = &scene_;

    // Segment-to-peg contact elements: one per (edge, peg) pair.
    if (!scene_.pegs.empty())
    {
        const int numEdges = rod.numEdges();
        const int numPegs = static_cast<int>(scene_.pegs.size());
        function_.add_elements<2>(TinyAD::range(numEdges * numPegs), [r, sc, numPegs](auto& element)
                                  -> TINYAD_SCALAR_TYPE(element)
        {
            using T = TINYAD_SCALAR_TYPE(element);
            const int idx = static_cast<int>(element.handle);
            const int e = idx / numPegs;
            const int p = idx % numPegs;
            const Eigen::Vector3<T> a = element.variables(e).template head<3>();
            const Eigen::Vector3<T> b = element.variables(e + 1).template head<3>();
            return contact::segmentPegPenalty<T>(a, b, sc->pegs[p], r->material().radius, r->restEdgeLength(e),
                                                 sc->stiffness);
        });
    }

    // Segment-to-U-clip contact elements: one per (edge, clip) pair.
    if (!scene_.clips.empty())
    {
        const int numEdges = rod.numEdges();
        const int numClips = static_cast<int>(scene_.clips.size());
        function_.add_elements<2>(TinyAD::range(numEdges * numClips), [r, sc, numClips](auto& element)
                                  -> TINYAD_SCALAR_TYPE(element)
        {
            using T = TINYAD_SCALAR_TYPE(element);
            const int idx = static_cast<int>(element.handle);
            const int e = idx / numClips;
            const int c = idx % numClips;
            const Eigen::Vector3<T> a = element.variables(e).template head<3>();
            const Eigen::Vector3<T> b = element.variables(e + 1).template head<3>();
            return contact::segmentUClipPenalty<T>(a, b, sc->clips[c], r->material().radius, r->restEdgeLength(e),
                                                   sc->stiffness);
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

double ContactEnergy::maxPegPenetration(const VecX& q) const
{
    double maxPen = 0.0;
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

double ContactEnergy::maxClipPenetration(const VecX& q) const
{
    double maxPen = 0.0;
    const double r = rod_.material().radius;
    constexpr double kQuadS[3] = {1.0 / 6.0, 0.5, 5.0 / 6.0};

    for (const UClip& clip : scene_.clips)
    {
        const Vec3 fAxis = clip.forward;
        const Vec3 uAxis = clip.openDir;
        const Vec3 wAxis = clip.sideDir();
        const double wWall = 0.5 * clip.innerWidth + clip.wallRadius;
        const double contactR = clip.wallRadius + r;

        for (int e = 0; e < rod_.numEdges(); ++e)
        {
            const Vec3 a = q.segment<3>(Rod::dofX(e));
            const Vec3 b = q.segment<3>(Rod::dofX(e + 1));
            for (double s : kQuadS)
            {
                const Vec3 p = (1.0 - s) * a + s * b;
                const Vec3 rel = p - clip.center;
                const double f = rel.dot(fAxis);
                const double u = rel.dot(uAxis);
                const double w = rel.dot(wAxis);
                const double fC = std::clamp(f, -clip.halfLength, clip.halfLength);
                const double uC = std::clamp(u, 0.0, clip.height);

                for (double sideSign : {-1.0, 1.0})
                {
                    const double d = std::sqrt((f - fC) * (f - fC) + (w - sideSign * wWall) * (w - sideSign * wWall) +
                                               (u - uC) * (u - uC) + 1e-24);
                    maxPen = std::max(maxPen, contactR - d);
                }

                const double wBaseC = std::clamp(w, -wWall, wWall);
                const double dBase = std::sqrt((f - fC) * (f - fC) + (w - wBaseC) * (w - wBaseC) +
                                               (u + clip.wallRadius) * (u + clip.wallRadius) + 1e-24);
                maxPen = std::max(maxPen, contactR - dBase);
            }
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
    if (scene_.pegFriction > 0.0 && !scene_.pegs.empty())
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

    // Active segment-to-U-clip friction contacts (matching the 3-point quadrature penalty)
    if (scene_.clipFriction > 0.0 && !scene_.clips.empty())
    {
        constexpr double kQuadS[3] = {1.0 / 6.0, 0.5, 5.0 / 6.0};
        for (const UClip& clip : scene_.clips)
        {
            const Vec3 fAxis = clip.forward;
            const Vec3 uAxis = clip.openDir;
            const Vec3 wAxis = clip.sideDir();
            const double wWall = 0.5 * clip.innerWidth + clip.wallRadius;
            const double contactR = clip.wallRadius + r;

            for (int e = 0; e < rod_.numEdges(); ++e)
            {
                const Vec3 a = q.segment<3>(Rod::dofX(e));
                const Vec3 b = q.segment<3>(Rod::dofX(e + 1));
                const double wLen = rod_.restEdgeLength(e) / 3.0;

                for (double s : kQuadS)
                {
                    const Vec3 p = (1.0 - s) * a + s * b;
                    const Vec3 rel = p - clip.center;
                    const double f = rel.dot(fAxis);
                    const double u = rel.dot(uAxis);
                    const double w = rel.dot(wAxis);
                    const double fC = std::clamp(f, -clip.halfLength, clip.halfLength);
                    const double uC = std::clamp(u, 0.0, clip.height);

                    auto pushPlateContact = [&](double df, double dw, double du)
                    {
                        const double dist = std::sqrt(df * df + dw * dw + du * du + 1e-24);
                        const double pen = contactR - dist;
                        if (pen <= 0.0)
                            return;
                        const Vec3 nVec = df * fAxis + dw * wAxis + du * uAxis;
                        const Vec3 normal = (nVec.squaredNorm() > 1e-24) ? Vec3(nVec / dist) : uAxis;
                        FrictionContact fc;
                        fc.nodeA = e;
                        fc.nodeB = e + 1;
                        fc.t = s;
                        fc.pRef = p;
                        fc.normal = normal;
                        fc.muLambda = scene_.clipFriction * scene_.stiffness * wLen * pen;
                        frictionContacts_.push_back(fc);
                    };

                    for (double sideSign : {-1.0, 1.0})
                        pushPlateContact(f - fC, w - sideSign * wWall, u - uC);

                    const double wBaseC = std::clamp(w, -wWall, wWall);
                    pushPlateContact(f - fC, w - wBaseC, u + clip.wallRadius);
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
