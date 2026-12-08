#include "Contact.h"

#include <algorithm>

ContactEnergy::ContactEnergy(const Rod& rod, const ContactScene& scene)
    : rod_(rod),
      scene_(scene),
      function_(TinyAD::scalar_function<kDofsPerNode>(TinyAD::range(rod.numNodes())))
{
    function_.settings.n_threads = 1;

    // Normalize peg axes once.
    for (Peg& peg : scene_.pegs)
        peg.axis.normalize();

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
