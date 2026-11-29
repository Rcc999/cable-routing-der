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
