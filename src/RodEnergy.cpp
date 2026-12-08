#include "RodEnergy.h"

// Constructor: registers every elastic element with TinyAD.
// One TinyAD variable handle per node, each with 4 unknowns (x, y, z, theta).
RodEnergy::RodEnergy(const Rod& rod)
    : rod_(rod),
      function_(TinyAD::scalar_function<kDofsPerNode>(TinyAD::range(rod.numNodes())))
{
    // Rods are small, threading would cost more than it saves.
    function_.settings.n_threads = 1;

    const Rod* r = &rod_;

    // Stretch: one element per edge e, using nodes e and e+1.
    function_.add_elements<2>(TinyAD::range(rod.numEdges()), [r](auto& element) -> TINYAD_SCALAR_TYPE(element)
    {
        using T = TINYAD_SCALAR_TYPE(element);
        const Eigen::Index e = element.handle;
        const Eigen::Vector3<T> a = element.variables(e).template head<3>();
        const Eigen::Vector3<T> b = element.variables(e + 1).template head<3>();
        return energy::stretch<T>(a, b, r->restEdgeLength(static_cast<int>(e)), r->material().stretchStiffness());
    });

    // Bending: one element per interior node i = 1 .. N-2 using nodes i-1, i, i+1
    // (positions plus theta of edges i-1 and i when rest curvature is non-zero).
    function_.add_elements<3>(TinyAD::range(rod.numNodes() - 2), [r](auto& element) -> TINYAD_SCALAR_TYPE(element)
    {
        using T = TINYAD_SCALAR_TYPE(element);
        const int i = static_cast<int>(element.handle) + 1;
        const auto vPrev = element.variables(i - 1);
        const auto vCurr = element.variables(i);
        const auto vNext = element.variables(i + 1);
        const Eigen::Vector3<T> a = vPrev.template head<3>();
        const Eigen::Vector3<T> b = vCurr.template head<3>();
        const Eigen::Vector3<T> c = vNext.template head<3>();
        const T theta0 = vPrev[3];
        const T theta1 = vCurr[3];
        return energy::bend<T>(a, b, c, theta0, theta1, r->refTangent(i - 1), r->refTangent(i),
                               r->refDirector(i - 1), r->refDirector(i), r->restCurvature(i), r->nodeLength(i),
                               r->material().bendStiffness());
    });

    // Twisting: one element per interior node i = 1 .. N-2 using nodes i-1, i, i+1
    // (positions of all three nodes, plus theta of edges i-1 and i).
    function_.add_elements<3>(TinyAD::range(rod.numNodes() - 2), [r](auto& element) -> TINYAD_SCALAR_TYPE(element)
    {
        using T = TINYAD_SCALAR_TYPE(element);
        const int i = static_cast<int>(element.handle) + 1;
        const auto vPrev = element.variables(i - 1);
        const auto vCurr = element.variables(i);
        const auto vNext = element.variables(i + 1);
        const Eigen::Vector3<T> a = vPrev.template head<3>();
        const Eigen::Vector3<T> b = vCurr.template head<3>();
        const Eigen::Vector3<T> c = vNext.template head<3>();
        const T theta0 = vPrev[3];
        const T theta1 = vCurr[3];
        return energy::twist<T>(a, b, c, theta0, theta1, r->refTangent(i - 1), r->refTangent(i),
                                r->refDirector(i - 1), r->refDirector(i), r->refTwist(i), r->nodeLength(i),
                                r->material().twistStiffness());
    });
}

double RodEnergy::value(const VecX& q) const
{
    return function_.eval(q);
}

double RodEnergy::stretchValue(const VecX& q) const
{
    double sum = 0.0;
    const double ks = rod_.material().stretchStiffness();
    for (int e = 0; e < rod_.numEdges(); ++e)
    {
        const Vec3 a = q.segment<3>(Rod::dofX(e));
        const Vec3 b = q.segment<3>(Rod::dofX(e + 1));
        sum += energy::stretch<double>(a, b, rod_.restEdgeLength(e), ks);
    }
    return sum;
}

double RodEnergy::bendValue(const VecX& q) const
{
    double sum = 0.0;
    const double B = rod_.material().bendStiffness();
    for (int i = 1; i < rod_.numNodes() - 1; ++i)
    {
        const Vec3 a = q.segment<3>(Rod::dofX(i - 1));
        const Vec3 b = q.segment<3>(Rod::dofX(i));
        const Vec3 c = q.segment<3>(Rod::dofX(i + 1));
        sum += energy::bend<double>(a, b, c, q[Rod::dofTheta(i - 1)], q[Rod::dofTheta(i)], rod_.refTangent(i - 1),
                                    rod_.refTangent(i), rod_.refDirector(i - 1), rod_.refDirector(i),
                                    rod_.restCurvature(i), rod_.nodeLength(i), B);
    }
    return sum;
}

double RodEnergy::twistValue(const VecX& q) const
{
    double sum = 0.0;
    const double beta = rod_.material().twistStiffness();
    for (int i = 1; i < rod_.numNodes() - 1; ++i)
    {
        const Vec3 a = q.segment<3>(Rod::dofX(i - 1));
        const Vec3 b = q.segment<3>(Rod::dofX(i));
        const Vec3 c = q.segment<3>(Rod::dofX(i + 1));
        sum += energy::twist<double>(a, b, c, q[Rod::dofTheta(i - 1)], q[Rod::dofTheta(i)], rod_.refTangent(i - 1),
                                     rod_.refTangent(i), rod_.refDirector(i - 1), rod_.refDirector(i),
                                     rod_.refTwist(i), rod_.nodeLength(i), beta);
    }
    return sum;
}

void RodEnergy::evalWithGradient(const VecX& q, double& energy, VecX& gradient) const
{
    function_.eval_with_gradient(q, energy, gradient);
}

void RodEnergy::evalWithHessian(const VecX& q, double& energy, VecX& gradient, SparseMat& hessian,
                                bool projectHessian) const
{
    if (projectHessian)
        function_.eval_with_hessian_proj(q, energy, gradient, hessian);
    else
        function_.eval_with_derivatives(q, energy, gradient, hessian);
}
