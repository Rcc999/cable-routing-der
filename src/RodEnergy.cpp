#include "RodEnergy.h"

// Constructor: registers every element with TinyAD.
// One TinyAD variable handle per node so each with 4 unknowns (x, y, z, theta).
RodEnergy::RodEnergy(const Rod& rod)
    : rod_(rod),
      function_(TinyAD::scalar_function<kDofsPerNode>(TinyAD::range(rod.numNodes())))
{
    // Rods are small, threading would cost more than it saves.
    function_.settings.n_threads = 1;

    const Rod* r = &rod_;

    // Stretch: one element per edge e, using nodes e and e+1.
    // TinyAD calls this lambda with T = its autodiff type to get derivatives.
    function_.add_elements<2>(TinyAD::range(rod.numEdges()), [r](auto& element) -> TINYAD_SCALAR_TYPE(element)
    {
        using T = TINYAD_SCALAR_TYPE(element);
        const Eigen::Index e = element.handle;
        const Eigen::Vector3<T> a = element.variables(e).template head<3>();      //  node e
        const Eigen::Vector3<T> b = element.variables(e + 1).template head<3>();  //  node e+1
        return energy::stretch<T>(a, b, r->restEdgeLength(static_cast<int>(e)), r->material().stretchStiffness());
    });
}

double RodEnergy::value(const VecX& q) const
{
    return function_.eval(q);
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
