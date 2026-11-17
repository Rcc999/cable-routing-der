// Boundary condition checks on a small 3x3 system H * dx = -g with unknown 2 fixed:
//  1. apply() writes the fixed value, zeroFixed() clears the fixed gradient entry,
//  2. after masking, the fixed unknown gets dx = 0 and H stays symmetric,
//  3. the free unknowns get the same dx as solving the 2x2 system without unknown 2.

#include "Check.h"
#include "BoundaryConditions.h"

#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>

int main()
{
    // A symmetric positive definite H and some gradient g.
    Eigen::Matrix3d Hdense;
    Hdense << 4, 1, 2,
              1, 3, 1,
              2, 1, 5;
    const SparseMat H0 = Hdense.sparseView();
    const VecX g0 = Eigen::Vector3d(1.0, -2.0, 3.0);

    BoundaryConditions bc(3);
    bc.fixDof(2, 0.7);

    // 1. apply / zeroFixed
    VecX q = VecX::Zero(3);
    bc.apply(q);
    check(q[2] == 0.7 && q[0] == 0.0 && q[1] == 0.0, "apply: only unknown 2 is set to 0.7", q[2]);
    VecX g = g0;
    bc.zeroFixed(g);
    check(g[2] == 0.0 && g[0] == g0[0] && g[1] == g0[1], "zeroFixed: only g[2] is cleared", g[2]);

    // 2. mask and solve
    SparseMat H = H0;
    bc.maskHessian(H);
    const double asymmetry = (Eigen::Matrix3d(H) - Eigen::Matrix3d(H).transpose()).cwiseAbs().maxCoeff();
    check(asymmetry == 0.0, "masked H is symmetric", asymmetry);

    Eigen::SimplicialLDLT<SparseMat> solver(H);
    const VecX dx = solver.solve(-g);
    check(dx[2] == 0.0, "fixed unknown: dx = 0", dx[2]);

    // 3. same answer as the reduced 2x2 system
    const Eigen::Vector2d dxReduced = Hdense.topLeftCorner<2, 2>().ldlt().solve(-g0.head<2>());
    const double diff = (dx.head<2>() - dxReduced).cwiseAbs().maxCoeff();
    check(diff < 1e-14, "free unknowns match the 2x2 solve", diff);

    return testResult();
}
