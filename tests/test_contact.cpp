// Analytic peg & board contact energy checks:
//  1. outside the peg: energy and gradient are identically zero,
//  2. inside the peg (both interior segment closest point and endpoint closest point):
//     energy matches exact 1/2 k_c l pen^2,
//  3. below the board plane: energy matches exact 1/2 k_c l_node pen^2,
//  4. central finite-difference check of ContactEnergy gradient and Hessian.

#include "Check.h"
#include "core/Contact.h"

#include <cmath>
#include <random>

int main()
{
    const Material material;  // r = 1 mm
    const double r = material.radius;
    const int numNodes = 6;
    const double length = 0.05;
    Rod rod = Rod::straight(Vec3(0, 0, 0.01), Vec3(length, 0, 0.01), numNodes, material);

    ContactScene scene;
    scene.stiffness = 2e6;
    scene.board.enabled = true;
    scene.board.z = 0.0;

    Peg peg;
    peg.center = Vec3(0.025, 0.03, 0.01);
    peg.axis = Vec3::UnitZ();
    peg.radius = 0.015;
    scene.pegs.push_back(peg);

    const ContactEnergy contact(rod, scene);

    // 1. Clear of peg and board: energy and gradient are 0
    {
        double E = 0.0;
        VecX g;
        contact.evalWithGradient(rod.q, E, g);
        check(std::abs(E) < 1e-15, "clear of peg & board: energy is zero", E);
        check(g.cwiseAbs().maxCoeff() < 1e-15, "clear of peg & board: gradient is zero", g.cwiseAbs().maxCoeff());
        check(contact.maxPegPenetration(rod.q) == 0.0, "clear of peg: penetration is zero",
              contact.maxPegPenetration(rod.q));
    }

    // 2. Single segment intersecting peg at its midpoint (interior closest point t = 0.5)
    {
        ContactScene pegOnly;
        pegOnly.stiffness = 2e6;
        Peg p;
        p.center = Vec3(0.005, 0.012, 0.01);  // directly beside midpoint of edge 0 ([0,0] -> [0.01,0])
        p.axis = Vec3::UnitZ();
        p.radius = 0.015;  // dMin = 0.016, dist = 0.012 -> pen = 0.004
        pegOnly.pegs.push_back(p);

        const ContactEnergy cPeg(rod, pegOnly);
        const double l = rod.restEdgeLength(0);
        const double pen0 = (p.radius + r) - 0.012;
        // Edge 1 starts at (0.01, 0), distance to (0.005, 0.012) is hypot(0.005, 0.012) = 0.013 -> pen1 = 0.003
        const double pen1 = (p.radius + r) - std::hypot(0.005, 0.012);
        const double expected = 0.5 * pegOnly.stiffness * l * (pen0 * pen0 + pen1 * pen1);
        const double E = cPeg.value(rod.q);
        check(std::abs(E - expected) < 1e-11 * expected, "peg penetration: E = 1/2 k_c l pen^2 (rel. error)",
              std::abs(E - expected) / expected);
        check(std::abs(cPeg.maxPegPenetration(rod.q) - pen0) < 1e-12, "maxPegPenetration matches exact pen",
              std::abs(cPeg.maxPegPenetration(rod.q) - pen0));
    }

    // 3. Board plane penetration
    {
        ContactScene boardOnly;
        boardOnly.stiffness = 2e6;
        boardOnly.board.enabled = true;
        boardOnly.board.z = 0.0;
        const ContactEnergy cBoard(rod, boardOnly);

        VecX qLow = rod.q;
        const double zVal = 0.0004;  // penetrates z = r = 0.001 by 0.0006 m
        for (int i = 0; i < numNodes; ++i)
            qLow[Rod::dofX(i) + 2] = zVal;
        const double pen = r - zVal;
        const double expected = 0.5 * boardOnly.stiffness * length * pen * pen;
        const double E = cBoard.value(qLow);
        check(std::abs(E - expected) < 1e-12 * expected, "board penetration: E = 1/2 k_c L pen^2 (rel. error)",
              std::abs(E - expected) / expected);
    }

    // 4. Finite differences of ContactEnergy gradient and Hessian (active peg + board contact)
    {
        ContactScene active;
        active.stiffness = 1e6;
        active.board.enabled = true;
        active.board.z = 0.0105;  // board pushes nodes upward
        Peg p;
        p.center = Vec3(0.023, 0.011, 0.01);  // overlaps middle edges at interior t in (0, 1)
        p.axis = Vec3(0.1, -0.2, 1.0).normalized();  // tilted axis to test general 3D projection
        p.radius = 0.015;
        active.pegs.push_back(p);

        const ContactEnergy cActive(rod, active);
        std::mt19937 rng(99);
        std::uniform_real_distribution<double> noise(-0.0004, 0.0004);
        VecX q = rod.q;
        for (int i = 0; i < q.size(); ++i)
            q[i] += noise(rng);

        double E = 0.0;
        VecX g;
        SparseMat H;
        cActive.evalWithHessian(q, E, g, H, /*projectHessian=*/false);

        const double h = 1e-7;
        double gradError = 0.0, hessError = 0.0;
        for (int k = 0; k < q.size(); ++k)
        {
            VecX qp = q, qm = q;
            qp[k] += h;
            qm[k] -= h;

            const double fdGrad = (cActive.value(qp) - cActive.value(qm)) / (2.0 * h);
            gradError = std::max(gradError, std::abs(fdGrad - g[k]));

            double Ep, Em;
            VecX gp, gm;
            cActive.evalWithGradient(qp, Ep, gp);
            cActive.evalWithGradient(qm, Em, gm);
            const VecX fdCol = (gp - gm) / (2.0 * h);
            hessError = std::max(hessError, (fdCol - VecX(H.col(k))).cwiseAbs().maxCoeff());
        }

        const double gScale = g.cwiseAbs().maxCoeff();
        const double hScale = VecX(H.coeffs()).cwiseAbs().maxCoeff();
        check(E > 0.0, "FD test has active contact energy", E);
        check(gradError < 1e-6 * gScale, "contact FD gradient (error / max |g|)", gradError / gScale);
        check(hessError < 1e-4 * hScale, "contact FD Hessian (error / max |H|)", hessError / hScale);
    }

    return testResult();
}
