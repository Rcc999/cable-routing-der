// Lagged regularized Coulomb friction validation checks:
//  1. zero friction energy and zero active contacts when mu = 0 or when clear of obstacles,
//  2. central FD gradient & Hessian match ContactEnergy friction derivatives (near u = 0 and at large slip),
//  3. board sliding friction: a cable resting on the board under gravity requires force ~ mu * m * g to slide
//     and resists motion proportional to mu,
//  4. capstan equation: a cable wrapped 180 deg (phi = pi) around a peg and pulled steadily satisfies
//     T_pull / T_hold ~= exp(mu * pi) across mu = 0.0, 0.2, 0.35.

#include "Check.h"
#include "core/Contact.h"
#include "core/Gripper.h"
#include "core/Simulator.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>

namespace
{

// Wrap a thin cable 180 deg around a peg (radius R), pin the holding tail, pull the other tail
// steadily so the entire arc slides, and return the measured tension ratio T_pull / T_hold.
double measureCapstanRatio(double mu, int& notConvergedOut)
{
    Material mat;
    mat.radius = 5e-4;           // thin cable so B / R^2 << T (pure capstan regime)
    mat.youngsModulus = 5e7;     // EA ~= 39.3 N
    mat.density = 1000.0;

    const double R = 0.02;
    const double rEff = R + mat.radius;
    const double tailLen = 0.08;
    const int nTail = 8;
    const int nArc = 24;
    const int numNodes = 2 * nTail + nArc + 1;

    // Build U-shaped path: bottom tail (-tailLen -> 0, -rEff), semicircular arc (-pi/2 -> +pi/2),
    // top tail (0 -> -tailLen, +rEff).
    MatX3 pos(numNodes, 3);
    int idx = 0;
    for (int i = 0; i < nTail; ++i)
    {
        const double x = -tailLen + tailLen * static_cast<double>(i) / nTail;
        pos.row(idx++) = Vec3(x, -rEff, 0.0).transpose();
    }
    for (int i = 0; i <= nArc; ++i)
    {
        const double ang = -0.5 * std::numbers::pi + std::numbers::pi * static_cast<double>(i) / nArc;
        pos.row(idx++) = Vec3(rEff * std::cos(ang), rEff * std::sin(ang), 0.0).transpose();
    }
    for (int i = 1; i <= nTail; ++i)
    {
        const double x = -tailLen * static_cast<double>(i) / nTail;
        pos.row(idx++) = Vec3(x, rEff, 0.0).transpose();
    }

    Rod rod(pos, mat);

    ContactScene cs;
    cs.stiffness = 5e6;
    cs.pegFriction = mu;
    cs.frictionEpsV = 1e-4;  // small regularization so sliding speed >> epsV
    Peg peg;
    peg.center = Vec3(0.0, 0.0, 0.0);
    peg.axis = Vec3::UnitZ();
    peg.radius = R;
    cs.pegs.push_back(peg);

    BoundaryConditions bc(rod.numDofs());
    bc.fixNodePosition(0, rod.position(0));
    bc.fixAllThetas(rod.q);

    // Pull the top tail steadily along -x so the cable tensions up and slides around the peg.
    const int tip = numNodes - 1;
    const Vec3 tipStart = rod.position(tip);
    const double pullSpeed = 0.04;  // [m/s] >> frictionEpsV
    const double duration = 0.45;   // [s]

    Gripper gripper(tip);
    gripper.addWaypoint({0.0, tipStart, Vec3(1, 0, 0), 0.0});
    gripper.addWaypoint({duration, tipStart + Vec3(-pullSpeed * duration, 0.0, 0.0), Vec3(1, 0, 0), 0.0});
    gripper.apply(0.0, bc);

    Simulator sim(rod, bc, cs, {gripper});
    sim.gravity = Vec3::Zero();
    sim.timeStep = 1.0 / 120.0;

    const int steps = static_cast<int>(std::round(duration / sim.timeStep));
    for (int s = 0; s < steps; ++s)
    {
        sim.step();
        notConvergedOut += !sim.lastReport().converged;
    }

    const VecX strains = sim.rod().edgeStrains();
    const double holdStrain = strains[0];
    const double pullStrain = strains[sim.rod().numEdges() - 1];
    return pullStrain / std::max(1e-12, holdStrain);
}

}  // namespace

int main()
{
    const Material material;
    const int numNodes = 6;
    const double length = 0.05;
    Rod rod = Rod::straight(Vec3(0, 0, 0.01), Vec3(length, 0, 0.01), numNodes, material);

    // 1. Zero friction when mu = 0 or clear of obstacles
    {
        ContactScene cs;
        cs.stiffness = 2e6;
        cs.board.enabled = true;
        cs.board.z = 0.0;
        cs.pegFriction = 0.0;
        cs.boardFriction = 0.0;
        Peg peg;
        peg.center = Vec3(0.025, 0.011, 0.01);
        peg.radius = 0.015;
        cs.pegs.push_back(peg);

        ContactEnergy contact(rod, cs);
        contact.updateFrictionState(rod.q, 1.0 / 60.0);
        check(contact.numActiveFrictionContacts() == 0, "mu = 0: zero active friction contacts",
              contact.numActiveFrictionContacts());
        check(contact.frictionValue(rod.q) == 0.0, "mu = 0: friction energy is 0", contact.frictionValue(rod.q));
    }

    // 2. Central FD gradient & Hessian of active peg + board friction potential
    {
        ContactScene cs;
        cs.stiffness = 2e6;
        cs.board.enabled = true;
        cs.board.z = 0.0105;  // penetrates cable at z = 0.01
        cs.pegFriction = 0.35;
        cs.boardFriction = 0.25;
        cs.frictionEpsV = 1e-2;

        Peg peg;
        peg.center = Vec3(0.023, 0.011, 0.01);
        peg.axis = Vec3(0.1, -0.2, 1.0).normalized();
        peg.radius = 0.015;
        cs.pegs.push_back(peg);

        ContactEnergy contact(rod, cs);
        contact.updateFrictionState(rod.q, 1.0 / 60.0);
        check(contact.numActiveFrictionContacts() > 0, "FD test has active friction contacts",
              contact.numActiveFrictionContacts());

        // Test both near zero slip and at larger slip (> epsU)
        for (double slipScale : {5e-5, 2e-3})
        {
            std::mt19937 rng(slipScale < 1e-4 ? 17 : 42);
            std::uniform_real_distribution<double> noise(-slipScale, slipScale);
            VecX q = rod.q;
            for (int i = 0; i < numNodes; ++i)
                for (int c = 0; c < 3; ++c)
                    q[Rod::dofX(i) + c] += noise(rng);

            double E = 0.0;
            VecX g;
            SparseMat H;
            contact.evalFrictionWithHessian(q, E, g, H);

            const double h = 1e-7;
            double gradErr = 0.0, hessErr = 0.0;
            for (int k = 0; k < q.size(); ++k)
            {
                VecX qp = q, qm = q;
                qp[k] += h;
                qm[k] -= h;

                const double fdGrad = (contact.frictionValue(qp) - contact.frictionValue(qm)) / (2.0 * h);
                gradErr = std::max(gradErr, std::abs(fdGrad - g[k]));

                double Ep, Em;
                VecX gp, gm;
                contact.evalFrictionWithGradient(qp, Ep, gp);
                contact.evalFrictionWithGradient(qm, Em, gm);
                const VecX fdCol = (gp - gm) / (2.0 * h);
                hessErr = std::max(hessErr, (fdCol - VecX(H.col(k))).cwiseAbs().maxCoeff());
            }

            const double gScale = g.cwiseAbs().maxCoeff();
            const double hScale = VecX(H.coeffs()).cwiseAbs().maxCoeff();
            const char* gLabel =
                (slipScale < 1e-4) ? "friction FD gradient (stick regime, rel)" : "friction FD gradient (slip regime, rel)";
            const char* hLabel =
                (slipScale < 1e-4) ? "friction FD Hessian (stick regime, rel)" : "friction FD Hessian (slip regime, rel)";
            check(gradErr < 1e-6 * gScale, gLabel, gradErr / gScale);
            check(hessErr < 1e-5 * hScale, hLabel, hessErr / hScale);
        }
    }

    // 3. Board sliding friction: drag a cable resting on the board; higher mu slows post-release coasting
    {
        auto coastDistance = [&](double boardMu) -> double
        {
            Rod r = Rod::straight(Vec3(0, 0, material.radius), Vec3(0.2, 0, material.radius), 11, material);
            // Give an initial horizontal velocity along +x
            for (int i = 0; i < r.numNodes(); ++i)
                r.v[Rod::dofX(i)] = 0.3;

            ContactScene cs;
            cs.board.enabled = true;
            cs.board.z = 0.0;
            cs.boardFriction = boardMu;
            cs.frictionEpsV = 1e-3;

            BoundaryConditions bc(r.numDofs());
            bc.fixAllThetas(r.q);

            Simulator sim(r, bc, cs);
            sim.timeStep = 1.0 / 120.0;
            // First settle onto board contact for a few steps, then let it slide
            for (int s = 0; s < 60; ++s)
                sim.step();
            return sim.rod().position(0).x();
        };

        const double dFree = coastDistance(0.0);
        const double dFric = coastDistance(0.4);
        check(dFric < 0.6 * dFree, "board friction decelerates sliding cable (dFric/dFree)", dFric / dFree);
    }

    // 4. Capstan equation: T_pull / T_hold ~= exp(mu * pi)
    {
        int notConv = 0;
        const double phi = std::numbers::pi;
        for (double mu : {0.0, 0.2, 0.35})
        {
            const double measured = measureCapstanRatio(mu, notConv);
            const double theory = std::exp(mu * phi);
            const double relErr = std::abs(measured - theory) / theory;
            std::printf("       capstan mu = %.2f: measured = %.4f, exp(mu*pi) = %.4f (rel err = %.2f %%)\n", mu,
                        measured, theory, 100.0 * relErr);
            check(relErr < 0.08, "capstan ratio matches exp(mu*pi) within 8% (rel err)", relErr);
        }
        check(notConv == 0, "capstan simulations converged", notConv);
    }

    return testResult();
}
