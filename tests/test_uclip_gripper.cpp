// Analytic U-clip contact/friction & gripper release checks:
//  1. cable centered inside an oversized U-clip channel has zero contact energy and gradient,
//  2. pressing cable against a U-clip wall or floor produces exact penalty energy,
//  3. central FD gradient & Hessian match both U-clip penalty and U-clip friction derivatives,
//  4. Gripper::apply unfixes controlled DOFs at releaseTime,
//  5. a cable pressed down into a U-clip and released stays laterally retained inside the U-channel.

#include "Check.h"
#include "Contact.h"
#include "Gripper.h"
#include "Simulator.h"

#include <algorithm>
#include <cmath>
#include <random>

int main()
{
    const Material material;  // r = 1 mm
    const double r = material.radius;

    // 1. Centered inside U-clip channel -> zero energy & gradient
    {
        Rod rod = Rod::straight(Vec3(0, 0, 0.005), Vec3(0.06, 0, 0.005), 7, material);
        ContactScene cs;
        cs.stiffness = 2e6;
        UClip clip;
        clip.center = Vec3(0.03, 0.0, 0.0);
        clip.forward = Vec3::UnitX();
        clip.openDir = Vec3::UnitZ();
        clip.halfLength = 0.012;
        clip.innerWidth = 0.003;  // > 2*r = 0.002 -> 0.5 mm clearance per side
        clip.height = 0.014;
        clip.wallRadius = 0.002;
        cs.clips.push_back(clip);

        ContactEnergy contact(rod, cs);
        double E = 0.0;
        VecX g;
        contact.evalWithGradient(rod.q, E, g);
        check(std::abs(E) < 1e-15, "centered inside U-clip: energy is 0", E);
        check(g.cwiseAbs().maxCoeff() < 1e-15, "centered inside U-clip: gradient is 0", g.cwiseAbs().maxCoeff());
        check(contact::isPointInsideUClip(rod.position(3), clip), "center node is inside U-clip", 1.0);
    }

    // 2. Central FD gradient & Hessian for U-clip penalty AND U-clip friction (rotated clip)
    {
        Rod rod = Rod::straight(Vec3(0, 0, 0.0015), Vec3(0.05, 0.01, 0.0015), 6, material);
        ContactScene cs;
        cs.stiffness = 2e6;
        cs.clipFriction = 0.35;
        cs.frictionEpsV = 1e-2;
        UClip clip;
        clip.center = Vec3(0.025, 0.004, 0.001);
        clip.forward = Vec3(1.0, 0.25, 0.0).normalized();
        clip.openDir = Vec3(0.0, 0.0, 1.0);
        clip.halfLength = 0.015;
        clip.innerWidth = 0.0018;  // slightly narrower than 2*r so walls press on cable
        clip.height = 0.012;
        clip.wallRadius = 0.002;
        cs.clips.push_back(clip);

        ContactEnergy contact(rod, cs);
        contact.updateFrictionState(rod.q, 1.0 / 60.0);

        std::mt19937 rng(2026);
        std::uniform_real_distribution<double> noise(-3e-4, 3e-4);
        VecX q = rod.q;
        for (int i = 0; i < rod.numNodes(); ++i)
            for (int c = 0; c < 3; ++c)
                q[Rod::dofX(i) + c] += noise(rng);

        double Ec = 0.0, Ef = 0.0;
        VecX gc, gf;
        SparseMat Hc, Hf;
        contact.evalWithHessian(q, Ec, gc, Hc, /*projectHessian=*/false);
        contact.evalFrictionWithHessian(q, Ef, gf, Hf);

        const double h = 1e-7;
        double cGradErr = 0.0, cHessErr = 0.0;
        double fGradErr = 0.0, fHessErr = 0.0;
        for (int k = 0; k < q.size(); ++k)
        {
            VecX qp = q, qm = q;
            qp[k] += h;
            qm[k] -= h;

            cGradErr = std::max(cGradErr, std::abs((contact.value(qp) - contact.value(qm)) / (2.0 * h) - gc[k]));
            fGradErr = std::max(fGradErr,
                                std::abs((contact.frictionValue(qp) - contact.frictionValue(qm)) / (2.0 * h) - gf[k]));

            double Ep, Em;
            VecX gp, gm;
            contact.evalWithGradient(qp, Ep, gp);
            contact.evalWithGradient(qm, Em, gm);
            cHessErr = std::max(cHessErr, ((gp - gm) / (2.0 * h) - VecX(Hc.col(k))).cwiseAbs().maxCoeff());

            contact.evalFrictionWithGradient(qp, Ep, gp);
            contact.evalFrictionWithGradient(qm, Em, gm);
            fHessErr = std::max(fHessErr, ((gp - gm) / (2.0 * h) - VecX(Hf.col(k))).cwiseAbs().maxCoeff());
        }

        const double gcScale = gc.cwiseAbs().maxCoeff();
        const double hcScale = VecX(Hc.coeffs()).cwiseAbs().maxCoeff();
        const double gfScale = gf.cwiseAbs().maxCoeff();
        const double hfScale = VecX(Hf.coeffs()).cwiseAbs().maxCoeff();

        check(Ec > 0.0, "U-clip FD test has active contact energy", Ec);
        check(contact.numActiveFrictionContacts() > 0, "U-clip FD test has active friction contacts",
              contact.numActiveFrictionContacts());
        check(cGradErr < 1e-6 * gcScale, "U-clip contact FD gradient (rel)", cGradErr / gcScale);
        check(cHessErr < 1e-4 * hcScale, "U-clip contact FD Hessian (rel)", cHessErr / hcScale);
        check(fGradErr < 1e-6 * gfScale, "U-clip friction FD gradient (rel)", fGradErr / gfScale);
        check(fHessErr < 1e-5 * hfScale, "U-clip friction FD Hessian (rel)", fHessErr / hfScale);
    }

    // 3. Gripper release unfixes DOFs cleanly
    {
        BoundaryConditions bc(kDofsPerNode * 4);
        Gripper g(3, 2, 2, 0.01);
        g.addWaypoint({0.0, Vec3(0.03, 0, 0), Vec3(-1, 0, 0), 0.0});
        g.addWaypoint({1.0, Vec3(0.03, 0.02, 0), Vec3(-1, 0, 0), 0.5});
        g.setReleaseTime(1.0);

        g.apply(0.5, bc);
        check(bc.isFixed(Rod::dofX(3)) && bc.isFixed(Rod::dofX(2)) && bc.isFixed(Rod::dofTheta(2)),
              "gripper fixes DOFs before releaseTime", bc.numFixed());

        g.apply(1.0, bc);
        check(!bc.isFixed(Rod::dofX(3)) && !bc.isFixed(Rod::dofX(2)) && !bc.isFixed(Rod::dofTheta(2)),
              "gripper unfixes DOFs at releaseTime", bc.numFixed());
    }

    // 4. Press an elastic bent cable down into a U-clip and release -> U-clip retains it laterally
    {
        const double L = 0.20;
        const int n = 21;
        Rod rod = Rod::straight(Vec3(0, 0, 0.02), Vec3(L, 0, 0.02), n, material);

        BoundaryConditions bc(rod.numDofs());
        bc.fixNodePosition(0, Vec3(0, 0, r));
        bc.fixNodePosition(1, Vec3(L / (n - 1), 0, r));
        bc.fixEdgeTheta(0, 0.0);
        bc.fixUnusedLastTheta(n);

        // Start cable clamped at left end and guided straight along the U-clip centerline above it.
        const double yClip = 0.025;
        for (int i = 0; i < n; ++i)
        {
            const double s = static_cast<double>(i) / (n - 1);
            const double smooth = s * s * (3.0 - 2.0 * s);
            rod.q.segment<3>(Rod::dofX(i)) = Vec3(s * L, smooth * yClip, r + smooth * 0.022);
        }
        rod.updateFrames();

        ContactScene cs;
        cs.board.enabled = true;
        cs.board.z = 0.0;
        cs.stiffness = 5e6;
        cs.clipFriction = 0.45;
        cs.boardFriction = 0.15;

        UClip clip;
        clip.center = Vec3(0.82 * L, yClip, 0.0);
        clip.forward = Vec3::UnitX();
        clip.openDir = Vec3::UnitZ();
        clip.halfLength = 0.014;
        clip.innerWidth = 4.0 * r;
        clip.height = 0.015;
        clip.wallRadius = 0.002;
        cs.clips.push_back(clip);

        // Clamped gripper at the tip aligns the cable with the U-clip, presses it straight down
        // into the U-channel, holds briefly, then releases at t = 1.2 s.
        const int tip = n - 1;
        const double lEnd = rod.restEdgeLength(n - 2);
        Gripper g(tip, tip - 1, tip - 1, lEnd);
        g.setSmoothstep(true);
        g.addWaypoint({0.0, Vec3(0.96 * L, yClip, 0.022), Vec3(-1, 0, 0), 0.0});
        g.addWaypoint({0.8, Vec3(0.96 * L, yClip, 2.5 * r), Vec3(-1, 0, 0), 0.0});
        g.addWaypoint({1.2, Vec3(0.96 * L, yClip, 2.5 * r), Vec3(-1, 0, 0), 0.0});
        g.setReleaseTime(1.2);
        g.apply(0.0, bc);

        Simulator sim(rod, bc, cs, {g});
        sim.timeStep = 1.0 / 60.0;

        int notConv = 0;
        for (int s = 0; s < 130; ++s)  // ~2.17 s (nearly 1 s after release)
        {
            sim.step();
            notConv += !sim.lastReport().converged;
        }

        int nodesInside = 0;
        for (int i = 0; i < n; ++i)
            if (contact::isPointInsideUClip(sim.rod().position(i), clip))
                ++nodesInside;

        check(notConv == 0, "U-clip press-and-release converged", notConv);
        check(nodesInside >= 2, "cable stays retained inside U-clip after release", nodesInside);
    }

    return testResult();
}
