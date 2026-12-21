// Ring clip checks:
//  1. geometry: no contact in the middle of the hole, exact distance, and an energy that does not
//     change while the cable slides through (bumps would act like friction),
//  2. finite differences of the penalty and of the friction potential,
//  3. sliding friction: a cable hanging over the wire is pulled through at constant speed. The
//     ratio of the tensions on both sides must match theory in two regimes:
//       soft cable on a thick wire   wraps it (capstan):        exp(mu * pi)
//       stiff cable on a thin wire   touches it at one point:   (1 + sin b) / (1 - sin b), tan b = mu
//     The second follows from three equations at the contact, where the sides leave at angles
//     p1 + p2 = pi from the tangent: Coulomb's law along it, force balance across it, and equal
//     bending moments on both sides, T1 (1 - cos p1) = T2 (1 - cos p2) (elastica),
//  4. ring clip scene: high friction holds the cable after the release, low friction lets it run out,
//  5. the ring is closed: a cable yanked against it, however fast, stays threaded.

#include "Check.h"
#include "FiniteDifferences.h"
#include "scenes/Scenes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>

namespace
{

// A cable hanging over the lowest point of a ring, which is at the origin.
Rod hangingCable(const Material& material, const RingClip& ring, double leftLength, double rightLength, double spacing)
{
    const double R = std::max(0.008, ring.wireRadius + material.radius);
    const double top = ring.wireRadius + material.radius;
    const int left = static_cast<int>(std::lround(leftLength / spacing));
    const int right = static_cast<int>(std::lround(rightLength / spacing));
    MatX3 x(left + right + 1, 3);
    for (int i = -left; i <= right; ++i)
    {
        const double s = spacing * i;
        const double arc = std::clamp(s / R, -0.5 * std::numbers::pi, 0.5 * std::numbers::pi);
        const double straight = std::abs(s) - std::abs(arc) * R;
        x.row(i + left) = Vec3(R * std::sin(arc), 0.0, top - R * (1.0 - std::cos(arc)) - straight).transpose();
    }
    return Rod(x, material);
}

RingClip ringAtOrigin(double ringRadius, double wireRadius)
{
    RingClip ring;
    ring.ringRadius = ringRadius;
    ring.wireRadius = wireRadius;
    ring.center = Vec3(0.0, 0.0, ringRadius);
    return ring;
}

// Pull the right end down at constant speed; return T_right / T_left at the height of the wire.
// The left side stays the heavier one, so that the cable never runs ahead of the gripper.
double slidingTensionRatio(const Material& material, const RingClip& ring, double spacing, double mu, int& notConverged)
{
    const Rod rod = hangingCable(material, ring, 0.17, 0.07, spacing);
    const int n = rod.numNodes();

    ContactScene scene;
    scene.stiffness = 2e7;
    scene.ringFriction = mu;
    scene.frictionEpsV = 1e-4;
    scene.rings.push_back(ring);

    const double speed = 0.03, duration = 0.8;
    Gripper gripper(n - 1);
    gripper.addWaypoint({0.0, rod.position(n - 1), Vec3::UnitZ(), 0.0});
    gripper.addWaypoint({duration, rod.position(n - 1) - Vec3(0, 0, speed * duration), Vec3::UnitZ(), 0.0});
    BoundaryConditions bc(rod.numDofs());
    gripper.apply(0.0, bc);

    Simulator sim(rod, bc, scene, {gripper});
    sim.newton.maxIterations = 100;

    // Tension where the cable hangs straight (0.045 below the wire), plus the weight in between.
    const double weightPerLength = material.density * material.area() * 9.81;
    const auto tensionAtWire = [&](bool right)
    {
        const VecX strain = sim.rod().edgeStrains();
        int best = 0;
        double bestError = 1.0;
        for (int e = 0; e < n - 1; ++e)
        {
            const Vec3 mid = 0.5 * (sim.rod().position(e) + sim.rod().position(e + 1));
            const double error = std::abs(mid.z() + 0.045);
            if ((mid.x() > 0.0) == right && error < bestError)
            {
                bestError = error;
                best = e;
            }
        }
        const double z = 0.5 * (sim.rod().position(best).z() + sim.rod().position(best + 1).z());
        return strain[best] * material.stretchStiffness() - weightPerLength * z / (1.0 + strain[best]);
    };

    double sum = 0.0;
    int count = 0;
    while (sim.time() < duration - 0.5 * sim.timeStep)
    {
        sim.step();
        notConverged += !sim.lastReport().converged;
        if (sim.time() > 0.5 * duration)
        {
            sum += tensionAtWire(true) / tensionAtWire(false);
            ++count;
        }
    }
    return sum / count;
}

}  // namespace

int main()
{
    const Material material;
    const double r = material.radius;

    // 1. Geometry
    {
        RingClip ring;  // around the x-axis
        check(std::abs(contact::pointRingDistance<double>(Vec3(0.003, 0.004, 0.0), ring) -
                       std::hypot(0.003, ring.ringRadius - 0.004)) < 1e-12,
              "distance to the wire is exact",
              contact::pointRingDistance<double>(Vec3(0.003, 0.004, 0.0), ring));

        ContactScene scene;
        scene.rings.push_back(ring);
        const Rod rod = Rod::straight(Vec3(-0.03, 0, 0), Vec3(0.03, 0, 0), 16, material);
        const ContactEnergy contact(rod, scene);
        check(contact.value(rod.q) == 0.0, "cable in the middle of the hole: no energy", contact.value(rod.q));
        const auto arc = contact.threadedArcLength(rod.q, 0);
        check(arc && std::abs(*arc - 0.03) < 1e-12, "threadedArcLength finds the passing point", arc.value_or(-1.0));

        // Push the cable 2 % of r into the wire and slide it along by two edges.
        const double pen = 0.02 * r;
        double lo = 1e9, hi = 0.0;
        for (int k = 0; k <= 400; ++k)
        {
            VecX q = rod.q;
            for (int i = 0; i < rod.numNodes(); ++i)
                q.segment<3>(Rod::dofX(i)) += Vec3(0.008 * k / 400, ring.innerRadius() - r + pen, 0.0);
            lo = std::min(lo, contact.value(q));
            hi = std::max(hi, contact.value(q));
            if (k == 0)
                check(std::abs(contact.maxRingPenetration(q) - pen) < 0.01 * pen, "maxRingPenetration (rel. error)",
                      std::abs(contact.maxRingPenetration(q) - pen) / pen);
        }
        // Largest axial force of these bumps, relative to the normal force dE/dpen = 5/2 E / pen.
        const double bumpFriction = std::numbers::pi * (hi - lo) / (0.05 * (ring.wireRadius + r)) / (2.5 * lo / pen);
        std::printf("       energy varies by %.2f %% while sliding\n", 100.0 * (hi - lo) / lo);
        check(bumpFriction < 0.005, "sliding is smooth (equivalent friction coeff.)", bumpFriction);
    }

    // 2. Derivatives, for a cable that is inclined, off-center and touches the wire
    {
        RingClip ring;
        ring.center = Vec3(0.001, 0.002, -0.001);
        ring.axis = Vec3(1.0, 0.3, -0.2);
        ContactScene scene;
        scene.stiffness = 2e6;
        scene.ringFriction = 0.4;
        scene.frictionEpsV = 1e-2;
        scene.rings.push_back(ring);
        const Rod rod = Rod::straight(Vec3(-0.012, 0.0055, 0.0), Vec3(0.012, 0.0055, 0.002), 7, material);
        ContactEnergy contact(rod, scene);
        contact.updateFrictionState(rod.q, 1.0 / 60.0);

        std::mt19937 rng(5);
        std::uniform_real_distribution<double> noise(-2e-4, 2e-4);
        VecX q = rod.q;
        for (int k = 0; k < q.size(); ++k)
            q[k] += noise(rng);

        double E = 0.0;
        VecX g;
        SparseMat H;
        contact.evalWithHessian(q, E, g, H, /*projectHessian=*/false);
        check(E > 0.0, "FD test touches the wire", E);
        auto err = finiteDifferenceErrors(
            q, g, H, [&](const VecX& x) { return contact.value(x); },
            [&](const VecX& x)
            {
                double e;
                VecX gx;
                contact.evalWithGradient(x, e, gx);
                return gx;
            });
        check(err.gradient < 1e-6, "penalty FD gradient (rel. error)", err.gradient);
        check(err.hessian < 1e-4, "penalty FD Hessian (rel. error)", err.hessian);

        contact.evalFrictionWithHessian(q, E, g, H);
        check(E > 0.0, "FD test has friction", E);
        err = finiteDifferenceErrors(
            q, g, H, [&](const VecX& x) { return contact.frictionValue(x); },
            [&](const VecX& x)
            {
                double e;
                VecX gx;
                contact.evalFrictionWithGradient(x, e, gx);
                return gx;
            });
        check(err.gradient < 1e-6, "friction FD gradient (rel. error)", err.gradient);
        check(err.hessian < 1e-5, "friction FD Hessian (rel. error)", err.hessian);
    }

    // 3. Tension ratio while sliding
    {
        int notConverged = 0;
        Material soft = material;
        soft.youngsModulus = 1e5;
        Material stiff = material;
        stiff.youngsModulus = 2e6;
        for (double mu : {0.0, 0.2, 0.4})
        {
            const double measured = slidingTensionRatio(soft, ringAtOrigin(0.012, 0.005), 0.002, mu, notConverged);
            const double theory = std::exp(mu * std::numbers::pi);
            std::printf("       soft,  mu = %.1f: T2/T1 = %.3f, capstan theory       %.3f\n", mu, measured, theory);
            // A few percent low for large mu: the cable is not perfectly flexible.
            check(std::abs(measured / theory - 1.0) < 0.10, "soft cable: capstan ratio (rel. error)",
                  std::abs(measured / theory - 1.0));
        }
        for (double mu : {0.0, 0.2, 0.4})
        {
            const double measured = slidingTensionRatio(stiff, ringAtOrigin(0.006, 0.0015), 0.001, mu, notConverged);
            const double sinB = mu / std::sqrt(1.0 + mu * mu);
            const double theory = (1.0 + sinB) / (1.0 - sinB);
            std::printf("       stiff, mu = %.1f: T2/T1 = %.3f, point contact theory %.3f\n", mu, measured, theory);
            check(std::abs(measured / theory - 1.0) < 0.04, "stiff cable: point contact ratio (rel. error)",
                  std::abs(measured / theory - 1.0));
        }
        check(notConverged == 0, "sliding: every Newton step converged", notConverged);
    }

    // 4. The scene: pulled through, then released
    for (double mu : {0.5, 0.1})
    {
        SceneSettings settings = ringClipSettings();
        settings.ringFriction = mu;
        auto sim = makeRingClip(settings);
        int notConverged = 0;
        double maxPen = 0.0;
        const double start = sim->threadedArcLength(0).value_or(-1.0);
        double released = -1.0, settled = -1.0;
        while (sim->time() < kRingReleaseTime + 3.0)
        {
            sim->step();
            notConverged += !sim->lastReport().converged;
            maxPen = std::max(maxPen, sim->maxRingPenetration() / r);
            if (sim->time() < kRingReleaseTime)
                released = sim->threadedArcLength(0).value_or(-1.0);
            if (sim->time() < kRingReleaseTime + 1.0)
                settled = sim->threadedArcLength(0).value_or(-1.0);
        }
        const double end = sim->threadedArcLength(0).value_or(-1.0);
        std::printf("       scene, mu = %.1f: left of ring %.1f mm -> %.1f mm (release) -> %.1f mm -> %.1f mm\n", mu,
                    1e3 * start, 1e3 * released, 1e3 * settled, 1e3 * end);
        check(notConverged == 0, "scene: every Newton step converged", notConverged);
        check(maxPen < 0.05, "scene: penetration < 5 % of r", maxPen);
        check(start - released > 0.03, "scene: gripper pulls > 30 mm through the ring", start - released);
        if (mu > 0.3)
            check(end > 0.0 && std::abs(end - settled) < 1e-3, "scene: friction holds the cable (creep in 2 s)",
                  std::abs(end - settled));
        else
            check(end < 0.0, "scene: cable has run out of the ring", end);
    }

    // 5. Throw a loose cable at the ring, or yank both ends: only the ring holds it back
    for (bool gripped : {false, true})
    {
        const double speed = gripped ? 5.0 : 20.0;
        const RingClip ring = ringAtOrigin(0.006, 0.0015);
        Rod rod = hangingCable(material, ring, 0.112, 0.112, 0.004);
        const int n = rod.numNodes();
        ContactScene scene;
        scene.stiffness = 2e7;
        scene.ringFriction = 0.2;
        scene.rings.push_back(ring);

        BoundaryConditions bc(rod.numDofs());
        std::vector<Gripper> grippers;
        if (gripped)
            grippers = {Gripper(0), Gripper(n - 1)};
        else
            for (int i = 0; i < n; ++i)
                rod.v.segment<3>(Rod::dofX(i)) = speed * Vec3(0.0, 0.2, 1.0).normalized();
        for (Gripper& g : grippers)
        {
            const double travel = 0.16;  // ends up hanging from the grippers in a V, with some slack
            const Vec3 x = rod.position(g.node());
            g.addWaypoint({0.0, x, Vec3::UnitZ(), 0.0});
            g.addWaypoint({travel / speed, x + Vec3(0.0, 0.03, travel), Vec3::UnitZ(), 0.0});
            g.apply(0.0, bc);
        }

        Simulator sim(rod, bc, scene, grippers);
        sim.newton.maxIterations = 100;
        int notThreaded = 0;
        for (int s = 0; s < (gripped ? 90 : 10); ++s)
        {
            sim.step();
            notThreaded += !sim.threadedArcLength(0).has_value();
        }
        std::printf("       %s at %.0f m/s = %.0f cable diameters per step\n", gripped ? "yanked" : "thrown", speed,
                    speed / 60.0 / (2.0 * r));
        check(notThreaded == 0, "cable stays in the ring (steps outside)", notThreaded);
    }

    return testResult();
}
