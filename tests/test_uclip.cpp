// U-clip contact, collision-checked steps, and letting go of the cable:
//  1. cable centered in the channel: no energy, no force, counted as seated,
//  2. cable pressed evenly against the floor / a wall: E = 1/2 k L pen^2,
//  3. finite differences of the clip penalty and clip friction (tilted clip, all plates touched),
//  4. reported penetration is exact, also where a rounded clip edge pokes in between nodes,
//  5. collisionFreeStep stops in front of walls and pegs and leaves harmless steps alone,
//  6. a cable thrown at a clip wall or a peg far faster than its thickness per step bounces off,
//  7. a gripper holds the cable until its release time, then frees it completely,
//  8. retracted fixtures no longer touch the cable.

#include "Check.h"
#include "core/Contact.h"
#include "core/Simulator.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace
{

const Material material;  // r = 1 mm
const double r = material.radius;

// Channel along x on the ground, open upwards, 1 mm of play for the cable.
UClip testClip()
{
    UClip clip;
    clip.center = Vec3(0.03, 0.0, 0.0);
    clip.innerWidth = 2.0 * r + 0.001;
    return clip;
}

ContactScene clipScene(const UClip& clip)
{
    ContactScene scene;
    scene.stiffness = 2e6;
    scene.clips.push_back(clip);
    return scene;
}

// Throws a straight cable lying along x towards +y. Returns the largest y its middle reached.
double throwCable(const ContactScene& scene, const Vec3& middle, double length, int& notConverged)
{
    const Vec3 half = 0.5 * length * Vec3::UnitX();
    Rod rod = Rod::straight(middle - half, middle + half, 41, material);
    for (int i = 0; i < rod.numNodes(); ++i)
        rod.v[Rod::dofX(i) + 1] = 10.0;
    Simulator sim(rod, BoundaryConditions(rod.numDofs()), scene);
    sim.gravity = Vec3::Zero();

    double maxY = -1e9;
    for (int s = 0; s < 5; ++s)
    {
        sim.step();
        notConverged += !sim.lastReport().converged;
        maxY = std::max(maxY, sim.rod().position(20).y());
    }
    return maxY;
}

}  // namespace

int main()
{
    // 1. Centered in the channel
    {
        const Rod rod = Rod::straight(Vec3(0, 0, 2.0 * r), Vec3(0.06, 0, 2.0 * r), 7, material);
        const ContactEnergy contact(rod, clipScene(testClip()));
        double E = 0.0;
        VecX g;
        contact.evalWithGradient(rod.q, E, g);
        check(E == 0.0 && g.cwiseAbs().maxCoeff() == 0.0, "centered in clip: no energy, no force", E);
        check(contact.maxClipPenetration(rod.q) == 0.0, "centered in clip: no penetration",
              contact.maxClipPenetration(rod.q));
        check(contact.clipSeatedFraction(rod.q, 0) == 1.0, "centered in clip: fully seated",
              contact.clipSeatedFraction(rod.q, 0));

        VecX above = rod.q;
        for (int i = 0; i < rod.numNodes(); ++i)
            above[Rod::dofX(i) + 2] += 0.02;
        check(contact.clipSeatedFraction(above, 0) == 0.0, "above clip: not seated",
              contact.clipSeatedFraction(above, 0));
    }

    // 2. A piece of cable that fits inside the channel, pressed 0.1 mm into floor or wall
    {
        const double pen = 1e-4, length = 0.02;
        const UClip clip = testClip();
        const double yWall = 0.5 * clip.innerWidth - r + pen;
        const ContactScene scene = clipScene(clip);
        const double expected = 0.5 * scene.stiffness * length * pen * pen;
        const Vec3 along = 0.5 * length * Vec3::UnitX();
        for (const Vec3& offset : {Vec3(0, 0, r - pen), Vec3(0, yWall, 2.0 * r), Vec3(0, -yWall, 2.0 * r)})
        {
            const Vec3 c = clip.center + offset;
            const Rod rod = Rod::straight(c - along, c + along, 4, material);
            const ContactEnergy contact(rod, scene);
            check(std::abs(contact.value(rod.q) / expected - 1.0) < 1e-9, "pressed evenly: E = 1/2 k L pen^2 (rel.)",
                  contact.value(rod.q) / expected - 1.0);
            check(std::abs(contact.maxClipPenetration(rod.q) - pen) < 1e-12, "pressed evenly: penetration (error)",
                  contact.maxClipPenetration(rod.q) - pen);
        }
    }

    // 3. Finite differences with a tilted clip slightly too narrow for the cable
    {
        const Rod rod = Rod::straight(Vec3(0, 0, 0), Vec3(0.05, 0.01, 0.004), 6, material);
        UClip clip;
        clip.center = Vec3(0.025, 0.005, 0.0013);
        clip.forward = Vec3(1.0, 0.2, 0.08);
        clip.openDir = Vec3(0.1, -0.3, 1.0);
        clip.innerWidth = 1.8 * r;
        ContactScene scene = clipScene(clip);
        scene.clipFriction = 0.35;
        scene.frictionEpsV = 1e-2;
        ContactEnergy contact(rod, scene);
        contact.updateFrictionState(rod.q, 1.0 / 60.0);

        std::mt19937 rng(6);
        std::uniform_real_distribution<double> noise(-2e-4, 2e-4);
        VecX q = rod.q;
        for (int k = 0; k < q.size(); ++k)
            q[k] += noise(rng);

        double E = 0.0, Ef = 0.0;
        VecX g, gf;
        SparseMat H, Hf;
        contact.evalWithHessian(q, E, g, H, /*projectHessian=*/false);
        contact.evalFrictionWithHessian(q, Ef, gf, Hf);

        const double h = 1e-8;
        double gErr = 0.0, hErr = 0.0, gfErr = 0.0, hfErr = 0.0;
        for (int k = 0; k < q.size(); ++k)
        {
            VecX qp = q, qm = q;
            qp[k] += h;
            qm[k] -= h;
            double Ep, Em;
            VecX gp, gm;
            contact.evalWithGradient(qp, Ep, gp);
            contact.evalWithGradient(qm, Em, gm);
            gErr = std::max(gErr, std::abs((Ep - Em) / (2.0 * h) - g[k]));
            hErr = std::max(hErr, ((gp - gm) / (2.0 * h) - VecX(H.col(k))).cwiseAbs().maxCoeff());
            contact.evalFrictionWithGradient(qp, Ep, gp);
            contact.evalFrictionWithGradient(qm, Em, gm);
            gfErr = std::max(gfErr, std::abs((Ep - Em) / (2.0 * h) - gf[k]));
            hfErr = std::max(hfErr, ((gp - gm) / (2.0 * h) - VecX(Hf.col(k))).cwiseAbs().maxCoeff());
        }
        check(E > 0.0 && Ef > 0.0, "FD test touches the clip (friction contacts)", contact.numActiveFrictionContacts());
        check(gErr < 1e-6 * g.cwiseAbs().maxCoeff(), "clip FD gradient (rel.)", gErr / g.cwiseAbs().maxCoeff());
        check(hErr < 1e-4 * VecX(H.coeffs()).cwiseAbs().maxCoeff(), "clip FD Hessian (rel.)",
              hErr / VecX(H.coeffs()).cwiseAbs().maxCoeff());
        check(gfErr < 1e-6 * gf.cwiseAbs().maxCoeff(), "clip friction FD gradient (rel.)",
              gfErr / gf.cwiseAbs().maxCoeff());
        check(hfErr < 1e-4 * VecX(Hf.coeffs()).cwiseAbs().maxCoeff(), "clip friction FD Hessian (rel.)",
              hfErr / VecX(Hf.coeffs()).cwiseAbs().maxCoeff());
    }

    // 4. Long edges lying across the clip at random: compare against dense sampling
    {
        const UClip clip = testClip();
        const contact::ClipGeometry geometry(clip);
        std::mt19937 rng(4);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        double worst = 0.0;
        for (int trial = 0; trial < 300; ++trial)
        {
            const Vec3 m = clip.center + Vec3(0.014 * u(rng), 0.006 * u(rng), 0.004 + 0.006 * u(rng));
            const Vec3 d = 0.02 * Vec3(u(rng), u(rng), u(rng));
            const Rod rod = Rod::straight(m - d, m + d, 2, material);
            const ContactEnergy contact(rod, clipScene(clip));
            double dense = 0.0;
            for (int k = 0; k <= 4000; ++k)
                for (const contact::Plate& plate : geometry.plates)
                {
                    const Vec3 x = geometry.toLocal(m + (k / 2000.0 - 1.0) * d);
                    dense = std::max(dense, clip.wallRadius + r - contact::plateOffset<double>(x, plate).norm());
                }
            worst = std::max(worst, std::abs(contact.maxClipPenetration(rod.q) - dense));
        }
        check(worst < 0.02 * r, "penetration matches dense sampling (error / r)", worst / r);
    }

    // 5. Step limits. The cable lies in the channel; its +y wall is 0.5 mm away.
    {
        const Rod rod = Rod::straight(Vec3(0, 0, 2.0 * r), Vec3(0.06, 0, 2.0 * r), 7, material);
        const ContactEnergy contact(rod, clipScene(testClip()));
        const auto step = [&](const Vec3& d)
        {
            VecX dq = VecX::Zero(rod.numDofs());
            for (int i = 0; i < rod.numNodes(); ++i)
                dq.segment<3>(Rod::dofX(i)) = d;
            return contact.collisionFreeStep(rod.q, dq);
        };
        const double yWall = 0.5 * testClip().innerWidth;  // solid wall starts here
        const double alpha = step(Vec3(0, 0.05, 0));
        check(alpha > 0.0 && alpha * 0.05 < yWall, "step through a wall stops in front of it (y / y_wall)",
              alpha * 0.05 / yWall);
        check(alpha * 0.05 > 0.8 * yWall, "... but not much earlier than needed (y / y_wall)", alpha * 0.05 / yWall);

        // Random long moves of a single edge next to a peg and a clip, checked densely.
        ContactScene scene = clipScene(testClip());
        Peg peg;
        peg.center = Vec3(0.03, 0.04, 0);
        scene.pegs.push_back(peg);
        const contact::ClipGeometry clip(scene.clips[0]);
        const auto gap = [&](const Vec3& a, const Vec3& b)
        {
            double d = contact::segmentPegDistance<double>(a, b, peg) - peg.radius;
            for (const contact::Plate& plate : clip.plates)
                d = std::min(d, contact::segmentPlateDistance(clip.toLocal(a), clip.toLocal(b), plate) - clip.wallRadius);
            return d;
        };
        std::mt19937 rng(5);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        int tested = 0, shortened = 0;
        double smallestGap = 1e9;
        while (tested < 2000)
        {
            const Vec3 a = Vec3(0.03, 0.02, 0.005) + 0.04 * Vec3(u(rng), u(rng), 0.3 * u(rng));
            const Vec3 b = a + 0.01 * Vec3(u(rng), u(rng), u(rng));
            if (gap(a, b) <= 1e-4)
                continue;  // must start outside
            ++tested;
            const Rod edge = Rod::straight(a, b, 2, material);
            const ContactEnergy c(edge, scene);
            VecX dq = VecX::Zero(edge.numDofs());
            for (int k : {0, 1, 2, 4, 5, 6})
                dq[k] = 0.08 * u(rng);
            const double s = c.collisionFreeStep(edge.q, dq);
            shortened += s < 1.0;
            for (int k = 0; k <= 200; ++k)
                smallestGap = std::min(smallestGap, gap(a + k / 200.0 * s * dq.segment<3>(0),
                                                        b + k / 200.0 * s * dq.segment<3>(4)));
        }
        check(smallestGap > 0.0, "2000 random moves: none enters a solid (smallest gap [m])", smallestGap);
        check(shortened > 200 && shortened < 1800, "2000 random moves: only some are shortened", shortened);

        check(step(Vec3(0.05, 0, 0)) == 1.0, "step along the channel is not shortened", step(Vec3(0.05, 0, 0)));
        check(step(Vec3(0, 0, 0.05)) == 1.0, "step out of the opening is not shortened", step(Vec3(0, 0, 0.05)));
    }

    // 6. 10 m/s is 167 mm per step, against a 3 mm thick wall and a 30 mm thick peg
    {
        int notConverged = 0;
        UClip wall = testClip();
        wall.halfLength = 0.05;  // longer than the cable, so it cannot slip around the ends
        wall.wallHeight = 0.2;   // nor over the top
        const double yClip = throwCable(clipScene(wall), wall.center + Vec3(0, 0, 0.05), 0.06, notConverged);
        check(yClip < 0.5 * wall.innerWidth, "thrown at a clip wall: stays inside (max y / wall y)",
              yClip / (0.5 * wall.innerWidth));

        ContactScene pegScene;
        Peg peg;
        peg.center = Vec3(0, 0.1, 0);  // upright, as on the harness board
        pegScene.pegs.push_back(peg);
        const double yPeg = throwCable(pegScene, Vec3::Zero(), 0.2, notConverged);
        check(yPeg < peg.center.y() - peg.radius, "thrown at a peg: stays in front (max y / surface y)",
              yPeg / (peg.center.y() - peg.radius));
        check(notConverged == 0, "throws converged", notConverged);
    }

    // 7. A gripper holds the middle of a cable and opens after step 19
    {
        const Rod rod = Rod::straight(Vec3(0, 0, 0), Vec3(0.1, 0, 0), 11, material);
        Gripper gripper(5, 6, 5, rod.restEdgeLength(5));
        gripper.addWaypoint({0.0, rod.position(5), Vec3::UnitX(), 0.0});
        gripper.setReleaseTime(0.195);
        Simulator sim(rod, BoundaryConditions(rod.numDofs()), ContactScene{}, {gripper});
        sim.timeStep = 0.01;

        for (int s = 0; s < 19; ++s)
            sim.step();
        check((sim.rod().position(5) - rod.position(5)).norm() == 0.0, "closed gripper: cable held",
              (sim.rod().position(5) - rod.position(5)).norm());
        for (int s = 0; s < 20; ++s)
            sim.step();
        check(sim.boundaryConditions().numFixed() == 1, "open gripper: only the unused last theta stays fixed",
              sim.boundaryConditions().numFixed());
        check(sim.rod().position(5).z() < -0.1, "open gripper: cable falls", sim.rod().position(5).z());
    }

    // 8. Retracting fixtures
    {
        const Rod rod = Rod::straight(Vec3(0, 0, 0.5 * r), Vec3(0.06, 0, 0.5 * r), 7, material);
        ContactScene scene = clipScene(testClip());
        scene.clipFriction = 0.3;
        scene.fixtureRetractTime = 1.0;
        ContactEnergy contact(rod, scene);
        contact.setTime(0.99);
        contact.updateFrictionState(rod.q, 0.01);
        check(contact.value(rod.q) > 0.0 && contact.hasActiveFriction(), "before retracting: clip pushes",
              contact.value(rod.q));
        contact.setTime(1.0);
        contact.updateFrictionState(rod.q, 0.01);
        check(contact.value(rod.q) == 0.0 && !contact.hasActiveFriction() && contact.maxClipPenetration(rod.q) == 0.0,
              "after retracting: clip is gone", contact.value(rod.q));
    }

    return testResult();
}
