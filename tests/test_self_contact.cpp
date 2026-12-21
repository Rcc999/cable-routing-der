// Self-contact checks on single configurations:
//  1. segment-segment distance matches a brute-force search (random, parallel and end cases),
//  2. the closest point moves continuously when two edges rotate through parallel,
//  3. no contact for a straight rod or neighbouring edges, E = 1/2 k l pen^2 for a crossing,
//  4. finite differences of the penalty and of the strand-to-strand friction,
//  5. internal forces: total force and total torque of the penalty are zero, total friction force
//     is zero, and friction opposes the relative motion of the strands,
//  6. collisionFreeStep stops a strand that would jump through another one, also over many steps.

#include "Check.h"
#include "core/Contact.h"
#include "FiniteDifferences.h"

#include <Eigen/Geometry>

#include <cmath>
#include <limits>
#include <numbers>
#include <random>

namespace
{

double bruteForceDistance(const Vec3& a0, const Vec3& a1, const Vec3& b0, const Vec3& b1)
{
    // For fixed s the best t is known exactly, so scanning s is enough.
    double best = std::numeric_limits<double>::infinity();
    const int n = 20000;
    const Vec3 eb = b1 - b0;
    for (int i = 0; i <= n; ++i)
    {
        const Vec3 p = a0 + static_cast<double>(i) / n * (a1 - a0);
        const double t = std::clamp((p - b0).dot(eb) / eb.squaredNorm(), 0.0, 1.0);
        best = std::min(best, (p - b0 - t * eb).norm());
    }
    return best;
}

// A loop: the cable runs along +x, turns around and crosses over its own start at height `gap`.
Rod makeLoop(const Material& material, double gap, int numNodes)
{
    MatX3 x(numNodes, 3);
    const double R = 0.02;
    for (int i = 0; i < numNodes; ++i)
    {
        const double u = static_cast<double>(i) / (numNodes - 1);
        const double phi = (-0.25 + 2.5 * u) * std::numbers::pi;  // 450 degrees: overlaps by 90
        // Radius drifts so that the two strands cross at an angle instead of lying on top of each other.
        const double radius = R * (0.8 + 0.4 * u);
        x.row(i) = Vec3(radius * std::cos(phi), (1.2 - 0.4 * u) * R * std::sin(phi), gap * 1.25 * u).transpose();
    }
    return Rod(x, material);
}

}  // namespace

int main()
{
    const Material material;
    const double r = material.radius;

    // 1. Distance against brute force
    {
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        const auto randomVec = [&] { return Vec3(uniform(rng), uniform(rng), uniform(rng)); };

        double maxError = 0.0;
        for (int k = 0; k < 300; ++k)
        {
            const Vec3 a0 = randomVec(), a1 = randomVec(), b0 = randomVec();
            Vec3 b1 = randomVec();
            if (k % 3 == 0)
                b1 = b0 + uniform(rng) * (a1 - a0);  // parallel
            const double la = (a1 - a0).norm(), lb = (b1 - b0).norm();
            const auto cp = selfcontact::closestPoints(a0, a1, b0, b1, la, lb, 1e-10);
            const double d = selfcontact::segmentDistance<double>(a0, a1, b0, b1, la, lb, cp, 1e-10);
            maxError = std::max(maxError, std::abs(d - bruteForceDistance(a0, a1, b0, b1)));
        }
        check(maxError < 1e-4, "segment distance matches brute force (max error)", maxError);

        // The regularized distance used by the penalty is off by a negligible amount at contact.
        const double l = 0.01;
        const Vec3 a0(0, 0, 0), a1(l, 0, 0), b0(l, -0.5 * l, 2.0 * r), b1(l, 0.5 * l, 2.0 * r);
        const auto cp = selfcontact::closestPoints(a0, a1, b0, b1, l, l);
        const double error = selfcontact::segmentDistance<double>(a0, a1, b0, b1, l, l, cp) - 2.0 * r;
        check(error >= 0.0 && error < 0.01 * r, "regularization error at contact (fraction of r)", error / r);
    }

    // 2. Two stacked edges, slightly offset sideways. Rotating one through parallel sends the true
    //    crossing point to -infinity and back from +infinity, so the closest point (where the force
    //    acts) jumps from one end of the edge to the other. Regularized, it has to move smoothly.
    {
        const double l = 0.01;
        const auto largestJump = [&](double regularization)
        {
            const auto closest = [&](double angle)
            {
                const Vec3 dir(std::cos(angle), std::sin(angle), 0.0);
                const Vec3 offset(0.0, 0.1 * r, 1.9 * r);
                return selfcontact::closestPoints(Vec3(-0.5 * l, 0, 0), Vec3(0.5 * l, 0, 0), offset - 0.5 * l * dir,
                                                  offset + 0.5 * l * dir, l, l, regularization)
                    .s;
            };
            double jump = 0.0;
            for (int k = -2000; k < 2000; ++k)
                jump = std::max(jump, std::abs(closest(1e-4 * (k + 1)) - closest(1e-4 * k)));
            return jump;
        };
        check(largestJump(1e-10) > 0.4, "exact closest point jumps across the edge", largestJump(1e-10));
        check(largestJump(selfcontact::kParallelRegularization) < 0.01, "regularized closest point does not",
              largestJump(selfcontact::kParallelRegularization));
    }

    // 3. Which edges can touch, and the energy of a simple crossing
    {
        Material thick = material;
        thick.radius = 4e-3;  // 2r is longer than one edge: neighbours overlap, but must not repel
        const Rod straight = Rod::straight(Vec3(0, 0, 0), Vec3(0.1, 0, 0), 51, thick);
        const SelfContact contact(straight, 5e6);
        check(contact.findContacts(straight.q).empty(), "straight rod does not touch itself",
              static_cast<double>(contact.findContacts(straight.q).size()));

        // Square loop whose last edge crosses the first one at distance d, middle over middle.
        const double l = 0.01, d = 1.7 * r;
        MatX3 x(5, 3);
        x << 0, 0, 0, l, 0, 0, l, l, 0, 0.5 * l, l, d, 0.5 * l, -l, d;
        const Rod loop(x, material);
        const SelfContact crossing(loop, 5e6);
        const auto contacts = crossing.findContacts(loop.q);
        const double mean = 0.5 * (loop.restEdgeLength(0) + loop.restEdgeLength(3));
        const double expected = 0.5 * 5e6 * mean * std::pow(2.0 * r - d, 2);
        const double E = crossing.value(loop.q);
        check(contacts.size() == 1, "crossing: exactly one contact", static_cast<double>(contacts.size()));
        check(std::abs(E - expected) < 1e-9 * expected, "crossing: E = 1/2 k l pen^2 (rel. error)",
              std::abs(E - expected) / expected);
        check(std::abs(crossing.maxPenetration(loop.q) - (2.0 * r - d)) < 1e-9, "crossing: maxPenetration is exact",
              crossing.maxPenetration(loop.q));
    }

    const Rod loop = makeLoop(material, 1.6 * r, 31);
    ContactScene scene;
    scene.stiffness = 2e6;
    scene.selfContact = true;
    scene.selfFriction = 0.3;
    scene.frictionEpsV = 1e-2;
    ContactEnergy contact(loop, scene);
    std::mt19937 rng(7);

    // 4. + 5. Derivatives and momentum balance of penalty and friction
    const auto netForce = [&](const VecX& g)
    {
        Vec3 sum = Vec3::Zero();
        for (int i = 0; i < loop.numNodes(); ++i)
            sum += g.segment<3>(Rod::dofX(i));
        return sum.norm();
    };
    {
        std::uniform_real_distribution<double> noise(-1e-4, 1e-4);
        VecX q = loop.q;
        for (int k = 0; k < q.size(); ++k)
            q[k] += noise(rng);

        double E = 0.0;
        VecX g;
        SparseMat H;
        contact.evalWithHessian(q, E, g, H, /*projectHessian=*/false);
        const auto err = finiteDifferenceErrors(
            q, g, H, [&](const VecX& x) { return contact.value(x); },
            [&](const VecX& x)
            {
                double e;
                VecX gx;
                contact.evalWithGradient(x, e, gx);
                return gx;
            });
        check(E > 0.0, "loop: strands touch", E);
        check(err.gradient < 1e-6, "penalty FD gradient (rel. error)", err.gradient);
        check(err.hessian < 1e-4, "penalty FD Hessian (rel. error)", err.hessian);

        Vec3 torque = Vec3::Zero();
        for (int i = 0; i < loop.numNodes(); ++i)
            torque += Vec3(q.segment<3>(Rod::dofX(i))).cross(Vec3(g.segment<3>(Rod::dofX(i))));
        const double scale = g.cwiseAbs().maxCoeff();
        check(netForce(g) < 1e-12 * scale, "penalty: total force is zero (rel.)", netForce(g) / scale);
        check(torque.norm() < 1e-12 * scale, "penalty: total torque is zero (rel.)", torque.norm() / scale);
    }
    {
        contact.updateFrictionState(loop.q, 1.0 / 60.0);
        check(contact.hasActiveFriction(), "loop: friction is active", contact.numActiveFrictionContacts());

        std::uniform_real_distribution<double> noise(-5e-4, 5e-4);
        VecX q = loop.q;
        for (int k = 0; k < q.size(); ++k)
            q[k] += noise(rng);

        double E = 0.0;
        VecX g;
        SparseMat H;
        contact.evalFrictionWithHessian(q, E, g, H);
        const auto err = finiteDifferenceErrors(
            q, g, H, [&](const VecX& x) { return contact.frictionValue(x); },
            [&](const VecX& x)
            {
                double e;
                VecX gx;
                contact.evalFrictionWithGradient(x, e, gx);
                return gx;
            });
        const double scale = g.cwiseAbs().maxCoeff();
        check(err.gradient < 1e-6, "friction FD gradient (rel. error)", err.gradient);
        check(err.hessian < 1e-5, "friction FD Hessian (rel. error)", err.hessian);
        check(netForce(g) < 1e-12 * scale, "friction: total force is zero (rel.)", netForce(g) / scale);

        // A rigid translation moves both strands alike: no slip, no friction.
        VecX shifted = loop.q;
        for (int i = 0; i < loop.numNodes(); ++i)
            shifted.segment<3>(Rod::dofX(i)) += Vec3(1e-3, -2e-3, 3e-3);
        check(contact.frictionValue(shifted) < 1e-15, "friction: none for a common translation",
              contact.frictionValue(shifted));
        // Sliding the second half against the first costs energy: friction opposes it.
        VecX slid = loop.q;
        for (int i = loop.numNodes() / 2; i < loop.numNodes(); ++i)
            slid.segment<3>(Rod::dofX(i)) += Vec3(1e-3, 1e-3, 0.0);
        check(contact.frictionValue(slid) > 0.0, "friction: resists relative sliding", contact.frictionValue(slid));
    }

    // 6. A step that would carry the upper strand through the lower one is cut short
    {
        const Rod apart = makeLoop(material, 6.0 * r, 31);
        VecX dq = VecX::Zero(apart.numDofs());
        for (int i = apart.numNodes() / 2; i < apart.numNodes(); ++i)
            dq[Rod::dofX(i) + 2] = -0.05;  // far below the first half
        const SelfContact self(apart, 5e6);
        const double alpha = self.collisionFreeStep(apart.q, dq);
        check(alpha > 0.0 && alpha < 6.0 * r / 0.05, "collisionFreeStep stops before the crossing", alpha);

        // Newton takes many steps in a row. They must not creep through together either.
        VecX q = apart.q;
        for (int k = 0; k < 100; ++k)
            q += self.collisionFreeStep(q, dq) * dq;
        const double closest = 2.0 * r - self.maxPenetration(q);
        check(closest > 0.15 * 2.0 * r, "100 such steps stay apart (distance / diameter)", closest / (2.0 * r));

        check(self.collisionFreeStep(apart.q, -dq) == 1.0, "collisionFreeStep: moving apart is free",
              self.collisionFreeStep(apart.q, -dq));
        VecX rigid = VecX::Zero(apart.numDofs());
        for (int i = 0; i < apart.numNodes(); ++i)
            rigid[Rod::dofX(i)] = 1.0;
        check(self.collisionFreeStep(apart.q, rigid) == 1.0, "collisionFreeStep: common translation is free",
              self.collisionFreeStep(apart.q, rigid));
    }

    return testResult();
}
