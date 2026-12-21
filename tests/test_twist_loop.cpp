// Twisted cable that closes a loop on itself (twist-buckling scene with a lot of twist and slack).
//
// Turning one clamp by n turns sets the link of the cable, which splits into twist Tw (of the
// material around the centerline) and writhe Wr (coiling of the centerline): n = Tw + Wr
// (Calugareanu's theorem). Bending and coiling only trade one for the other. The sum changes only
// when the cable passes through itself, and then by exactly 2. So:
//  1. with self-contact, Tw + Wr equals the applied turns in every step, and the loop winds up,
//  2. without self-contact, the cable passes through itself and loses an even number of turns,
//  3. the default scene, which never touches itself, is the same with and without self-contact.

#include "Check.h"
#include "scenes/Scenes.h"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

namespace
{

// Writhe of the centerline, continued straight from both clamps to far away: the Gauss integral,
// which for two straight segments is a solid angle (Klenin and Langowski 2000).
double writhe(const Rod& rod)
{
    std::vector<Vec3> x;
    x.push_back(rod.position(0) - Vec3(100.0, 0, 0));
    for (int i = 0; i < rod.numNodes(); ++i)
        x.push_back(rod.position(i));
    x.push_back(x.back() + Vec3(100.0, 0, 0));

    double sum = 0.0;
    for (size_t i = 0; i + 1 < x.size(); ++i)
    {
        for (size_t j = i + 2; j + 1 < x.size(); ++j)
        {
            const Vec3 r13 = x[j] - x[i], r14 = x[j + 1] - x[i];
            const Vec3 r23 = x[j] - x[i + 1], r24 = x[j + 1] - x[i + 1];
            const Vec3 n[4] = {r13.cross(r14), r14.cross(r24), r24.cross(r23), r23.cross(r13)};
            const double orientation = (x[j + 1] - x[j]).cross(x[i + 1] - x[i]).dot(r13);
            double angle = 0.0;
            for (int k = 0; k < 4; ++k)
            {
                const double norms = n[k].norm() * n[(k + 1) % 4].norm();
                if (norms > 0.0)
                    angle += std::asin(std::clamp(n[k].dot(n[(k + 1) % 4]) / norms, -1.0, 1.0));
            }
            sum += (orientation > 0.0) ? angle : (orientation < 0.0 ? -angle : 0.0);
        }
    }
    return sum / (2.0 * std::numbers::pi);
}

struct LoopResult
{
    double maxLinkError = 0.0;  // |Tw + Wr - applied turns| over all steps
    double twist = 0.0;         // at the end, in turns
    double writhe = 0.0;        // at the end
    double maxPenetration = 0.0;
    int notConverged = 0;
    MatX3 positions;
};

LoopResult runLoop(const SceneSettings& settings)
{
    auto sim = makeTwistBuckling(settings);
    LoopResult res;
    while (sim->time() < 4.0)
    {
        sim->step();
        const Rod& rod = sim->rod();
        res.notConverged += !sim->lastReport().converged;
        res.twist = rod.nodeTwists().sum() / (2.0 * std::numbers::pi);
        res.writhe = writhe(rod);
        const double applied = rod.theta(rod.numEdges() - 1) / (2.0 * std::numbers::pi);
        res.maxLinkError = std::max(res.maxLinkError, std::abs(res.twist + res.writhe - applied));
        res.maxPenetration = std::max(res.maxPenetration, sim->maxSelfPenetration() / settings.material.radius);
    }
    res.positions = sim->rod().positions();
    return res;
}

}  // namespace

int main()
{
    SceneSettings settings;
    settings.numNodes = 101;
    settings.twistTurns = 6.0;
    settings.slackFraction = 0.35;

    const LoopResult loop = runLoop(settings);
    std::printf("       self-contact:    Tw %.3f + Wr %.3f = %.3f turns (applied: %.1f)\n", loop.twist, loop.writhe,
                loop.twist + loop.writhe, settings.twistTurns);
    check(loop.notConverged == 0, "every Newton step converged", loop.notConverged);
    check(loop.maxLinkError < 0.01, "Tw + Wr = applied turns in every step (max error)", loop.maxLinkError);
    check(std::abs(loop.writhe) > 2.0, "the loop winds up (writhe)", loop.writhe);
    check(loop.maxPenetration > 0.0 && loop.maxPenetration < 0.05, "strands touch and overlap < 5 % of r",
          loop.maxPenetration);

    settings.selfContact = false;
    const LoopResult ghost = runLoop(settings);
    const double lost = settings.twistTurns - ghost.twist - ghost.writhe;
    std::printf("       no self-contact: Tw %.3f + Wr %.3f = %.3f turns\n", ghost.twist, ghost.writhe,
                ghost.twist + ghost.writhe);
    check(lost > 1.0 && std::abs(lost / 2.0 - std::round(lost / 2.0)) < 0.01,
          "no self-contact: loses an even number of turns", lost);

    SceneSettings standard;
    const LoopResult on = runLoop(standard);
    standard.selfContact = false;
    const LoopResult off = runLoop(standard);
    const double difference = (on.positions - off.positions).cwiseAbs().maxCoeff();
    check(difference == 0.0, "default scene: unchanged by self-contact (max diff.)", difference);

    return testResult();
}
