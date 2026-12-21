// Overhand knot pulled tight (self-contact in a full simulation):
//  1. the knot tightens but stays tied: every Newton step converges, the strands overlap by less
//     than 5 % of r, and the knot determinant stays 3 (overhand knot; 1 = not knotted),
//  2. without self-contact the same motion unties it: the strands pass through each other,
//  3. energy balance: without friction all the work of the grippers goes into bending the cable;
//     with friction they have to do more,
//  4. theory for a thin cable: the knot is a circular loop of radius R that takes up 2 pi R of the
//     length, so its bending energy is pi B / R (Audoly et al. 2007, Elastic knots). The finite
//     thickness adds a correction of order sqrt(r / R), which must vanish for r -> 0,
//  5. a violently shaken knot (strands moving several diameters per step) does not come untied.

#include "Check.h"
#include "scenes/Scenes.h"

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <vector>

namespace
{

// Determinant of the knot formed by the cable when its ends are joined far away. Computed from the
// crossings in a projection: every crossing gives one equation 2 * over = under_before + under_after
// between the arcs of the diagram, and the determinant is that of the system without its last row
// and column. Valid as long as the ends are the outermost points in x.
int knotDeterminant(const Rod& rod)
{
    // Look along a generic direction close to y (the loop lies roughly in the xz-plane).
    const Vec3 view = Vec3(0.031, 1.0, 0.057).normalized();
    const Vec3 ex = (Vec3::UnitX() - view.x() * view).normalized();
    const Vec3 ez = ex.cross(view);

    struct Crossing
    {
        double over, under;  // position along the cable, in edges
    };
    std::vector<Crossing> crossings;
    for (int i = 0; i < rod.numEdges(); ++i)
    {
        const Vec3 a = rod.position(i), da = rod.position(i + 1) - a;
        for (int j = i + 2; j < rod.numEdges(); ++j)
        {
            const Vec3 b = rod.position(j), db = rod.position(j + 1) - b;
            Eigen::Matrix2d A;
            A << da.dot(ex), -db.dot(ex), da.dot(ez), -db.dot(ez);
            if (std::abs(A.determinant()) < 1e-20)
                continue;
            const Vec2 st = A.inverse() * Vec2((b - a).dot(ex), (b - a).dot(ez));
            if (st.minCoeff() < 0.0 || st.maxCoeff() >= 1.0)
                continue;
            const bool aOnTop = (a + st[0] * da - b - st[1] * db).dot(view) > 0.0;
            const double si = i + st[0], sj = j + st[1];
            crossings.push_back(aOnTop ? Crossing{si, sj} : Crossing{sj, si});
        }
    }

    const int n = static_cast<int>(crossings.size());
    if (n < 2)
        return 1;

    // An arc runs from one under-crossing to the next; the last one continues as the first.
    const auto arcAt = [&](double s)
    {
        int arc = 0;
        for (const Crossing& c : crossings)
            arc += c.under < s;
        return arc % n;
    };
    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(n, n);
    for (int c = 0; c < n; ++c)
    {
        const int before = arcAt(crossings[c].under);
        M(c, arcAt(crossings[c].over)) += 2.0;
        M(c, before) -= 1.0;
        M(c, (before + 1) % n) -= 1.0;
    }
    return static_cast<int>(std::lround(std::abs(M.topLeftCorner(n - 1, n - 1).determinant())));
}

struct PullResult
{
    int notConverged = 0;
    int untied = 0;  // checks at which the cable was not an overhand knot
    int lastDeterminant = 0;
    double maxPenetration = 0.0;  // relative to r
    double work = 0.0;            // done by the grippers after the start of the pull [J]
    double bendStart = 0.0;
    double bendEnd = 0.0;
};

PullResult pullKnot(const SceneSettings& settings)
{
    auto sim = makeOverhandKnot(settings);
    const double r = settings.material.radius;
    const double EA = settings.material.stretchStiffness();
    const int last = sim->rod().numEdges() - 1;
    const auto span = [&] { return sim->rod().position(last + 1).x() - sim->rod().position(0).x(); };

    PullResult res;
    const double pullStart = 0.5;
    double previousSpan = span(), previousTension = 0.0;
    int step = 0;
    while (sim->time() < kKnotPullEnd - 0.5 * sim->timeStep)
    {
        sim->step();
        res.notConverged += !sim->lastReport().converged;
        if (settings.selfContact)
            res.maxPenetration = std::max(res.maxPenetration, sim->maxSelfPenetration() / r);
        if (++step % 10 == 0)
        {
            res.lastDeterminant = knotDeterminant(sim->rod());
            res.untied += res.lastDeterminant != 3;
        }

        // The grippers hold the first and last edge; their force is the tension next to those.
        const VecX strain = sim->rod().edgeStrains();
        const double tension = 0.5 * EA * (strain[1] + strain[last - 1]);
        if (sim->time() <= pullStart)
            res.bendStart = sim->bendEnergy();
        else
            res.work += 0.5 * (tension + previousTension) * (span() - previousSpan);
        previousSpan = span();
        previousTension = tension;
    }
    res.bendEnd = sim->bendEnergy();
    return res;
}

// Bending energy of the resting loose knot, relative to pi * B / R of a circular loop.
double loopEnergyRatio(double radius, double& sqrtThickness)
{
    SceneSettings settings;
    settings.material.radius = radius;
    settings.selfFriction = 0.0;
    auto sim = makeOverhandKnot(settings);
    sim->timeStep = 0.02;
    while (sim->time() < 0.5)  // the grippers start to pull afterwards
        sim->step();

    const Rod& rod = sim->rod();
    double length = 0.0;
    for (int e = 0; e < rod.numEdges(); ++e)
        length += rod.restEdgeLength(e);
    const double R = (length - (rod.position(rod.numNodes() - 1) - rod.position(0)).norm()) / (2.0 * std::numbers::pi);
    sqrtThickness = std::sqrt(radius / R);
    return sim->bendEnergy() * R / (std::numbers::pi * settings.material.bendStiffness());
}

// Give the loose knot a smooth random velocity and return its determinant half a second later.
int shakenKnotDeterminant(double speed, int seed)
{
    auto sim = makeOverhandKnot(SceneSettings{});
    Rod& rod = sim->rod();
    const int n = rod.numNodes();
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal;
    const int modes = 6;
    for (int m = 1; m <= modes; ++m)
    {
        const Vec3 amplitude(normal(rng), normal(rng), normal(rng));
        for (int i = 2; i < n - 2; ++i)
            rod.v.segment<3>(Rod::dofX(i)) +=
                speed / std::sqrt(modes) * std::sin(m * std::numbers::pi * i / (n - 1)) * amplitude;
    }
    for (int s = 0; s < 30; ++s)
        sim->step();
    return knotDeterminant(rod);
}

}  // namespace

int main()
{
    // 1. Default scene
    SceneSettings settings;
    const PullResult tied = pullKnot(settings);
    check(tied.notConverged == 0, "knot: every Newton step converged", tied.notConverged);
    check(tied.maxPenetration < 0.05, "knot: strands overlap < 5 % of r", tied.maxPenetration);
    check(tied.untied == 0, "knot: stays an overhand knot (determinant 3)", tied.lastDeterminant);
    check(tied.bendEnd > 2.0 * tied.bendStart, "knot: tightens (bending energy ratio)", tied.bendEnd / tied.bendStart);

    // 2. Same motion without self-contact
    SceneSettings ghost = settings;
    ghost.selfContact = false;
    const PullResult passed = pullKnot(ghost);
    check(passed.lastDeterminant == 1, "no self-contact: knot falls apart (determinant 1)", passed.lastDeterminant);
    check(passed.bendEnd < 0.1 * tied.bendEnd, "no self-contact: cable straightens (bend energy / knot's)",
          passed.bendEnd / tied.bendEnd);

    // 3. Work of the grippers against stored bending energy
    SceneSettings smooth = settings;
    smooth.selfFriction = 0.0;
    const PullResult frictionless = pullKnot(smooth);
    const double smoothRatio = frictionless.work / (frictionless.bendEnd - frictionless.bendStart);
    const double roughRatio = tied.work / (tied.bendEnd - tied.bendStart);
    std::printf("       work / stored energy: %.3f without friction, %.3f with mu = %.2f\n", smoothRatio, roughRatio,
                settings.selfFriction);
    check(std::abs(smoothRatio - 1.0) < 0.10, "no friction: work = bending energy (rel. error)",
          std::abs(smoothRatio - 1.0));
    check(roughRatio > 1.2, "friction dissipates energy (work / stored)", roughRatio);

    // 4. Thin-cable limit
    double x1 = 0.0, x2 = 0.0;
    const double y1 = loopEnergyRatio(1e-3, x1);
    const double y2 = loopEnergyRatio(5e-4, x2);
    const double limit = y2 - x2 * (y1 - y2) / (x1 - x2);
    std::printf("       E R / (pi B) = %.3f (r = 1 mm), %.3f (r = 0.5 mm), %.3f extrapolated to r = 0\n", y1, y2,
                limit);
    check(y1 > y2 && y2 > 1.0, "loop energy approaches theory from above", y2);
    check(std::abs(limit - 1.0) < 0.06, "thin cable: E = pi B / R (rel. error)", std::abs(limit - 1.0));

    // 5. Shaken at 10 m/s = 80 cable diameters per step
    int untied = 0;
    for (int seed = 0; seed < 3; ++seed)
        untied += shakenKnotDeterminant(10.0, seed) != 3;
    check(untied == 0, "shaken knots stay tied (untied out of 3)", untied);

    return testResult();
}
