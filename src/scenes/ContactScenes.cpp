// Contact & topological interaction scenes:
//   - Overhand knot tightening (self-contact + friction)
//   - Ring clip hold vs. slip (torus contact + Coulomb friction)

#include "scenes/SceneHelpers.h"
#include "scenes/Scenes.h"

#include <cmath>
#include <numbers>
#include <vector>

std::unique_ptr<Simulator> makeOverhandKnot(const SceneSettings& settings)
{
    const double r = settings.material.radius;
    const double spacing = 3.0 * r;       // node spacing, fine enough for the tight loop
    const double loopRadius = 0.028;      // of the loose knot [m]
    const double braidLength = 0.040;     // x-range over which the two strands wind around each other [m]
    const double halfSpan = 0.11;         // x of the grippers at the start [m]
    const double halfSpanPulled = 0.175;  // and at the end [m]

    // An elastic overhand knot is a circular loop in the xz-plane closed by a braid: where the
    // incoming strand A and the outgoing strand B run side by side, they wind around each other by
    // three half-turns (a single one would be a plain curl that opens when pulled). On the left A
    // is the straight tail and B belongs to the loop; on the right it is the other way round.
    const double half = 0.5 * braidLength;
    const double gap = 1.5 * r;  // half the distance of the strands in the middle of the braid
    const auto braid = [&](double x, double phase)
    {
        const double u = x / braidLength + 0.5;
        const double turns = scene_helpers::smoothstep(u);
        const double psi = phase + (3.0 * turns - 0.5) * std::numbers::pi;
        const double halfRise = 0.5 * (loopRadius - std::sqrt(loopRadius * loopRadius - x * x));
        const double offset = gap + halfRise;
        return Vec3(x, offset * std::cos(psi), halfRise + offset * std::sin(psi));
    };

    std::vector<Vec3> points;
    const int samples = 400;
    points.push_back(Vec3(-halfSpan, 0.0, -gap));
    for (int i = 0; i <= samples; ++i)
        points.push_back(braid(braidLength * i / samples - half, 0.0));  // strand A
    const double open = std::asin(half / loopRadius);
    for (int i = 1; i < samples; ++i)
    {
        const double phi = open + (2.0 * std::numbers::pi - 2.0 * open) * i / samples;
        points.push_back(Vec3(loopRadius * std::sin(phi), 0.0, gap + loopRadius * (1.0 - std::cos(phi))));
    }
    for (int i = 0; i <= samples; ++i)
        points.push_back(braid(braidLength * i / samples - half, std::numbers::pi));  // strand B
    points.push_back(Vec3(halfSpan, 0.0, -gap));

    const Rod rod(scene_helpers::resampleEvenly(points, spacing), settings.material);
    const int n = rod.numNodes();

    ContactScene contact;
    contact.stiffness = 2e7;
    contact.selfContact = settings.selfContact;
    contact.selfFriction = settings.selfFriction;

    // Pull both ends outwards. The right gripper leaves its edge free to spin, so that no twist
    // builds up.
    Gripper left(0, 1, 0, rod.restEdgeLength(0));
    Gripper right(n - 1, n - 2, -1, rod.restEdgeLength(n - 2));
    BoundaryConditions bc(rod.numDofs());
    for (Gripper* g : {&left, &right})
    {
        const double side = (g == &left) ? -1.0 : 1.0;
        const Vec3 inward(-side, 0.0, 0.0);
        g->setSmoothstep(true);
        g->addWaypoint({0.0, Vec3(side * halfSpan, 0.0, -gap), inward, 0.0});
        g->addWaypoint({0.5, Vec3(side * halfSpan, 0.0, -gap), inward, 0.0});
        g->addWaypoint({kKnotPullEnd, Vec3(side * halfSpanPulled, 0.0, -gap), inward, 0.0});
        g->apply(0.0, bc);
    }

    auto sim = std::make_unique<Simulator>(rod, bc, contact, std::vector<Gripper>{left, right});
    sim->gravity = Vec3::Zero();
    sim->newton.maxIterations = 100;
    sim->newton.tryInertiaShift = true;
    return sim;
}

SceneSettings ringClipSettings()
{
    SceneSettings settings;
    settings.material.youngsModulus = 2e6;
    return settings;
}

std::unique_ptr<Simulator> makeRingClip(const SceneSettings& settings)
{
    const double r = settings.material.radius;
    const double spacing = 0.002;     // less than the contact radius of the wire [m]
    const double leftLength = 0.28;   // hanging left of the ring at the start [m]
    const double rightLength = 0.08;  // hanging right of it [m]
    // Pulled through before the release: leaves the left side 1.5 times as long as the right one.
    const double pull = leftLength - 0.6 * (leftLength + rightLength);

    // The cable rests on the lowest point of the wire, which is put at the origin.
    ContactScene contact;
    contact.stiffness = 2e7;
    contact.ringFriction = settings.ringFriction;
    contact.frictionEpsV = 1e-4;  // the cable should hold still after the release, not creep
    RingClip ring;
    ring.center = Vec3(0.0, 0.0, ring.ringRadius);
    contact.rings.push_back(ring);

    // Start as an arch over the wire with both sides hanging straight down.
    const double archRadius = 0.012;
    const double top = ring.wireRadius + r;
    const double halfArch = 0.5 * std::numbers::pi * archRadius;
    std::vector<Vec3> points = {Vec3(-archRadius, 0.0, top - archRadius - (leftLength - halfArch))};
    for (int i = 0; i <= 100; ++i)
    {
        const double phi = std::numbers::pi * (1.0 - i / 100.0);
        points.push_back(Vec3(archRadius * std::cos(phi), 0.0, top - archRadius + archRadius * std::sin(phi)));
    }
    points.push_back(Vec3(archRadius, 0.0, top - archRadius - (rightLength - halfArch)));
    const Rod rod(scene_helpers::resampleEvenly(points, spacing), settings.material);
    const int n = rod.numNodes();

    Gripper gripper(n - 1);
    gripper.setSmoothstep(true);
    const Vec3 start = rod.position(n - 1);
    gripper.addWaypoint({0.0, start, Vec3::UnitZ(), 0.0});
    gripper.addWaypoint({0.5, start, Vec3::UnitZ(), 0.0});
    gripper.addWaypoint({2.0, start - Vec3(0.0, 0.0, pull), Vec3::UnitZ(), 0.0});
    gripper.setReleaseTime(kRingReleaseTime);

    BoundaryConditions bc(rod.numDofs());
    gripper.apply(0.0, bc);

    auto sim = std::make_unique<Simulator>(rod, bc, contact, std::vector<Gripper>{gripper});
    sim->newton.maxIterations = 100;
    return sim;
}
