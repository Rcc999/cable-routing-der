#pragma once

#include "BoundaryConditions.h"
#include "Contact.h"
#include "Gripper.h"
#include "Plasticity.h"
#include "Rod.h"
#include "RodEnergy.h"

#include <optional>
#include <vector>

struct NewtonSettings
{
    int maxIterations = 50;
    double gradientTolerance = 1e-9;  // stop when the largest force on a free unknown is below this
    double stepTolerance = 1e-12;     // or when the Newton step gets this small
    int maxLineSearchHalvings = 30;

    // What to do when the exact Hessian is indefinite (buckling, strands slipping past each other).
    // false: project every element's Hessian to be positive definite. Robust, but makes the rod look
    //        much stiffer than it is, which can take hundreds of tiny steps in scenes with knots.
    // true:  first try the exact Hessian with extra inertia c * M / h^2, for growing c.
    bool tryInertiaShift = false;
};

// What happened during the last step()
struct StepReport
{
    int iterations = 0;
    bool converged = false;
    double gradientNorm = 0.0;
    std::vector<double> objectiveHistory;
};

// Advances the rod in time with implicit Euler. Each step updates kinematic
// grippers, minimizes the incremental potential with Newton's method and a
// backtracking line search, and time-parallel transports the reference frames.
class Simulator
{
public:
    Simulator(const Rod& rod, const BoundaryConditions& boundaryConditions, const ContactScene& contact = ContactScene{},
              std::vector<Gripper> grippers = {});
    Simulator(const Simulator&) = delete;
    Simulator& operator=(const Simulator&) = delete;

    void step();

    Rod& rod() { return rod_; }
    const Rod& rod() const { return rod_; }
    BoundaryConditions& boundaryConditions() { return bc_; }
    const ContactScene& contactScene() const { return contact_.scene(); }
    const std::vector<Gripper>& grippers() const { return grippers_; }
    double time() const { return time_; }
    const StepReport& lastReport() const { return report_; }

    double kineticEnergy() const;
    double gravitationalEnergy() const;
    double elasticEnergy() const;
    double stretchEnergy() const;
    double bendEnergy() const;
    double twistEnergy() const;
    double contactEnergy() const;
    double frictionEnergy() const;
    double maxPegPenetration() const;
    double maxClipPenetration() const;
    double clipSeatedFraction(int clip) const;
    bool fixturesActive() const { return contact_.fixturesActive(); }
    double maxRingPenetration() const;
    double maxSelfPenetration() const;
    std::optional<double> threadedArcLength(int ring) const;
    int activeFrictionContacts() const;

    double timeStep = 1.0 / 60.0;
    Vec3 gravity = Vec3(0, 0, -9.81);
    NewtonSettings newton;
    PlasticityParams plasticity;

private:
    // Gravity force per unknown: node mass * gravity for x, y, z; 0 for theta.
    VecX gravityForce() const;

    double objective(const VecX& q, const VecX& qHat, const VecX& gravityForce) const;

    Rod rod_;
    BoundaryConditions bc_;
    RodEnergy energy_;
    ContactEnergy contact_;
    std::vector<Gripper> grippers_;
    double time_ = 0.0;
    StepReport report_;
};
