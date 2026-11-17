#pragma once

#include "BoundaryConditions.h"
#include "Rod.h"
#include "RodEnergy.h"

#include <vector>

struct NewtonSettings
{
    int maxIterations = 30;
    double gradientTolerance = 1e-9;  // stop when the largest force on a free unknown is below this
    double stepTolerance = 1e-12;     // or when the Newton step gets this small
    int maxLineSearchHalvings = 30;
};

// What happened during the last step()
struct StepReport
{
    int iterations = 0;
    bool converged = false;
    double gradientNorm = 0.0;            
    std::vector<double> objectiveHistory; 
};

// Advances the rod in time with implicit Euler. Each step minimizes the objective function with Newton's method and a backtracking line search.
class Simulator
{
public:
    Simulator(const Rod& rod, const BoundaryConditions& boundaryConditions);
    Simulator(const Simulator&) = delete;
    Simulator& operator=(const Simulator&) = delete;

    void step();

    Rod& rod() { return rod_; }
    const Rod& rod() const { return rod_; }
    BoundaryConditions& boundaryConditions() { return bc_; }
    double time() const { return time_; }
    const StepReport& lastReport() const { return report_; }

    double kineticEnergy() const;        
    double gravitationalEnergy() const;  
    double elasticEnergy() const;        

    double timeStep = 1.0 / 60.0;     
    Vec3 gravity = Vec3(0, 0, -9.81);  
    NewtonSettings newton;

private:
    // Gravity force per unknown: node mass * gravity for x, y, z; 0 for theta.
    VecX gravityForce() const;

    double objective(const VecX& q, const VecX& qHat, const VecX& gravityForce) const;

    Rod rod_;  
    BoundaryConditions bc_;
    RodEnergy energy_;
    double time_ = 0.0;
    StepReport report_;
};
