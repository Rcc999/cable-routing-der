#include "Simulator.h"

#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <utility>

Simulator::Simulator(const Rod& rod, const BoundaryConditions& boundaryConditions, const ContactScene& contact,
                     std::vector<Gripper> grippers)
    : rod_(rod), bc_(boundaryConditions), energy_(rod_), contact_(rod_, contact), grippers_(std::move(grippers))
{
    // The last node's theta has no associated edge and must always stay fixed.
    bc_.fixUnusedLastTheta(rod_.numNodes());
}

void Simulator::step()
{
    const double h = timeStep;
    const double nextTime = time_ + h;
    const VecX& M = rod_.massPerDof();
    const VecX fg = gravityForce();

    // Advance scripted grippers to the target time t + h.
    // Unfix inactive grippers first, then apply active ones so an overlapping
    // hand-over never unfixes DOFs held by the incoming gripper.
    for (const Gripper& gripper : grippers_)
        if (!gripper.isActive(nextTime))
            gripper.unfix(bc_);
    for (const Gripper& gripper : grippers_)
        if (gripper.isActive(nextTime))
            gripper.fix(nextTime, bc_);

    contact_.setTime(nextTime);

    // Snapshot active contacts at start of step for lagged Coulomb friction.
    contact_.updateFrictionState(rod_.q, h);

    // Prediction: where the rod goes if it just keeps its velocity.
    const VecX qPrev = rod_.q;
    const VecX qHat = rod_.q + h * rod_.v;

    // Start Newton from the prediction, with fixed unknowns at their prescribed values.
    // A fast cable could already have passed through a peg, clip wall, ring or another strand there,
    // and the penalty would push it out the wrong side, so stop the free unknowns before the first
    // collision. Gripped nodes still move all the way: a gripper must not jump across one of these
    // within one step.
    VecX q = qHat;
    bc_.apply(q);
    const double alphaStart = contact_.collisionFreeStep(qPrev, q - qPrev);
    if (alphaStart < 1.0)
    {
        q = qPrev + alphaStart * (q - qPrev);
        bc_.apply(q);
    }

    // M / h^2 as a sparse diagonal matrix added to the energy Hessian every iteration.
    SparseMat inertiaHessian(rod_.numDofs(), rod_.numDofs());
    inertiaHessian.setIdentity();
    inertiaHessian.diagonal() = M / (h * h);

    report_ = StepReport{};
    double phi = objective(q, qHat, fg);
    report_.objectiveHistory.push_back(phi);

    Eigen::SimplicialLDLT<SparseMat> solver;

    for (int it = 0; it < newton.maxIterations; ++it)
    {
        auto assembleSystem = [&](bool projectHessian, VecX& gOut, SparseMat& HOut)
        {
            double energy = 0.0;
            VecX energyGradient;
            SparseMat energyHessian;
            energy_.evalWithHessian(q, energy, energyGradient, energyHessian, projectHessian);

            if (!contact_.empty())
            {
                double contactE = 0.0;
                VecX contactG;
                SparseMat contactH;
                contact_.evalWithHessian(q, contactE, contactG, contactH, projectHessian);
                energyGradient += contactG;
                energyHessian += contactH;
            }

            if (contact_.hasActiveFriction())
            {
                double frictionE = 0.0;
                VecX frictionG;
                SparseMat frictionH;
                contact_.evalFrictionWithHessian(q, frictionE, frictionG, frictionH);
                energyGradient += frictionG;
                energyHessian += frictionH;
            }

            gOut = M.cwiseProduct(q - qHat) / (h * h) - fg + energyGradient;
            HOut = energyHessian + inertiaHessian;
        };

        // Try exact Hessian first for quadratic Newton convergence; fall back to
        // per-element SPD projection whenever the exact Hessian is indefinite.
        VecX g;
        SparseMat H;
        assembleSystem(/*projectHessian=*/false, g, H);

        // Remove fixed unknowns, then check convergence.
        bc_.zeroFixed(g);
        report_.gradientNorm = g.lpNorm<Eigen::Infinity>();
        if (report_.gradientNorm < newton.gradientTolerance)
        {
            report_.converged = true;
            break;
        }
        bc_.maskHessian(H);

        VecX dq;
        const auto solveIfPositiveDefinite = [&]
        {
            solver.compute(H);
            if (solver.info() != Eigen::Success || solver.vectorD().minCoeff() <= 0.0)
                return false;
            dq = solver.solve(-g);
            return dq.allFinite() && g.dot(dq) < 0.0;
        };
        bool validStep = solveIfPositiveDefinite();

        if (!validStep && newton.tryInertiaShift)
        {
            for (double c = 1.0; c < 1e7 && !validStep; c *= 10.0)
            {
                H += 0.9 * c * inertiaHessian;  // adds up to c * M / h^2 (up to 10 % for the first)
                validStep = solveIfPositiveDefinite();
            }
            // Running into a collision means it is heading for the far side of a ring or strand.
            // The more cautious projection below then finds its way back, this one may not.
            validStep = validStep && contact_.collisionFreeStep(q, dq) == 1.0;
        }

        if (!validStep)
        {
            assembleSystem(/*projectHessian=*/true, g, H);
            bc_.zeroFixed(g);
            bc_.maskHessian(H);
            solver.compute(H);
            if (solver.info() != Eigen::Success)
                break;
            dq = solver.solve(-g);
            if (!dq.allFinite() || g.dot(dq) >= 0.0)
                break;
        }

        // Backtracking line search until Phi decreases and is finite, starting from the longest
        // step that does not cross a peg, clip wall, ring or other strand.
        double alpha = contact_.collisionFreeStep(q, dq);
        VecX qNew = q + alpha * dq;
        double phiNew = objective(qNew, qHat, fg);

        // Close to the minimum the expected decrease drops below the rounding error of Phi, and
        // comparing values would reject good steps at random. Trust the Newton step there; the
        // gradient test above still decides when the solve is done.
        const double roundoff = 1e-12 * std::max(std::abs(phi), 1e-3);
        const double allowed = (-g.dot(dq) < roundoff) ? phi + roundoff : phi;

        for (int k = 0; k < newton.maxLineSearchHalvings && !(phiNew <= allowed); ++k)
        {
            alpha *= 0.5;
            qNew = q + alpha * dq;
            phiNew = objective(qNew, qHat, fg);
        }
        if (!(phiNew <= allowed))
            break;

        q = qNew;
        phi = phiNew;
        report_.objectiveHistory.push_back(phi);
        report_.iterations = it + 1;

        // Judge the full Newton step: a step cut short by a collision is not convergence.
        if (dq.lpNorm<Eigen::Infinity>() < newton.stepTolerance)
        {
            report_.converged = true;
            break;
        }
    }

    rod_.v = (q - qPrev) / h;
    rod_.q = q;
    rod_.updateFrames();
    plasticity::updateRestCurvature(rod_, plasticity, h);
    time_ = nextTime;
}

VecX Simulator::gravityForce() const
{
    VecX fg = VecX::Zero(rod_.numDofs());
    for (int i = 0; i < rod_.numNodes(); ++i)
        fg.segment<3>(Rod::dofX(i)) = rod_.massPerDof()[Rod::dofX(i)] * gravity;
    return fg;
}

double Simulator::objective(const VecX& q, const VecX& qHat, const VecX& gravityForce) const
{
    const double h = timeStep;
    const VecX d = q - qHat;
    const double inertia = 0.5 / (h * h) * d.dot(rod_.massPerDof().cwiseProduct(d));
    return inertia - gravityForce.dot(q) + energy_.value(q) + contact_.value(q) + contact_.frictionValue(q);
}

double Simulator::kineticEnergy() const
{
    return 0.5 * rod_.v.dot(rod_.massPerDof().cwiseProduct(rod_.v));
}

double Simulator::gravitationalEnergy() const
{
    return -gravityForce().dot(rod_.q);
}

double Simulator::elasticEnergy() const
{
    return energy_.value(rod_.q);
}

double Simulator::stretchEnergy() const
{
    return energy_.stretchValue(rod_.q);
}

double Simulator::bendEnergy() const
{
    return energy_.bendValue(rod_.q);
}

double Simulator::twistEnergy() const
{
    return energy_.twistValue(rod_.q);
}

double Simulator::contactEnergy() const
{
    return contact_.value(rod_.q);
}

double Simulator::frictionEnergy() const
{
    return contact_.frictionValue(rod_.q);
}

double Simulator::maxPegPenetration() const
{
    return contact_.maxPegPenetration(rod_.q);
}

double Simulator::maxClipPenetration() const
{
    return contact_.maxClipPenetration(rod_.q);
}

double Simulator::clipSeatedFraction(int clip) const
{
    return contact_.clipSeatedFraction(rod_.q, clip);
}

double Simulator::maxRingPenetration() const
{
    return contact_.maxRingPenetration(rod_.q);
}

double Simulator::maxSelfPenetration() const
{
    return contact_.maxSelfPenetration(rod_.q);
}

std::optional<double> Simulator::threadedArcLength(int ring) const
{
    return contact_.threadedArcLength(rod_.q, ring);
}

int Simulator::activeFrictionContacts() const
{
    return contact_.numActiveFrictionContacts();
}
