#include "Gripper.h"

#include <algorithm>
#include <stdexcept>

Gripper::Gripper(int node, int neighborNode, int edge, double neighborDistance)
    : node_(node), neighborNode_(neighborNode), edge_(edge), neighborDistance_(neighborDistance)
{
}

void Gripper::addWaypoint(const GripperWaypoint& wp)
{
    if (!waypoints_.empty() && wp.time < waypoints_.back().time)
        throw std::invalid_argument("Gripper waypoints must have non-decreasing times");

    GripperWaypoint normalized = wp;
    if (normalized.tangent.squaredNorm() > 0.0)
        normalized.tangent.normalize();
    waypoints_.push_back(normalized);
}

GripperWaypoint Gripper::evaluate(double time) const
{
    if (waypoints_.empty())
        return GripperWaypoint{};
    if (time <= waypoints_.front().time || waypoints_.size() == 1)
        return waypoints_.front();
    if (time >= waypoints_.back().time)
        return waypoints_.back();

    // Find segment [k, k+1] containing `time`.
    size_t k = 0;
    while (k + 1 < waypoints_.size() && waypoints_[k + 1].time < time)
        ++k;

    const GripperWaypoint& a = waypoints_[k];
    const GripperWaypoint& b = waypoints_[k + 1];
    const double dt = b.time - a.time;
    double s = (dt > 0.0) ? std::clamp((time - a.time) / dt, 0.0, 1.0) : 1.0;
    if (smoothstep_)
        s = s * s * (3.0 - 2.0 * s);

    GripperWaypoint out;
    out.time = time;
    out.position = (1.0 - s) * a.position + s * b.position;
    out.theta = (1.0 - s) * a.theta + s * b.theta;

    Vec3 t = (1.0 - s) * a.tangent + s * b.tangent;
    if (t.squaredNorm() > 1e-24)
        out.tangent = t.normalized();
    else
        out.tangent = a.tangent;
    return out;
}

void Gripper::unfix(BoundaryConditions& bc) const
{
    bc.unfixNodePosition(node_);
    if (neighborNode_ >= 0)
        bc.unfixNodePosition(neighborNode_);
    if (edge_ >= 0)
        bc.unfixEdgeTheta(edge_);
}

void Gripper::fix(double time, BoundaryConditions& bc) const
{
    if (waypoints_.empty())
        return;

    const GripperWaypoint wp = evaluate(time);
    bc.fixNodePosition(node_, wp.position);
    if (neighborNode_ >= 0)
        bc.fixNodePosition(neighborNode_, wp.position + neighborDistance_ * wp.tangent);
    if (edge_ >= 0)
        bc.fixEdgeTheta(edge_, wp.theta);
}

void Gripper::apply(double time, BoundaryConditions& bc) const
{
    if (waypoints_.empty())
        return;

    if (!isActive(time))
    {
        unfix(bc);
        return;
    }

    fix(time, bc);
}
