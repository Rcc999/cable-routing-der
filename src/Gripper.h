#pragma once

#include "BoundaryConditions.h"
#include "Types.h"

#include <limits>
#include <vector>

// One keyframe along a kinematic gripper trajectory.
struct GripperWaypoint
{
    double time = 0.0;
    Vec3 position = Vec3::Zero();
    Vec3 tangent = Vec3::UnitX();  // unit vector from grasped node toward neighborNode
    double theta = 0.0;            // edge angle if controlled
};

// Scripted kinematic gripper that prescribes a node (and optionally an adjacent
// node for clamped orientation and/or an edge twist angle) along waypoints.
class Gripper
{
public:
    // node:             primary grasped node index
    // neighborNode:     adjacent node index for clamped orientation (-1 if pinned only)
    // edge:             edge index whose theta is prescribed (-1 if theta is free)
    // neighborDistance: rest distance from node to neighborNode (used when neighborNode >= 0)
    Gripper(int node, int neighborNode = -1, int edge = -1, double neighborDistance = 0.0);

    void addWaypoint(const GripperWaypoint& wp);
    void setSmoothstep(bool enabled) { smoothstep_ = enabled; }
    void setGraspTime(double time) { graspTime_ = time; }
    void setReleaseTime(double time) { releaseTime_ = time; }
    double graspTime() const { return graspTime_; }
    double releaseTime() const { return releaseTime_; }
    bool isActive(double time) const { return time >= graspTime_ && time < releaseTime_; }

    GripperWaypoint evaluate(double time) const;

    // Update BoundaryConditions with the gripper's prescribed DOFs at `time`
    // (or unfix them when inactive).
    void apply(double time, BoundaryConditions& bc) const;
    void fix(double time, BoundaryConditions& bc) const;
    void unfix(BoundaryConditions& bc) const;

    int node() const { return node_; }
    int neighborNode() const { return neighborNode_; }
    int edge() const { return edge_; }
    const std::vector<GripperWaypoint>& waypoints() const { return waypoints_; }

private:
    int node_ = 0;
    int neighborNode_ = -1;
    int edge_ = -1;
    double neighborDistance_ = 0.0;
    bool smoothstep_ = false;
    double graspTime_ = -std::numeric_limits<double>::infinity();
    double releaseTime_ = std::numeric_limits<double>::infinity();
    std::vector<GripperWaypoint> waypoints_;
};
