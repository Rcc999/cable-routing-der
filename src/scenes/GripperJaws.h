#pragma once

#include "core/Gripper.h"

#include <algorithm>
#include <array>
#include <cmath>

// Where to draw the two fingers of a gripper squeezing the cable. Only for display: the
// simulation sees a gripper as fixed nodes.
struct JawPose
{
    bool visible = false;          // false while the gripper is out of the way; the rest is not set then
    Mat3 axes = Mat3::Identity();  // rows: along the cable, sideways (opening direction), up
    std::array<Vec3, 2> centers = {Vec3::Zero(), Vec3::Zero()};
};

// Half extents of one finger along JawPose::axes [m].
inline const Vec3 kJawHalf(0.005, 0.0015, 0.010);

// The fingers come down and close before the grasp; after the release they open and move up.
inline JawPose jawPose(const Gripper& gripper, double time, double cableRadius)
{
    // 0 while the gripper holds the cable. Grasp and release times are infinite if there is none.
    const double away = std::max({0.0, gripper.graspTime() - time, time - gripper.releaseTime()});
    const double open = 0.008 * std::min(1.0, away / 0.15);
    const double lift = 0.15 * std::max(0.0, away - 0.15);

    JawPose pose;
    pose.visible = lift < 0.06;
    if (!pose.visible)
        return pose;

    const GripperWaypoint at = gripper.evaluate(time);
    const Vec3 along(at.tangent.x(), at.tangent.y(), 0.0);
    pose.axes.row(0) = (along.squaredNorm() > 1e-12 ? along.normalized() : Vec3::UnitX().eval()).transpose();
    pose.axes.row(2) = Vec3::UnitZ().transpose();
    pose.axes.row(1) = pose.axes.row(2).cross(pose.axes.row(0));

    for (int side = 0; side < 2; ++side)
    {
        const Vec3 sideways =
            (side == 0 ? 1.0 : -1.0) * (cableRadius + kJawHalf.y() + open) * pose.axes.row(1).transpose();
        const Vec3 up(0.0, 0.0, kJawHalf.z() - 0.8 * cableRadius + lift);
        pose.centers[side] = at.position + sideways + up;
    }
    return pose;
}
