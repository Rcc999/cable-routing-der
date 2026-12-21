#pragma once

#include "core/Types.h"

#include <vector>

// A round post a planar route passes, and the way the route turns around it.
struct RoutePost
{
    Vec2 center = Vec2::Zero();
    double radius = 0.0;  // distance from the post center to the route [m]
    int turn = 1;         // +1: the route turns counter-clockwise around the post, -1: clockwise
};

// Shortest path from `start` to `end` that passes each post on its prescribed side: a string
// pulled tight. Alternates straight spans (common tangents) with arcs on the posts. Posts the
// tight string does not touch are skipped. Each post may turn the route by less than 180 deg.
class TautRoute
{
public:
    TautRoute(const Vec2& start, const Vec2& end, const std::vector<RoutePost>& posts);

    double length() const { return length_; }
    double totalTurn() const { return totalTurn_; }           // sum of the wrap angles [rad]

    // Arc length at which the route first touches posts[i] (infinity if it never does).
    double contactStart(int post) const { return contactStart_[post]; }

    Vec2 point(double s) const;
    Vec2 tangent(double s) const;

private:
    // A straight line (turn == 0) or an arc.
    struct Piece
    {
        double start = 0.0;  // arc length at which the piece starts
        double length = 0.0;
        Vec2 origin = Vec2::Zero();  // first point of a line, center of an arc
        double angle = 0.0;          // tangent direction at the start [rad]
        double radius = 0.0;
        int turn = 0;
    };

    const Piece& pieceAt(double s) const;

    std::vector<Piece> pieces_;
    std::vector<double> contactStart_;
    double length_ = 0.0;
    double totalTurn_ = 0.0;
};
