#include "TautRoute.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{

Vec2 direction(double angle)
{
    return Vec2(std::cos(angle), std::sin(angle));
}

// Vector from a post's center to the route running past it in direction `angle`.
Vec2 contactOffset(const RoutePost& post, double angle)
{
    return post.turn * post.radius * Vec2(std::sin(angle), -std::cos(angle));
}

// Direction of the common tangent leaving post a and arriving at post b.
double tangentAngle(const RoutePost& a, const RoutePost& b)
{
    const Vec2 d = b.center - a.center;
    const double sine = (b.turn * b.radius - a.turn * a.radius) / d.norm();
    if (!(std::abs(sine) < 1.0))
        throw std::invalid_argument("TautRoute: posts overlap");
    return std::atan2(d.y(), d.x()) - std::asin(sine);
}

}  // namespace

TautRoute::TautRoute(const Vec2& start, const Vec2& end, const std::vector<RoutePost>& posts)
    : contactStart_(posts.size(), std::numeric_limits<double>::infinity())
{
    // The end points are posts of radius 0. Drop posts until every remaining one is pushed
    // against by the string (positive wrap angle).
    std::vector<RoutePost> stops;
    std::vector<int> index;
    stops.push_back({start, 0.0, 1});
    index.push_back(-1);
    for (size_t i = 0; i < posts.size(); ++i)
    {
        stops.push_back(posts[i]);
        index.push_back(static_cast<int>(i));
    }
    stops.push_back({end, 0.0, 1});
    index.push_back(-1);

    std::vector<double> angles;  // direction of the span from stop i to stop i + 1
    std::vector<double> wraps;   // wrap angle at stop i
    while (true)
    {
        angles.clear();
        for (size_t i = 0; i + 1 < stops.size(); ++i)
            angles.push_back(tangentAngle(stops[i], stops[i + 1]));

        wraps.assign(stops.size(), 0.0);
        size_t loosest = 0;
        for (size_t i = 1; i + 1 < stops.size(); ++i)
        {
            wraps[i] = stops[i].turn * std::remainder(angles[i] - angles[i - 1], 2.0 * std::numbers::pi);
            if (wraps[i] < wraps[loosest])
                loosest = i;
        }
        if (wraps[loosest] >= 0.0)
            break;
        stops.erase(stops.begin() + loosest);
        index.erase(index.begin() + loosest);
    }

    for (size_t i = 0; i + 1 < stops.size(); ++i)
    {
        if (i > 0)
        {
            contactStart_[index[i]] = length_;
            pieces_.push_back({length_, wraps[i] * stops[i].radius, stops[i].center, angles[i - 1], stops[i].radius,
                               stops[i].turn});
            length_ += pieces_.back().length;
            totalTurn_ += wraps[i];
        }
        const Vec2 from = stops[i].center + contactOffset(stops[i], angles[i]);
        const Vec2 to = stops[i + 1].center + contactOffset(stops[i + 1], angles[i]);
        pieces_.push_back({length_, (to - from).norm(), from, angles[i], 0.0, 0});
        length_ += pieces_.back().length;
    }
}

const TautRoute::Piece& TautRoute::pieceAt(double s) const
{
    size_t k = pieces_.size() - 1;
    while (k > 0 && s < pieces_[k].start)
        --k;
    return pieces_[k];
}

Vec2 TautRoute::point(double s) const
{
    s = std::clamp(s, 0.0, length_);
    const Piece& p = pieceAt(s);
    if (p.turn == 0)
        return p.origin + (s - p.start) * direction(p.angle);
    return p.origin + contactOffset({p.origin, p.radius, p.turn}, p.angle + p.turn * (s - p.start) / p.radius);
}

Vec2 TautRoute::tangent(double s) const
{
    s = std::clamp(s, 0.0, length_);
    const Piece& p = pieceAt(s);
    return direction(p.turn == 0 ? p.angle : p.angle + p.turn * (s - p.start) / p.radius);
}
