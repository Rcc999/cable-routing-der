// Taut-string route around posts (the geometry the harness grippers follow):
//  1. one post: length and wrap angle match the closed-form solution,
//  2. a post the string does not press against is ignored,
//  3. slalom: the route passes every post on its side, at exactly its radius,
//  4. the curve is continuous, has unit speed, and its tangent matches finite differences.

#include "Check.h"
#include "TautRoute.h"

#include <algorithm>
#include <cmath>
#include <numbers>

int main()
{
    // 1. From (-d, 0) over a post at the origin to (d, 0): two tangents and an arc.
    {
        const double d = 0.1, R = 0.02;
        const TautRoute route(Vec2(-d, 0), Vec2(d, 0), {{Vec2(0, 0), R, -1}});
        const double wrap = 2.0 * std::asin(R / d);
        const double expected = 2.0 * std::sqrt(d * d - R * R) + R * wrap;
        check(std::abs(route.totalTurn() - wrap) < 1e-12, "one post: wrap angle (error)", route.totalTurn() - wrap);
        check(std::abs(route.length() - expected) < 1e-12, "one post: length (error)", route.length() - expected);
        check(std::abs(route.point(0.5 * route.length()).y() - R) < 1e-12, "one post: passes above it",
              route.point(0.5 * route.length()).y());
    }

    // 2. Passing above a post that lies far below the straight line
    {
        const TautRoute route(Vec2(-0.1, 0), Vec2(0.1, 0), {{Vec2(0, -0.05), 0.02, -1}});
        check(std::abs(route.length() - 0.2) < 1e-12, "untouched post is ignored (length error)", route.length() - 0.2);
        check(std::isinf(route.contactStart(0)), "untouched post has no contact", route.totalTurn());
    }

    // 3. and 4. Slalom
    {
        const std::vector<RoutePost> posts = {
            {Vec2(0.1, 0.03), 0.02, -1}, {Vec2(0.2, -0.03), 0.015, +1}, {Vec2(0.3, 0.03), 0.02, -1}};
        const Vec2 start(0, 0), end(0.42, -0.01);
        const TautRoute route(start, end, posts);

        const int samples = 20000;
        const double ds = route.length() / samples;
        double radiusError = 0.0, sideError = 0.0, speedError = 0.0, tangentError = 0.0;
        for (size_t k = 0; k < posts.size(); ++k)
        {
            double closest = 1e9;
            for (int i = 0; i <= samples; ++i)
                closest = std::min(closest, (route.point(i * ds) - posts[k].center).norm());
            radiusError = std::max(radiusError, std::abs(closest - posts[k].radius));

            // Clockwise around a post while moving along +x means passing above it.
            const Vec2 touch = route.point(route.contactStart(static_cast<int>(k)) + 1e-6);
            sideError += (touch.y() - posts[k].center.y()) * posts[k].turn > 0.0;
        }
        for (int i = 0; i < samples; ++i)
        {
            const Vec2 step = route.point((i + 1) * ds) - route.point(i * ds);
            speedError = std::max(speedError, std::abs(step.norm() / ds - 1.0));
            tangentError = std::max(tangentError, (step / ds - route.tangent((i + 0.5) * ds)).norm());
        }
        check((route.point(0) - start).norm() + (route.point(route.length()) - end).norm() < 1e-12,
              "slalom: starts and ends where asked", (route.point(route.length()) - end).norm());
        check(radiusError < 1e-8, "slalom: touches every post at its radius (error)", radiusError);
        check(sideError == 0, "slalom: every post passed on its side", sideError);
        check(speedError < 1e-6, "slalom: continuous, unit speed (error)", speedError);
        check(tangentError < 1e-3, "slalom: tangent matches finite differences", tangentError);
    }

    return testResult();
}
