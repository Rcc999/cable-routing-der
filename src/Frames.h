#pragma once

#include "Types.h"

#include <Eigen/Geometry>

#include <cmath>

// Parallel transport, reference twist, and material frames for Discrete Elastic Rods
// (Bergou et al. 2008; Bergou et al. 2010 "Discrete Viscous Threads").
//
// Everything is templated on scalar type T so it works both for plain doubles
// (frame updates between steps) and for TinyAD scalars (exact gradients/Hessians).
namespace frames
{

template <typename T>
Eigen::Vector3<T> toVec3(const Vec3& v)
{
    return Eigen::Vector3<T>(T(v.x()), T(v.y()), T(v.z()));
}

// Minimal-rotation parallel transport of u (orthogonal to unit tangent t0)
// from t0 to unit tangent t1:
//   P_{t0 -> t1}(u) = u - ((t1 . u) / (1 + t0 . t1)) * (t0 + t1).
// Smooth at t0 == t1 (denominator = 2) and preserves |u| and u . t1 = 0 exactly.
template <typename T>
Eigen::Vector3<T> parallelTransport(
    const Eigen::Vector3<T>& u,
    const Eigen::Vector3<T>& t0,
    const Eigen::Vector3<T>& t1)
{
    const T denom = T(1.0) + t0.dot(t1);
    return u - (t1.dot(u) / denom) * (t0 + t1);
}

// Signed angle in (-pi, pi] from unit vector a to unit vector b about unit axis t
// (where a and b lie in the plane orthogonal to t).
template <typename T>
T signedAngle(
    const Eigen::Vector3<T>& a,
    const Eigen::Vector3<T>& b,
    const Eigen::Vector3<T>& t)
{
    using std::atan2;
    return atan2(a.cross(b).dot(t), a.dot(b));
}

// Rotate u (orthogonal to unit axis t) by angle phi about t.
template <typename T>
Eigen::Vector3<T> rotateAroundAxis(
    const Eigen::Vector3<T>& u,
    const Eigen::Vector3<T>& t,
    const T& phi)
{
    using std::cos;
    using std::sin;
    return cos(phi) * u + sin(phi) * t.cross(u);
}

// Material director m1 of an edge from its reference director u, unit tangent t,
// and twist angle theta.
template <typename T>
Eigen::Vector3<T> materialDirector(
    const Eigen::Vector3<T>& u,
    const Eigen::Vector3<T>& t,
    const T& theta)
{
    return rotateAroundAxis<T>(u, t, theta);
}

// Unwrapped reference twist m_ref at an interior node between edges (i-1) and i.
//
// Given previous-step tangents and reference directors (t0Prev, u0Prev) and
// (t1Prev, u1Prev) with accumulated reference twist mRefPrev, time-parallel
// transports u0Prev -> u0 on current t0 and u1Prev -> u1 on current t1, then
// space-parallel transports u0 onto t1 and measures the incremental angle
// relative to mRefPrev (avoiding +-pi branch-cut jumps).
template <typename T>
T referenceTwist(
    const Eigen::Vector3<T>& t0,
    const Eigen::Vector3<T>& t1,
    const Vec3& t0Prev,
    const Vec3& t1Prev,
    const Vec3& u0Prev,
    const Vec3& u1Prev,
    double mRefPrev)
{
    const Eigen::Vector3<T> t0p = toVec3<T>(t0Prev);
    const Eigen::Vector3<T> t1p = toVec3<T>(t1Prev);
    const Eigen::Vector3<T> u0p = toVec3<T>(u0Prev);
    const Eigen::Vector3<T> u1p = toVec3<T>(u1Prev);

    const Eigen::Vector3<T> u0 = parallelTransport<T>(u0p, t0p, t0);
    const Eigen::Vector3<T> u1 = parallelTransport<T>(u1p, t1p, t1);
    const Eigen::Vector3<T> u0On1 = parallelTransport<T>(u0, t0, t1);
    const Eigen::Vector3<T> uPred = rotateAroundAxis<T>(u0On1, t1, T(mRefPrev));
    return T(mRefPrev) + signedAngle<T>(uPred, u1, t1);
}

// Pick an arbitrary deterministic unit vector orthogonal to unit tangent t0.
inline Vec3 initialDirector(const Vec3& t0)
{
    const Vec3 ref = (std::abs(t0.z()) < 0.9) ? Vec3::UnitZ() : Vec3::UnitY();
    return (ref - ref.dot(t0) * t0).normalized();
}

}  // namespace frames
