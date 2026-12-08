#pragma once

#include <Eigen/Core>
#include <Eigen/Sparse>

// Shared Eigen aliases for the simulator.
//
// State layout (see README): every node carries 4 unknowns (x, y, z, theta),
// where theta_i is the angle of the edge that starts at node i. The last
// node's theta is unused and kept fixed. So q has size 4 * N.

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Vec4 = Eigen::Vector4d;
using Mat3 = Eigen::Matrix3d;
using VecX = Eigen::VectorXd;
using MatX2 = Eigen::Matrix<double, Eigen::Dynamic, 2, Eigen::RowMajor>;
using MatX3 = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using SparseMat = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;

constexpr int kDofsPerNode = 4;
