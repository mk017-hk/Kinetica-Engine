#pragma once

#include "SurfaceConstraints.h"
#include <Eigen/SparseCholesky>

namespace preview {
/// Integrate a field of skin rotations. Each rest edge should rotate with its
/// two endpoints. A soft anchor to each dual-quaternion position fixes global
/// translation and keeps disconnected layers attached to the skeleton.
class RotationSkin {
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> factor_;
    std::vector<double> weights_;

  public:
    void prepare(const SurfaceConstraints &surface, double radius) {
        if (!(radius > 0 && std::isfinite(radius))) throw std::invalid_argument("Invalid skin radius");
        const auto n = surface.representative_.size();
        std::vector<Eigen::Triplet<double>> entries;
        weights_.clear();
        for (std::size_t i = 0; i < n; ++i)
            entries.emplace_back(i, i, 1.);
        for (const auto &[a, b, length] : surface.edges_) {
            const double w = radius * radius / (length * length);
            weights_.push_back(w);
            entries.emplace_back(a, a, w);
            entries.emplace_back(b, b, w);
            entries.emplace_back(a, b, -w);
            entries.emplace_back(b, a, -w);
        }
        Eigen::SparseMatrix<double> system(n, n);
        system.setFromTriplets(entries.begin(), entries.end());
        factor_.compute(system);
        if (factor_.info() != Eigen::Success) throw std::runtime_error("Could not factor skin matrix");
    }

    template <class Rotation>
    void pose(const SurfaceConstraints &surface, const std::vector<cv::Vec3f> &rest, const std::vector<Rotation> &turns,
              std::vector<cv::Vec3f> &positions) const {
        const auto n = rest.size();
        if (positions.size() != n || turns.size() != n || surface.representative_.size() != n ||
            weights_.size() != surface.edges_.size() || factor_.rows() != static_cast<Eigen::Index>(n))
            throw std::invalid_argument("Incompatible rotation skin");
        Eigen::MatrixX3d rhs(n, 3);
        for (std::size_t i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k)
                rhs(i, k) = positions[i][k];
        std::size_t edge = 0;
        for (const auto &[a, b, length] : surface.edges_) {
            const cv::Vec3d d = rest[a] - rest[b];
            const auto target = (turns[a].turn(d) + turns[b].turn(d)) * (.5 * weights_[edge++]);
            for (int k = 0; k < 3; ++k) {
                rhs(a, k) += target[k];
                rhs(b, k) -= target[k];
            }
        }
        const Eigen::MatrixX3d result = factor_.solve(rhs);
        if (!result.allFinite()) throw std::runtime_error("Invalid skin solution");
        for (std::size_t i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k)
                positions[i][k] = static_cast<float>(result(surface.representative_[i], k));
    }
};
} // namespace preview
