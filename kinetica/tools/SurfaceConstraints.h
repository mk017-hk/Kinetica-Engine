#pragma once

#include <opencv2/core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace preview {

/// Shared mesh topology for skin integration, strain measurement and legacy display relaxation.
class SurfaceConstraints {
    friend class RotationSkin;
    using V = cv::Vec3f;
    struct Edge { std::size_t a, b; float length; };
    std::vector<Edge> edges_;
    std::vector<std::size_t> representative_;

public:
    template<typename Triangles>
    void prepare(const std::vector<V>& rest, const Triangles& triangles) {
        edges_.clear();
        representative_.clear();
        // Texture seams often duplicate a vertex. Apply the same displacement
        // to each copy so this pass cannot open a gap between them.
        std::map<std::array<float, 3>, std::size_t> unique;
        for (const auto& p : rest) {
            if (!std::isfinite(p.dot(p))) throw std::invalid_argument("Invalid rest vertex");
            auto entry = unique.emplace(std::array<float, 3>{p[0], p[1], p[2]}, representative_.size());
            representative_.push_back(entry.first->second);
        }
        std::set<std::pair<std::size_t, std::size_t>> seen;
        for (const auto& triangle : triangles) {
            for (int k = 0; k < 3; ++k) {
                auto a = representative_.at(triangle.v[k]);
                auto b = representative_.at(triangle.v[(k + 1) % 3]);
                if (a > b) std::swap(a, b);
                if (a == b || !seen.emplace(a, b).second) continue;
                const auto length = static_cast<float>(cv::norm(rest[a] - rest[b]));
                if (length > 1e-4f) edges_.push_back({a, b, length});
            }
        }
    }

    void orderForSkinning() {
        std::sort(edges_.begin(), edges_.end(), [](const Edge &a, const Edge &b) { return a.length > b.length; });
    }

    /// How far skinning stretched or squashed the surface: each edge's
    /// relative length change |l / l_rest - 1|, as {median, 95th percentile,
    /// worst}. Measured before relax(), so it shows the skinning itself.
    std::array<float, 3> stretch(const std::vector<V> &positions, std::size_t *worstVertex = nullptr,
                                 std::array<float, 2> *bounds = nullptr) const {
        if (positions.size() != representative_.size()) throw std::invalid_argument("Different surface topology");
        if (bounds) *bounds = {1.f, 1.f};
        if (edges_.empty()) return {0.f, 0.f, 0.f};
        std::vector<float> change;
        change.reserve(edges_.size());
        float low = std::numeric_limits<float>::max(), high = 0;
        for (const auto &[a, b, rest] : edges_) {
            const float ratio = static_cast<float>(cv::norm(positions[a] - positions[b])) / rest;
            low = std::min(low, ratio);
            high = std::max(high, ratio);
            change.push_back(std::abs(ratio - 1.f));
        }
        if (bounds) *bounds = {low, high};
        const auto at = [&](double q) {
            auto k = change.begin() + static_cast<std::ptrdiff_t>(q * static_cast<double>(change.size() - 1));
            std::nth_element(change.begin(), k, change.end());
            return *k;
        };
        if (worstVertex) {
            float worst = -1.f;
            for (const auto &[a, b, rest] : edges_) {
                const float c = std::abs(static_cast<float>(cv::norm(positions[a] - positions[b])) / rest - 1.f);
                if (c > worst) worst = c, *worstVertex = a;
            }
        }
        const float median = at(0.5), p95 = at(0.95);
        return {median, p95, *std::max_element(change.begin(), change.end())};
    }

    /// Position-based skinning. Constrain edge lengths and keep soft tissue
    /// outside each bone's rest envelope. Start from the current pose each
    /// time so cuts and seeking do not inherit the previous frame's state.
    struct Support {
        std::size_t vertex;
        V centre;
        float radius;
    };

    void constrain(std::vector<V> &positions, const std::vector<Support> &supports) const {
        if (positions.size() != representative_.size()) throw std::invalid_argument("Different surface topology");
        const auto anchors = positions;
        constexpr int passes = 40;
        for (int pass = 0; pass < passes; ++pass) {
            if (pass < passes / 2) {
                for (const auto &[v, centre, radius] : supports) {
                    if (v != representative_.at(v)) continue;
                    const V d = positions[v] - centre;
                    const float length = std::sqrt(d.dot(d));
                    if (length > 1e-7f && length < radius) positions[v] += d * (.18f * (radius / length - 1.f));
                }
            }
            // Alternate traversal to avoid biasing the solution toward one side.
            for (std::size_t i = 0; i < edges_.size(); ++i) {
                const auto &[a, b, rest] = edges_[(pass % 2 == 0) ? edges_.size() - 1 - i : i];
                const V d = positions[a] - positions[b];
                const float length = std::sqrt(d.dot(d));
                const float target = std::clamp(length, .995f * rest, 1.005f * rest);
                if (length < 1e-8f || length == target) continue;
                const V shift = d * (.43f * (1.f - target / length));
                positions[a] -= shift;
                positions[b] += shift;
            }
            for (std::size_t i = 0; i < positions.size(); ++i) {
                const V d = positions[i] - anchors[i];
                const float l = std::sqrt(d.dot(d));
                if (l > .035f) positions[i] = anchors[i] + d * (.035f / l);
            }
        }
        // An edge at a tightly folded seam can be far shorter than its
        // neighbours. Redistribute residual tensile strain locally.
        for (int pass = 0; pass < 24; ++pass) {
            bool changed = false;
            for (const auto &[a, b, rest] : edges_) {
                const V d = positions[a] - positions[b];
                const float limit = 1.18f * rest;
                if (d.dot(d) <= limit * limit) continue;
                const V shift = d * (.5f * (1.f - limit / std::sqrt(d.dot(d))));
                positions[a] -= shift;
                positions[b] += shift;
                changed = true;
            }
            if (!changed) break;
        }
        for (std::size_t i = 0; i < positions.size(); ++i)
            positions[i] = positions[representative_[i]];
    }

    void relax(std::vector<V>& positions) const {
        const auto n = positions.size();
        if (n != representative_.size()) throw std::invalid_argument("Different surface topology");
        // Jacobi projection. Only edges outside this tolerance contribute.
        // The tolerance triggers correction, it is not a guaranteed bound.
        constexpr float tolerance = .23f;
        std::vector<V> delta(n), sum(n);
        std::vector<int> count(n);
        for (int pass = 0; pass < 12; ++pass) {
            std::fill(sum.begin(), sum.end(), V{});
            std::fill(count.begin(), count.end(), 0);
            bool changed = false;
            for (const auto& [a, b, rest] : edges_) {
                const V d = (positions[a] + delta[a]) - (positions[b] + delta[b]);
                const float length = std::sqrt(d.dot(d));
                const float error = length - std::clamp(length, rest * (1 - tolerance), rest * (1 + tolerance));
                if (length < 1e-8f || std::abs(error) < 1e-5f) continue;
                const V step = d * (.5f * error / length);
                sum[a] -= step;
                sum[b] += step;
                ++count[a];
                ++count[b];
                changed = true;
            }
            if (!changed) break;
            for (std::size_t i = 0; i < n; ++i)
                if (count[i]) delta[i] += sum[i] / static_cast<float>(count[i]);
        }
        for (std::size_t i = 0; i < n; ++i) positions[i] += delta[representative_[i]];
    }
};
} // namespace preview
