#include "HyperMotion/pitch/Homography.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace hm::pitch {

namespace {

/// Hartley normalisation: translate the centroid to the origin and scale so the
/// mean distance from it is sqrt(2). Without this the DLT's design matrix mixes
/// terms of wildly different magnitude (pixels vs pixels-squared) and the solve
/// is numerically poor — on a 1920x1080 frame that alone can cost several
/// significant figures.
///
/// Returns false when the points are all coincident, so no useful scale exists.
bool buildNormalisation(const std::vector<Vec2>& pts, Eigen::Matrix3d& T,
                        std::vector<Eigen::Vector2d>& out) {
    const size_t n = pts.size();
    if (n == 0) return false;

    double cx = 0.0, cy = 0.0;
    for (const auto& p : pts) {
        cx += static_cast<double>(p.x);
        cy += static_cast<double>(p.y);
    }
    cx /= static_cast<double>(n);
    cy /= static_cast<double>(n);

    double meanDist = 0.0;
    for (const auto& p : pts) {
        const double dx = static_cast<double>(p.x) - cx;
        const double dy = static_cast<double>(p.y) - cy;
        meanDist += std::sqrt(dx * dx + dy * dy);
    }
    meanDist /= static_cast<double>(n);

    if (!(meanDist > 1e-12)) return false;   // every point in the same place

    const double s = std::sqrt(2.0) / meanDist;

    T.setZero();
    T(0, 0) = s;
    T(1, 1) = s;
    T(0, 2) = -s * cx;
    T(1, 2) = -s * cy;
    T(2, 2) = 1.0;

    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = Eigen::Vector2d(s * (static_cast<double>(pts[i].x) - cx),
                                 s * (static_cast<double>(pts[i].y) - cy));
    }
    return true;
}

/// Solve for H with the normalised DLT on a chosen subset of correspondences.
std::optional<Eigen::Matrix3d> solveDlt(const std::vector<Vec2>& src, const std::vector<Vec2>& dst,
                                        const std::vector<int>& idx) {
    const size_t n = idx.size();
    if (n < 4) return std::nullopt;

    std::vector<Vec2> s, d;
    s.reserve(n);
    d.reserve(n);
    for (int i : idx) {
        s.push_back(src[static_cast<size_t>(i)]);
        d.push_back(dst[static_cast<size_t>(i)]);
    }

    Eigen::Matrix3d Ts, Td;
    std::vector<Eigen::Vector2d> sn, dn;
    if (!buildNormalisation(s, Ts, sn)) return std::nullopt;
    if (!buildNormalisation(d, Td, dn)) return std::nullopt;

    // Two rows per correspondence, from  x' x H = 0.
    Eigen::MatrixXd A(static_cast<Eigen::Index>(2 * n), 9);
    A.setZero();
    for (size_t i = 0; i < n; ++i) {
        const double x = sn[i].x(), y = sn[i].y();
        const double u = dn[i].x(), v = dn[i].y();
        const auto r = static_cast<Eigen::Index>(2 * i);

        A(r, 0) = -x;  A(r, 1) = -y;  A(r, 2) = -1.0;
        A(r, 6) = u * x; A(r, 7) = u * y; A(r, 8) = u;

        A(r + 1, 3) = -x; A(r + 1, 4) = -y; A(r + 1, 5) = -1.0;
        A(r + 1, 6) = v * x; A(r + 1, 7) = v * y; A(r + 1, 8) = v;
    }

    // The solution is the right singular vector of the smallest singular value.
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    if (svd.matrixV().cols() < 9) return std::nullopt;

    // Degenerate configurations (3+ collinear points) leave the two smallest
    // singular values nearly equal, so the null space is not one-dimensional and
    // the "solution" is an arbitrary mix. Reject that rather than return noise.
    const auto& sv = svd.singularValues();
    if (sv.size() >= 9 && sv(7) > 0.0) {
        if (sv(8) / sv(7) > 0.5) return std::nullopt;
    }

    const Eigen::VectorXd h = svd.matrixV().col(8);

    Eigen::Matrix3d Hn;
    Hn << h(0), h(1), h(2), h(3), h(4), h(5), h(6), h(7), h(8);

    // Undo the normalisation: H = Td^-1 * Hn * Ts
    const Eigen::Matrix3d Tdi = Td.inverse();
    if (!Tdi.allFinite()) return std::nullopt;

    Eigen::Matrix3d H = Tdi * Hn * Ts;
    if (!H.allFinite()) return std::nullopt;

    const double det = H.determinant();
    if (!std::isfinite(det) || std::abs(det) < 1e-18) return std::nullopt;

    // Fix the overall scale so results are comparable and stable.
    const double norm = H.norm();
    if (!(norm > 1e-18)) return std::nullopt;
    H /= norm;
    if (H(2, 2) < 0.0) H = -H;   // keep the plane in front of the camera

    return H;
}

std::array<double, 9> toArray(const Eigen::Matrix3d& m) {
    return {m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1), m(1, 2), m(2, 0), m(2, 1), m(2, 2)};
}

Eigen::Matrix3d toEigen(const std::array<double, 9>& a) {
    Eigen::Matrix3d m;
    m << a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8];
    return m;
}

} // namespace

// ---------------------------------------------------------------------------

Homography::Homography() : m_{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0} {}

Homography::Homography(const std::array<double, 9>& m) : m_(m) {}

std::optional<Homography> Homography::fromCorrespondences(const std::vector<Vec2>& src,
                                                          const std::vector<Vec2>& dst) {
    if (src.size() != dst.size() || src.size() < 4) return std::nullopt;

    std::vector<int> idx(src.size());
    std::iota(idx.begin(), idx.end(), 0);

    auto H = solveDlt(src, dst, idx);
    if (!H) return std::nullopt;
    return Homography(toArray(*H));
}

std::optional<HomographyFit> fitHomographyRansac(const std::vector<Vec2>& src,
                                                 const std::vector<Vec2>& dst,
                                                 const RansacOptions& options) {

    const size_t n = src.size();
    if (dst.size() != n || n < 4) return std::nullopt;
    if (options.inlierThreshold <= 0.0 || options.maxIterations < 1) return std::nullopt;

    // With exactly 4 points there is nothing to be robust about.
    if (n == 4) {
        auto H = Homography::fromCorrespondences(src, dst);
        if (!H) return std::nullopt;
        HomographyFit r;
        r.homography = *H;
        r.inliers = {0, 1, 2, 3};
        r.inlierRatio = 1.0;
        r.rmsError = H->rmsTransferError(src, dst);
        return r;
    }

    // Deterministic: the same inputs must always give the same calibration, or
    // a "repeatable run" is not repeatable.
    std::mt19937 rng(0x5eed1234u);
    std::uniform_int_distribution<size_t> pick(0, n - 1);

    const double thresholdSq = options.inlierThreshold * options.inlierThreshold;
    std::vector<int> best;
    Eigen::Matrix3d bestH = Eigen::Matrix3d::Identity();

    int iterations = options.maxIterations;
    for (int it = 0; it < iterations; ++it) {
        // Draw 4 distinct indices.
        std::vector<int> sample;
        sample.reserve(4);
        for (int guard = 0; guard < 64 && sample.size() < 4; ++guard) {
            const int c = static_cast<int>(pick(rng));
            if (std::find(sample.begin(), sample.end(), c) == sample.end()) sample.push_back(c);
        }
        if (sample.size() < 4) continue;

        auto H = solveDlt(src, dst, sample);
        if (!H) continue;

        // Count agreement.
        const Homography candidate(toArray(*H));
        std::vector<int> inliers;
        inliers.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const auto mapped = candidate.map(src[i]);
            if (!mapped) continue;
            const double dx = static_cast<double>(mapped->x) - static_cast<double>(dst[i].x);
            const double dy = static_cast<double>(mapped->y) - static_cast<double>(dst[i].y);
            if (dx * dx + dy * dy <= thresholdSq) inliers.push_back(static_cast<int>(i));
        }

        if (inliers.size() > best.size()) {
            best = std::move(inliers);
            bestH = *H;

            // Standard adaptive stopping: once a large consensus set is found,
            // the chance of a better one hiding elsewhere collapses.
            const double w = static_cast<double>(best.size()) / static_cast<double>(n);
            const double pNoOutliers = std::pow(w, 4.0);
            if (pNoOutliers > 1e-9 && pNoOutliers < 1.0) {
                const double needed =
                    std::log(1.0 - options.confidence) / std::log(1.0 - pNoOutliers);
                if (std::isfinite(needed)) {
                    iterations = std::min<int>(iterations, static_cast<int>(std::ceil(needed)) + 1);
                }
            } else if (pNoOutliers >= 1.0) {
                break;   // everything agrees
            }
        }
    }

    if (best.size() < 4) return std::nullopt;

    HomographyFit result;
    result.homography = Homography(toArray(bestH));

    if (options.refineOnInliers && best.size() > 4) {
        if (auto refined = solveDlt(src, dst, best)) {
            // Only keep the refit if it did not make things worse.
            const Homography cand(toArray(*refined));
            std::vector<Vec2> s, d;
            s.reserve(best.size());
            d.reserve(best.size());
            for (int i : best) {
                s.push_back(src[static_cast<size_t>(i)]);
                d.push_back(dst[static_cast<size_t>(i)]);
            }
            if (cand.rmsTransferError(s, d) <= result.homography.rmsTransferError(s, d)) {
                result.homography = cand;
            }
        }
    }

    result.inliers = std::move(best);
    result.inlierRatio = static_cast<double>(result.inliers.size()) / static_cast<double>(n);

    std::vector<Vec2> s, d;
    s.reserve(result.inliers.size());
    d.reserve(result.inliers.size());
    for (int i : result.inliers) {
        s.push_back(src[static_cast<size_t>(i)]);
        d.push_back(dst[static_cast<size_t>(i)]);
    }
    result.rmsError = result.homography.rmsTransferError(s, d);

    return result;
}

std::optional<Vec2> Homography::map(const Vec2& p) const {
    const double x = static_cast<double>(p.x);
    const double y = static_cast<double>(p.y);

    const double w = m_[6] * x + m_[7] * y + m_[8];
    if (!std::isfinite(w) || w <= 1e-12) return std::nullopt;

    const double u = (m_[0] * x + m_[1] * y + m_[2]) / w;
    const double v = (m_[3] * x + m_[4] * y + m_[5]) / w;
    if (!std::isfinite(u) || !std::isfinite(v)) return std::nullopt;

    return Vec2{static_cast<float>(u), static_cast<float>(v)};
}

Vec2 Homography::mapOr(const Vec2& p, const Vec2& fallback) const {
    if (auto r = map(p)) return *r;
    return fallback;
}

std::vector<Vec2> Homography::mapAll(const std::vector<Vec2>& points) const {
    std::vector<Vec2> out;
    out.reserve(points.size());
    for (const auto& p : points) {
        if (auto r = map(p)) out.push_back(*r);
    }
    return out;
}

std::optional<Homography> Homography::inverse() const {
    const Eigen::Matrix3d m = toEigen(m_);
    const double det = m.determinant();
    if (!std::isfinite(det) || std::abs(det) < 1e-18) return std::nullopt;

    Eigen::Matrix3d inv = m.inverse();
    if (!inv.allFinite()) return std::nullopt;

    const double norm = inv.norm();
    if (!(norm > 1e-18)) return std::nullopt;
    inv /= norm;
    if (inv(2, 2) < 0.0) inv = -inv;

    return Homography(toArray(inv));
}

Homography Homography::compose(const Homography& first) const {
    const Eigen::Matrix3d r = toEigen(m_) * toEigen(first.m_);
    return Homography(toArray(r));
}

double Homography::determinant() const {
    return toEigen(m_).determinant();
}

bool Homography::isValid() const {
    for (double v : m_) {
        if (!std::isfinite(v)) return false;
    }
    const double det = determinant();
    return std::isfinite(det) && std::abs(det) > 1e-18;
}

double Homography::rmsTransferError(const std::vector<Vec2>& src, const std::vector<Vec2>& dst,
                                    double maxError) const {
    if (src.size() != dst.size() || src.empty()) return -1.0;

    double sum = 0.0;
    for (size_t i = 0; i < src.size(); ++i) {
        const auto mapped = map(src[i]);
        if (!mapped) {
            sum += maxError * maxError;
            continue;
        }
        const double dx = static_cast<double>(mapped->x) - static_cast<double>(dst[i].x);
        const double dy = static_cast<double>(mapped->y) - static_cast<double>(dst[i].y);
        sum += dx * dx + dy * dy;
    }
    return std::sqrt(sum / static_cast<double>(src.size()));
}

std::optional<double> Homography::localScale(const Vec2& p) const {
    const double x = static_cast<double>(p.x);
    const double y = static_cast<double>(p.y);

    const double w = m_[6] * x + m_[7] * y + m_[8];
    if (!std::isfinite(w) || std::abs(w) <= 1e-12) return std::nullopt;

    const double u = m_[0] * x + m_[1] * y + m_[2];
    const double v = m_[3] * x + m_[4] * y + m_[5];

    // d(u/w)/dx etc., by the quotient rule.
    const double w2 = w * w;
    const double dudx = (m_[0] * w - u * m_[6]) / w2;
    const double dudy = (m_[1] * w - u * m_[7]) / w2;
    const double dvdx = (m_[3] * w - v * m_[6]) / w2;
    const double dvdy = (m_[4] * w - v * m_[7]) / w2;

    const double jac = std::abs(dudx * dvdy - dudy * dvdx);
    if (!std::isfinite(jac)) return std::nullopt;
    return std::sqrt(jac);
}

std::optional<Homography> Homography::normalized() const {
    if (!std::isfinite(m_[8]) || std::abs(m_[8]) < 1e-18) return std::nullopt;
    std::array<double, 9> out{};
    for (size_t i = 0; i < 9; ++i) out[i] = m_[i] / m_[8];
    return Homography(out);
}

} // namespace hm::pitch
