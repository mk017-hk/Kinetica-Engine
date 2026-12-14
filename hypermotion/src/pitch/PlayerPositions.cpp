#include "HyperMotion/pitch/PlayerPositions.h"

#include <algorithm>
#include <cmath>

namespace hm::pitch {

namespace {
// COCO keypoint indices.
constexpr int kLeftAnkle = 15;
constexpr int kRightAnkle = 16;
} // namespace

GroundContact groundContact(const std::array<Keypoint2D, COCO_KEYPOINTS>& keypoints,
                            const BBox& bbox, int frameWidth, int frameHeight,
                            GroundContactMode mode, float minKeypointConfidence) {
    GroundContact out;

    if (frameWidth <= 0 || frameHeight <= 0) return out;

    const auto w = static_cast<float>(frameWidth);
    const auto h = static_cast<float>(frameHeight);

    auto toPixels = [&](const Keypoint2D& k) { return Vec2{k.position.x * w, k.position.y * h}; };

    const Keypoint2D& left = keypoints[kLeftAnkle];
    const Keypoint2D& right = keypoints[kRightAnkle];
    const bool haveLeft = left.confidence >= minKeypointConfidence;
    const bool haveRight = right.confidence >= minKeypointConfidence;

    if (mode != GroundContactMode::BoundingBoxBase && (haveLeft || haveRight)) {
        if (haveLeft && haveRight) {
            const Vec2 l = toPixels(left);
            const Vec2 r = toPixels(right);

            if (mode == GroundContactMode::FeetMidpoint) {
                out.imagePoint = (l + r) * 0.5f;
            } else {
                // Lower in the image means nearer the camera along the ground,
                // which for a running player is the planted foot.
                out.imagePoint = (l.y >= r.y) ? l : r;
            }
            out.confidence = std::min(left.confidence, right.confidence);
        } else {
            const Keypoint2D& only = haveLeft ? left : right;
            out.imagePoint = toPixels(only);
            // One foot is weaker evidence than two: the other may be occluded,
            // or may be the planted one.
            out.confidence = only.confidence * 0.75f;
        }
        out.fromFeet = true;
        return out;
    }

    // Fall back to the bottom of the box.
    if (bbox.width > 0.0f && bbox.height > 0.0f) {
        out.imagePoint = Vec2{bbox.centerX(), bbox.y + bbox.height};
        // Deliberately low: a box bottom is a poor ground point and callers
        // should be able to prefer a feet-based contact over it.
        out.confidence = std::min(0.5f, std::max(0.1f, bbox.confidence));
        out.fromFeet = false;
    }
    return out;
}

std::optional<PlayerPosition> toPitch(const GroundContact& contact, const Homography& imageToPitch,
                                      const PitchModel& pitch, int playerId, double timeSeconds,
                                      float onPitchMarginMetres) {
    if (!contact.usable()) return std::nullopt;
    if (!imageToPitch.isValid()) return std::nullopt;

    const auto metres = imageToPitch.map(contact.imagePoint);
    if (!metres) return std::nullopt;   // at or behind the horizon: not on the grass

    PlayerPosition p;
    p.playerId = playerId;
    p.timeSeconds = timeSeconds;
    p.metres = *metres;
    p.imagePoint = contact.imagePoint;
    p.confidence = contact.confidence;
    p.fromFeet = contact.fromFeet;
    p.onPitch = pitch.containsPoint(*metres, onPitchMarginMetres);
    return p;
}

// ---------------------------------------------------------------------------

PlayerTrackStore::PlayerTrackStore() = default;

PlayerTrackStore::PlayerTrackStore(const Config& config) : config_(config) {}

void PlayerTrackStore::prune(std::deque<Sample>& samples) const {
    if (samples.empty()) return;
    const double cutoff = samples.back().timeSeconds - config_.historySeconds;
    while (samples.size() > 1 && samples.front().timeSeconds < cutoff) samples.pop_front();
}

bool PlayerTrackStore::add(const PlayerPosition& position) {
    if (position.playerId < 0) return false;
    if (!std::isfinite(position.metres.x) || !std::isfinite(position.metres.y)) return false;

    auto& samples = tracks_[position.playerId];

    if (!samples.empty()) {
        const Sample& last = samples.back();
        const double dt = position.timeSeconds - last.timeSeconds;
        if (dt <= 0.0) {
            // Out of order or a repeated timestamp: nothing useful to add.
            return false;
        }
        const float moved = (position.metres - last.metres).length();
        if (moved / static_cast<float>(dt) > config_.maxPlausibleSpeed) {
            ++rejected_;
            return false;
        }
    }

    samples.push_back(Sample{position.timeSeconds, position.metres});
    prune(samples);
    return true;
}

std::optional<float> PlayerTrackStore::speed(int playerId) const {
    const auto it = tracks_.find(playerId);
    if (it == tracks_.end() || it->second.size() < 2) return std::nullopt;

    const auto& samples = it->second;
    const Sample& last = samples.back();
    const double target = last.timeSeconds - config_.speedWindowSeconds;

    // The oldest sample that is still inside the window, so the measurement
    // spans as close to the full window as the history allows.
    const Sample* start = &samples.front();
    for (const auto& s : samples) {
        if (s.timeSeconds <= target) {
            start = &s;
        } else {
            break;
        }
    }

    const double dt = last.timeSeconds - start->timeSeconds;
    if (dt <= 1e-6) return std::nullopt;

    const float moved = (last.metres - start->metres).length();
    return moved / static_cast<float>(dt);
}

std::optional<float> PlayerTrackStore::distanceCovered(int playerId) const {
    const auto it = tracks_.find(playerId);
    if (it == tracks_.end() || it->second.size() < 2) return std::nullopt;

    float total = 0.0f;
    const auto& samples = it->second;
    for (size_t i = 1; i < samples.size(); ++i) {
        total += (samples[i].metres - samples[i - 1].metres).length();
    }
    return total;
}

std::vector<Vec2> PlayerTrackStore::trail(int playerId, double seconds) const {
    std::vector<Vec2> out;
    const auto it = tracks_.find(playerId);
    if (it == tracks_.end() || it->second.empty()) return out;

    const auto& samples = it->second;
    const double cutoff = samples.back().timeSeconds - seconds;
    for (const auto& s : samples) {
        if (s.timeSeconds >= cutoff) out.push_back(s.metres);
    }
    return out;
}

std::optional<PlayerTrackStore::Sample> PlayerTrackStore::latest(int playerId) const {
    const auto it = tracks_.find(playerId);
    if (it == tracks_.end() || it->second.empty()) return std::nullopt;
    return it->second.back();
}

std::vector<int> PlayerTrackStore::playerIds() const {
    std::vector<int> ids;
    ids.reserve(tracks_.size());
    for (const auto& [id, samples] : tracks_) {
        if (!samples.empty()) ids.push_back(id);
    }
    return ids;
}

void PlayerTrackStore::clear() {
    tracks_.clear();
}

} // namespace hm::pitch
