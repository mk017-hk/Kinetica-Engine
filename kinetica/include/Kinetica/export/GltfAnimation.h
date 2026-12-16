#pragma once

// Game export: add skeletal animation to a rigged glTF 2.0 binary (.glb).
//
// glTF is the open Khronos format that Unreal Engine (Interchange), Unity
// (glTFast), Godot and Blender import directly. The character file keeps its
// mesh, skin and materials unchanged; this adds one animation per clip, with
// a local rotation (and, where given, translation) per joint per frame and
// the clip's real timestamps. It can also insert a "root" joint on the floor
// above the skeleton's top joint, which engines use for root motion.
//
// Everything is written with this code: no exporter SDK, nothing to licence.

#include <Eigen/Geometry>

#include <string>
#include <vector>

namespace hm::xport {

/// One joint's animation: local to its parent node, one value per clip time.
/// Either list may be empty (that part stays as in the file).
struct GltfNodeTrack {
    std::string node;                               ///< the node's name in the file
    std::vector<Eigen::Quaterniond> rotation;
    std::vector<Eigen::Vector3d> translation;       ///< metres
};

struct GltfClip {
    std::string name;
    std::vector<double> times;                      ///< seconds, strictly increasing
    std::vector<GltfNodeTrack> tracks;
    /// Written as the animation's "extras" (how the clip was made), JSON text.
    std::string extrasJson;
};

/// The skin's joints as the file stores them (skin 0).
struct GltfSkeleton {
    std::vector<std::string> names;
    std::vector<int> parents;                       ///< index into names, or -1 when the parent is not a joint
    std::vector<Eigen::Vector3d> translation;       ///< rest local translation
    std::vector<Eigen::Quaterniond> rotation;       ///< rest local rotation
};

struct GltfExportOptions {
    /// When not empty, insert a joint with this name between the skeleton's
    /// top joint and its parent, at the parent's origin, and add it to the
    /// skin. Tracks may then animate it (root motion).
    std::string rootJoint;
};

/// Throws std::runtime_error when the file is not a glTF 2.0 binary with
/// exactly one skin whose joints have unique names.
GltfSkeleton readGltfSkeleton(const std::string& glbPath);

/// Copy `inGlb` to `outGlb` with the clips added as animations. Throws
/// std::invalid_argument for unknown or repeated node names, mismatched
/// sizes, times that do not increase, or non-finite values, and
/// std::runtime_error for unreadable files; nothing is written then.
void writeAnimatedGlb(const std::string& inGlb, const std::string& outGlb, const std::vector<GltfClip>& clips,
                      const GltfExportOptions& options = {});

} // namespace hm::xport
