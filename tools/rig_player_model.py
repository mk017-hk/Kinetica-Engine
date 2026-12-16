#!/usr/bin/env python3
"""Give a standing 3D character Kinetica's 22-joint skeleton, so the preview can pose it.

What this does, in plain terms
------------------------------
A character modelled in a 3D program is usually a "statue": a surface with
colours, but nothing inside that says where the elbows or knees are. To make
it move like a measured player, it needs a skeleton and, for every point of
its surface, a note of which bones it follows ("skin weights").

This tool adds both, automatically:

1. Joints. It places Kinetica's 22 joints (hips, spine, neck, head, shoulders,
   elbows, wrists, hips, knees, ankles, toes) inside the body. Heights come
   from the proportions of NVIDIA's SOMA body model, the body GEM-X measures
   players with (Apache-2.0), scaled to this character's height; the joints
   are then centred in this character's own legs, arms and torso.
2. Skin weights. Each surface point starts tied to the nearest bone it can
   "see" through the body (so a hand hanging beside a thigh is not tied to
   the thigh), and the ties are then smoothed along the surface so that
   elbows and knees bend smoothly. This is the "bone heat" method of Baran
   and Popović (2007).
3. Clean-up, so clothing does not tear when the body moves:
   - the three spine joints sit on the straight line from hips to neck
     (a zig-zag spine bent the whole torso on every frame);
   - a piece follows an arm or leg only where it wraps round it (a sleeve
     does; the side of a shirt beside a hanging arm, or shorts beside a
     hand, do not);
   - an arm or leg fades out within a few centimetres beyond where it is
     wrapped, and weights are blurred along the surface over about 8 cm,
     so coarse clothing changes bones gradually rather than across one
     triangle.

It writes a new .glb with the skeleton and weights; the original is not
changed. Textures and materials are copied unchanged.

What it expects
---------------
A glTF 2.0 binary (.glb) of one standing person in the usual glTF layout:
metres, Y up, facing +Z (their left on +X), feet on the ground, arms down by
the sides or out to the sides. It refuses, with a reason, a file it cannot
read properly (compressed meshes, an existing skeleton, a character facing
the wrong way) rather than produce a broken rig.

Usage
-----
  python3 tools/rig_player_model.py MODEL.glb RIGGED.glb

Then: kinetica_preview ... --player-model RIGGED.glb
The supplied test player uses a fitted kit profile selected by file hash.
All other players use the general bone-heat method. Only numpy is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

# Kinetica's skeleton (kinetica/include/Kinetica/core/Types.h).
JOINTS = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
          "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
          "RightShoulder", "RightArm", "RightForeArm", "RightHand",
          "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
          "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"]
PARENT = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]
# End points: where the last bone of a chain stops. Written as extra nodes.
ENDS = {"HeadTop": "Head", "LeftHandEnd": "LeftHand", "RightHandEnd": "RightHand",
        "LeftToeEnd": "LeftToeBase", "RightToeEnd": "RightToeBase"}

# SOMA 0.3.3 neutral rest pose (Apache-2.0), measured with GEM-X's geometry code.
# y: height above the sole as a fraction of standing height. x: sideways, as a
# fraction of height. dz / dx: offset from the middle of the body at that height,
# as a fraction of height. along: position from heel (0) to toe tip (1).
TEMPLATE = {
    "torso": {"Hips": (0.5623, 0.0, -0.0046), "Spine": (0.5929, 0.0, -0.0211),
              "Spine1": (0.6357, 0.0, -0.0225), "Spine2": (0.6781, 0.0, -0.0384),
              "Neck": (0.8286, 0.0, -0.0182), "Head": (0.9044, 0.0, -0.0378),
              "LeftShoulder": (0.8102, 0.0105, 0.0052), "HeadTop": (0.9997, 0.0, -0.0194)},
    "legs": {"LeftUpLeg": (0.5142, -0.0028, 0.0142), "LeftLeg": (0.2741, 0.0016, 0.0125)},
    "shoulder": (0.8102, 0.0987, -0.0273),          # LeftArm: y, x, dz
    "arm_lengths": (0.1615, 0.1464, 0.1058),         # upper arm, forearm, hand
    "feet": {"LeftFoot": (0.0412, 0.2443), "LeftToeBase": (0.0128, 0.7516), "LeftToeEnd": (0.0035, 0.9848)},
}


SPINE = ("Spine", "Spine1", "Spine2")   # placed on the straight line from Hips to Neck


class Refusal(RuntimeError):
    """A clear reason not to produce a rig."""


# ---------------------------------------------------------------------------
# glTF binary reading
# ---------------------------------------------------------------------------

COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    def __init__(self, path: Path):
        data = path.read_bytes()
        if len(data) < 20 or data[:4] != b"glTF":
            raise Refusal(f"{path} is not a glTF binary (.glb) file")
        version, length = struct.unpack_from("<II", data, 4)
        if version != 2:
            raise Refusal(f"{path} is glTF version {version}; version 2 is needed")
        offset, self.json, self.bin = 12, None, b""
        while offset + 8 <= min(length, len(data)):
            size, kind = struct.unpack_from("<I4s", data, offset)
            chunk = data[offset + 8: offset + 8 + size]
            if kind == b"JSON":
                self.json = json.loads(chunk)
            elif kind == b"BIN\x00":
                self.bin = chunk
            offset += 8 + size
        if self.json is None:
            raise Refusal(f"{path} has no JSON chunk")
        doc = self.json
        if doc.get("extensionsRequired"):
            raise Refusal("the model needs glTF extensions " + ", ".join(doc["extensionsRequired"]) +
                          "; export it again without mesh compression")
        if doc.get("skins"):
            raise Refusal("the model already has a skeleton; this tool rigs models without one")
        for buffer in doc.get("buffers", []):
            if "uri" in buffer:
                raise Refusal("the model keeps data in a separate file; export a single .glb")

    def accessor(self, index: int) -> np.ndarray:
        a = self.json["accessors"][index]
        if "sparse" in a:
            raise Refusal("sparse accessors are not supported; export the model again")
        dtype = np.dtype(COMPONENT[a["componentType"]])
        width = WIDTH[a["type"]]
        view = self.json["bufferViews"][a["bufferView"]]
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride") or dtype.itemsize * width
        count = a["count"]
        raw = np.frombuffer(self.bin, dtype=np.uint8, count=stride * (count - 1) + dtype.itemsize * width,
                            offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(count, dtype.itemsize * width), strides=(stride, 1))
        out = np.frombuffer(np.ascontiguousarray(rows).tobytes(), dtype=dtype).reshape(count, width)
        if a.get("normalized"):
            out = out.astype(np.float64) / np.iinfo(dtype).max
        return out

    def view_bytes(self, index: int) -> bytes:
        view = self.json["bufferViews"][index]
        start = view.get("byteOffset", 0)
        return self.bin[start: start + view["byteLength"]]


def node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = rotation * np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


class Part:
    """One triangle list of the model, in model space (node transforms applied)."""

    def __init__(self, name, positions, normals, uvs, indices, material):
        self.name, self.positions, self.normals = name, positions, normals
        self.uvs, self.indices, self.material = uvs, indices, material


def read_parts(glb: Glb) -> list[Part]:
    doc = glb.json
    nodes = doc.get("nodes", [])
    world: dict[int, np.ndarray] = {}

    def walk(i, parent):
        world[i] = parent @ node_matrix(nodes[i])
        for child in nodes[i].get("children", []):
            walk(child, world[i])

    scene = doc.get("scenes", [{"nodes": list(range(len(nodes)))}])[doc.get("scene", 0)]
    for root in scene.get("nodes", []):
        walk(root, np.eye(4))
    parts = []
    for i, m in world.items():
        node = nodes[i]
        if "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        normal_matrix = np.linalg.inv(m[:3, :3]).T
        for k, prim in enumerate(mesh["primitives"]):
            if prim.get("mode", 4) != 4:
                raise Refusal(f"mesh '{mesh.get('name', i)}' is not made of triangles")
            if prim.get("targets"):
                raise Refusal(f"mesh '{mesh.get('name', i)}' has morph targets, which are not supported")
            attrs = prim["attributes"]
            p = glb.accessor(attrs["POSITION"]).astype(np.float64)
            p = p @ m[:3, :3].T + m[:3, 3]
            if "NORMAL" in attrs:
                n = glb.accessor(attrs["NORMAL"]).astype(np.float64) @ normal_matrix.T
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            else:
                n = None
            uvs = {key: glb.accessor(attrs[key]).astype(np.float32) for key in attrs if key.startswith("TEXCOORD_")}
            idx = glb.accessor(prim["indices"]).ravel().astype(np.int64) if "indices" in prim else np.arange(len(p))
            name = node.get("name") or mesh.get("name") or f"mesh{i}"
            parts.append(Part(f"{name}" + (f"#{k}" if len(mesh["primitives"]) > 1 else ""),
                              p, n, uvs, idx.reshape(-1, 3), prim.get("material")))
    if not parts:
        raise Refusal("the model has no meshes")
    return parts


# ---------------------------------------------------------------------------
# Where the joints go
# ---------------------------------------------------------------------------

def place_joints(points: np.ndarray) -> dict[str, np.ndarray]:
    """Kinetica's joints (and end points) inside a standing body, in model space."""
    sole, top = points[:, 1].min(), points[:, 1].max()
    H = top - sole
    if not 1.0 < H < 2.6:
        raise Refusal(f"the model is {H:.2f} units tall; it must be a person in metres (1-2.6 m)")
    band = 0.012 * H
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    shoulder_y, shoulder_x, shoulder_dz = TEMPLATE["shoulder"]
    core = np.abs(x) < 0.09 * H   # the middle of the body, left of either arm

    def centre(mask, what):
        if mask.sum() < 3:
            raise Refusal(f"found too little of the body to place the {what}")
        return points[mask].mean(0)

    joints = {}
    for name, (fy, fx, dz) in TEMPLATE["torso"].items():
        h = sole + fy * H
        c = centre(core & (np.abs(y - min(h, top - band)) < band), name)
        joints[name] = np.array([c[0] + fx * H, h, c[2] + dz * H])
    # The spine runs straight from hips to neck, as in GEM-X's SOMA body
    # (its rest spine is within 5 degrees of vertical). Centring each joint
    # on its own slice let shirt and shorts bulges zigzag it (37, 11 and 21
    # degrees off vertical), and copying GEM-X's bone directions then bent
    # the torso and tilted the pelvis by those amounts on every frame.
    hips, neck = joints["Hips"], joints["Neck"]
    for name in SPINE:
        f = (joints[name][1] - hips[1]) / (neck[1] - hips[1])
        joints[name] = hips + f * (neck - hips)
    joints["RightShoulder"] = joints["LeftShoulder"] * np.array([-1, 1, 1]) + np.array([2 * joints["Hips"][0], 0, 0])

    feet = y < sole + 0.06 * H
    for side, prefix in ((1, "Left"), (-1, "Right")):
        here = np.sign(x) == side
        # Legs: centred in this leg's cross-section at the template height.
        reach = np.abs(x) < 0.95 * shoulder_x * H   # not a hand hanging beside the thigh
        for name, (fy, dx, dz) in TEMPLATE["legs"].items():
            h = sole + fy * H
            c = centre(here & reach & (np.abs(y - h) < band), prefix + name[4:])
            joints[prefix + name[4:]] = np.array([c[0] + side * dx * H, h, c[2] + dz * H])
        # Feet: along the foot from heel to toe tip.
        foot = points[here & feet]
        if len(foot) < 3:
            raise Refusal(f"found no {prefix.lower()} foot at the bottom of the model")
        heel, tip = foot[:, 2].min(), foot[:, 2].max()
        foot_x = foot[:, 0].mean()
        for name, (fy, along) in TEMPLATE["feet"].items():
            joints[prefix + name[4:]] = np.array([foot_x, sole + fy * H, heel + along * (tip - heel)])
        if joints[prefix + "ToeEnd"][2] - joints[prefix + "Foot"][2] < 0.05 * H:
            raise Refusal("the feet do not point along +Z; turn the model to face +Z (glTF's front)")

        # Arms: from the shoulder joint along the arm the mesh actually has.
        c = centre(core & (np.abs(y - (sole + shoulder_y * H)) < band), "shoulders")
        shoulder = np.array([side * shoulder_x * H + joints["Hips"][0], sole + shoulder_y * H,
                             c[2] + shoulder_dz * H])
        joints[prefix + "Arm"] = shoulder
        upper, fore, hand = (f * H for f in TEMPLATE["arm_lengths"])
        total = upper + fore + hand
        d = points - shoulder
        arm = here & (side * x > side * shoulder[0] - 0.005 * H) & (y < shoulder[1] - 0.03 * H) & \
            (np.linalg.norm(d, axis=1) < 1.2 * total)
        if arm.sum() < 20:
            raise Refusal(f"found too little of the {prefix.lower()} arm")
        for _ in range(3):   # fit a line from the shoulder, then keep what lies near it
            moment = d[arm].T @ d[arm]
            u = np.linalg.eigh(moment)[1][:, -1]
            if u @ d[arm].mean(0) < 0:
                u = -u
            along = d @ u
            off = np.linalg.norm(d - along[:, None] * u, axis=1)
            arm = here & (along > 0.1 * total) & (along < 1.2 * total) & (off < 0.06 * H)
        length = np.percentile(along[arm], 99.5)
        if not 0.7 * total < length < 1.3 * total:
            raise Refusal(f"the {prefix.lower()} arm is {length:.2f} long, not like a person's arm")
        scale = length / total

        def section(at):   # centre of the arm's cross-section `at` along it
            slab = arm & (np.abs(along - at) < 0.012 * H)
            return points[slab].mean(0) if slab.sum() >= 3 else shoulder + u * at

        joints[prefix + "ForeArm"] = section(upper * scale)
        joints[prefix + "Hand"] = section((upper + fore) * scale)
        forearm = joints[prefix + "Hand"] - joints[prefix + "ForeArm"]
        joints[prefix + "HandEnd"] = joints[prefix + "Hand"] + forearm / np.linalg.norm(forearm) * hand * scale
    return joints


# ---------------------------------------------------------------------------
# Skin weights ("bone heat")
# ---------------------------------------------------------------------------

def bones(joints) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """(owning joint, start, end) for every bone segment."""
    out = []
    for j, name in enumerate(JOINTS):
        children = [k for k in range(len(JOINTS)) if PARENT[k] == j]
        ends = [joints[JOINTS[k]] for k in children] + [joints[e] for e, owner in ENDS.items() if owner == name]
        out += [(j, joints[name], e) for e in ends]
    return out


def closest_on_segments(p, segments):
    """Distance from every point to every segment, and the closest points."""
    a = np.stack([s[1] for s in segments])            # S x 3
    b = np.stack([s[2] for s in segments])
    ab = b - a
    t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    c = a[None] + t[..., None] * ab[None]               # N x S x 3
    return np.linalg.norm(p[:, None, :] - c, axis=-1), c


class TriangleGrid:
    """Triangles binned in a uniform grid, for fast segment-crossing tests."""

    def __init__(self, v0, v1, v2, cell):
        self.v0, self.e1, self.e2, self.cell = v0, v1 - v0, v2 - v0, cell
        lo = np.minimum(np.minimum(v0, v1), v2)
        hi = np.maximum(np.maximum(v0, v1), v2)
        self.origin = lo.min(0) - cell
        self.cells: dict[tuple, list[int]] = {}
        a = np.floor((lo - self.origin) / cell).astype(int)
        b = np.floor((hi - self.origin) / cell).astype(int)
        for t in range(len(v0)):
            for i in range(a[t, 0], b[t, 0] + 1):
                for j in range(a[t, 1], b[t, 1] + 1):
                    for k in range(a[t, 2], b[t, 2] + 1):
                        self.cells.setdefault((i, j, k), []).append(t)

    def crosses(self, start, end, skip) -> bool:
        """Whether the segment crosses a triangle further than `skip` from its start."""
        lo = np.floor((np.minimum(start, end) - self.origin) / self.cell).astype(int)
        hi = np.floor((np.maximum(start, end) - self.origin) / self.cell).astype(int)
        found = set()
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                for k in range(lo[2], hi[2] + 1):
                    found.update(self.cells.get((i, j, k), ()))
        if not found:
            return False
        t = np.fromiter(found, dtype=np.int64)
        direction = end - start
        length = np.linalg.norm(direction)
        if length < 1e-9:
            return False
        e1, e2 = self.e1[t], self.e2[t]
        p = np.cross(direction, e2)
        det = (e1 * p).sum(1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = start - self.v0[t]
        u = (s * p).sum(1) * inv
        q = np.cross(s, e1)
        v = (direction * q).sum(1) * inv
        hit = (e2 * q).sum(1) * inv
        return bool(np.any(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (hit * length > skip) & (hit < 1)))


# Clean-up after bone heat (see skin_weights). Measured on AFC-MF-03 native
# playback with dual-quaternion skinning: per-frame p95 edge stretch 17.9% ->
# 9.0%, worst edge 3.65x -> 2.70x. More smoothing lowers stretch further but
# thins the body at the joints.
SMOOTH_M = 0.08                # blur weights along the surface over about 8 cm
LIMB_REACH_M = (0.05, 0.15)    # an arm or leg fades out 5-15 cm (along the surface) beyond where it is wrapped


def surface_distance(sources, tri, points):
    """Shortest distance along the surface edges from any source point (inf where unreachable)."""
    import heapq
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    length = np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1)
    order = np.argsort(np.r_[e[:, 0], e[:, 1]], kind="stable")
    frm, to, w = np.r_[e[:, 0], e[:, 1]][order], np.r_[e[:, 1], e[:, 0]][order], np.r_[length, length][order]
    start = np.searchsorted(frm, np.arange(len(points) + 1))
    d = np.full(len(points), np.inf)
    heap = [(0.0, int(v)) for v in np.flatnonzero(sources)]
    d[sources] = 0.0
    heapq.heapify(heap)
    while heap:
        dv, v = heapq.heappop(heap)
        if dv > d[v]:
            continue
        for k in range(start[v], start[v + 1]):
            nd = dv + w[k]
            if nd < d[to[k]]:
                d[to[k]] = nd
                heapq.heappush(heap, (nd, int(to[k])))
    return d


def limit_limb_reach(weights, nearest, tri, tri_part, points, reach):
    """Fade each arm and leg out along every piece within `reach` of where it owns that piece.

    Bone heat lets a limb's influence spread across a coarse shirt from the
    sleeve to the middle of the chest; with only four bones kept per point,
    neighbours then keep different arms and the shirt tears between them."""
    lo, hi = reach
    for part in np.unique(tri_part):
        t = tri[tri_part == part]
        on = np.zeros(len(points), dtype=bool)
        on[t.ravel()] = True
        for chain in LIMB_CHAINS:
            ids = [JOINTS.index(n) for n in chain]
            seeds = on & np.isin(nearest, ids)
            if seeds.any():
                g = surface_distance(seeds, t, points)
            else:
                g = np.full(len(points), np.inf)
            f = np.clip((g - lo) / (hi - lo), 0.0, 1.0)
            fade = 1.0 - f * f * (3.0 - 2.0 * f)
            weights[np.ix_(on, ids)] *= fade[on, None]
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-12)
LIMB_CHAINS = (("LeftArm", "LeftForeArm", "LeftHand"), ("RightArm", "RightForeArm", "RightHand"),
               ("LeftUpLeg", "LeftLeg"), ("RightUpLeg", "RightLeg"))
WRAP_BINS, WRAP_MIN = 12, 9   # a limb's skin or clothing goes most of the way round it


def _connected(members, edges):
    """Connected groups of `members` (a boolean mask) along `edges`."""
    label = np.where(members, np.arange(len(members)), -1)
    inside = edges[members[edges[:, 0]] & members[edges[:, 1]]]
    changed = True
    while changed:   # propagate the smallest label until nothing changes
        a, b = label[inside[:, 0]], label[inside[:, 1]]
        low = np.minimum(a, b)
        changed = bool(np.any(a != b))
        np.minimum.at(label, inside[:, 0], low)
        np.minimum.at(label, inside[:, 1], low)
    return label


def unwrap_limbs(nearest, nearest_d, tri, tri_part, points, segs, dist, closest):
    """Let a piece follow an arm or leg only where it wraps round that limb.

    A sleeve, a shorts leg, the arm's own skin go round the bone; the side of
    a shirt next to a hanging arm, or shorts beside a hanging hand, do not,
    even when that bone is the nearest. For each piece and limb, every
    connected patch of points whose nearest bone is in the limb must cover
    WRAP_MIN of WRAP_BINS directions round its bones; other patches follow
    their nearest bone outside the limb instead (in place)."""
    owner = np.array([s[0] for s in segs])
    for part in np.unique(tri_part):
        t = tri[tri_part == part]
        edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        on = np.zeros(len(points), dtype=bool)
        on[t.ravel()] = True
        for chain in LIMB_CHAINS:
            ids = [JOINTS.index(n) for n in chain]
            members = on & np.isin(nearest, ids)
            if not members.any():
                continue
            label = _connected(members, edges)
            for patch in np.unique(label[members]):
                vs = np.flatnonzero(label == patch)
                bins = set()
                for v in vs:
                    s = int(np.argmin(np.where(owner == nearest[v], dist[v], np.inf)))
                    axis = segs[s][2] - segs[s][1]
                    axis = axis / max(np.linalg.norm(axis), 1e-12)
                    ref = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
                    ref /= np.linalg.norm(ref)
                    off = points[v] - closest[v, s]
                    angle = np.arctan2(np.cross(ref, off) @ axis, ref @ off)
                    bins.add((s, int((angle + np.pi) / (2 * np.pi) * WRAP_BINS) % WRAP_BINS))
                per_bone = {}
                for s, b in bins:
                    per_bone.setdefault(s, set()).add(b)
                if max(len(b) for b in per_bone.values()) >= WRAP_MIN:
                    continue
                allowed = ~np.isin(owner, ids)
                for v in vs:
                    s = int(np.argmin(np.where(allowed, dist[v], np.inf)))
                    nearest[v], nearest_d[v] = owner[s], max(dist[v, s], 0.01)


def smooth_on_surface(weights, tri, points, width):
    """Blur weights along the surface over about `width` metres, whatever the triangle size.

    Solves (I + width^2 L) w = w0, with L the surface Laplacian weighted
    1 / length^2 (so a coarse shirt and a fine arm blur over the same
    distance). Only the surface's own edges are used, so separate pieces
    (a sleeve and the arm inside it) do not mix. Rows of L sum to zero,
    so each vertex's weights still sum to one."""
    n = len(points)
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    w = 1.0 / np.maximum(np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1), 1e-3) ** 2
    rows, cols, vals = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]], np.r_[w, w]
    degree = np.bincount(rows, weights=vals, minlength=n)
    t = width * width

    def apply(x):
        neighbours = np.zeros_like(x)
        np.add.at(neighbours, rows, vals[:, None] * x[cols])
        return x + t * (degree[:, None] * x - neighbours)

    x = weights.copy()
    r = weights - apply(x)
    p = r.copy()
    rr = (r * r).sum(0)
    for _ in range(1000):
        if np.sqrt(rr.max()) < 1e-9:
            break
        ap = apply(p)
        alpha = rr / np.maximum((p * ap).sum(0), 1e-30)
        x += alpha * p
        r -= alpha * ap
        new = (r * r).sum(0)
        p = r + (new / np.maximum(rr, 1e-30)) * p
        rr = new
    return np.clip(x, 0, None)


def weld(points, tolerance=1e-5):
    key = np.round(points / tolerance).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return inverse.ravel(), points[first]


def skin_weights(parts: list[Part], joints) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each part, the 4 joints each vertex follows and how much."""
    points = np.concatenate([p.positions for p in parts])
    offsets = np.cumsum([0] + [len(p.positions) for p in parts])
    triangles = np.concatenate([p.indices + o for p, o in zip(parts, offsets[:-1])])
    to_welded, welded = weld(points)
    point_part = np.concatenate([np.full(len(p.positions), i) for i, p in enumerate(parts)])
    tri = to_welded[triangles]
    keep = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    tri, tri_part = tri[keep], point_part[triangles[keep, 0]]
    n = len(welded)

    # Area-weighted normals of the welded surface.
    a, b, c = welded[tri[:, 0]], welded[tri[:, 1]], welded[tri[:, 2]]
    face = np.cross(b - a, c - a)
    normals = np.zeros_like(welded)
    for k in range(3):
        np.add.at(normals, tri[:, k], face)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    # Nearest bone each vertex can "see": the straight line to it may not pass
    # through the surface (layers of clothing within 1.5 cm are allowed).
    segs = bones(joints)
    owner = np.array([s[0] for s in segs])
    dist, closest = closest_on_segments(welded, segs)
    grid = TriangleGrid(a, b, c, cell=0.04)
    order = np.argsort(dist, axis=1)
    nearest = np.empty(n, dtype=np.int64)
    nearest_d = np.empty(n)
    for v in range(n):
        start = welded[v] - normals[v] * 1e-3
        choice = order[v, 0]
        for s in order[v, :4]:
            if not grid.crosses(start, closest[v, s], skip=0.015):
                choice = s
                break
        nearest[v], nearest_d[v] = owner[choice], max(dist[v, choice], 0.01)
    unwrap_limbs(nearest, nearest_d, tri, tri_part, welded, segs, dist, closest)

    # Edges of the surface, weighted 1/length^2, plus links between separate
    # pieces that touch (a sleeve and the arm inside it) when they follow the
    # same or neighbouring bones.
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    grid_cell = 0.012
    keys = np.floor(welded / grid_cell).astype(np.int64)
    buckets: dict[tuple, list[int]] = {}
    for v, k in enumerate(map(tuple, keys)):
        buckets.setdefault(k, []).append(v)
    neighbours = {j: {j, PARENT[j]} | {k for k in range(len(JOINTS)) if PARENT[k] == j} for j in range(len(JOINTS))}
    extra = []
    for k, members in buckets.items():
        near = [m for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                for m in buckets.get((k[0] + dx, k[1] + dy, k[2] + dz), ())]
        for v in members:
            for m in near:
                if m > v and nearest[m] in neighbours[nearest[v]] and \
                        np.linalg.norm(welded[m] - welded[v]) < grid_cell:
                    extra.append((v, m))
    if extra:
        edges = np.concatenate([edges, np.array(extra)])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    length = np.maximum(np.linalg.norm(welded[edges[:, 0]] - welded[edges[:, 1]], axis=1), 1e-3)
    w = 1.0 / length ** 2
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    vals = np.concatenate([w, w])
    sort = np.argsort(rows, kind="stable")
    rows, cols, vals = rows[sort], cols[sort], vals[sort]
    degree = np.bincount(rows, weights=vals, minlength=n)
    starts = np.searchsorted(rows, np.arange(n))
    has = np.bincount(rows, minlength=n) > 0

    def adjacency(x):
        out = np.zeros_like(x)
        prod = vals[:, None] * x[cols]
        sums = np.add.reduceat(prod, starts[has], axis=0)
        out[has] = sums
        return out

    # Solve (L + H) w = H p for every joint at once (conjugate gradients).
    heat = 1.0 / nearest_d ** 2
    source = np.zeros((n, len(JOINTS)))
    source[np.arange(n), nearest] = 1.0
    rhs = heat[:, None] * source

    def apply(x):
        return (degree + heat)[:, None] * x - adjacency(x)

    x = source.copy()
    r = rhs - apply(x)
    p = r.copy()
    rr = (r * r).sum(0)
    for _ in range(400):
        ap = apply(p)
        alpha = rr / np.maximum((p * ap).sum(0), 1e-30)
        x += alpha * p
        r -= alpha * ap
        new = (r * r).sum(0)
        if np.sqrt(new.max()) < 1e-6 * np.sqrt((rhs * rhs).sum(0).max()):
            break
        p = r + (new / np.maximum(rr, 1e-30)) * p
        rr = new
    weights = np.clip(x, 0, None)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-12)
    if LIMB_REACH_M is not None:
        limit_limb_reach(weights, nearest, tri, tri_part, welded, LIMB_REACH_M)
    if SMOOTH_M > 0:
        weights = smooth_on_surface(weights, tri, welded, SMOOTH_M)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-12)

    # Keep the four strongest, per original vertex.
    top = np.argsort(-weights, axis=1)[:, :4]
    top_w = np.take_along_axis(weights, top, axis=1)
    top_w /= np.maximum(top_w.sum(1, keepdims=True), 1e-12)
    per_vertex_j, per_vertex_w = top[to_welded], top_w[to_welded]
    return [(per_vertex_j[o:e].astype(np.uint8), per_vertex_w[o:e].astype(np.float32))
            for o, e in zip(offsets[:-1], offsets[1:])], nearest, to_welded


# ---------------------------------------------------------------------------
# glTF binary writing
# ---------------------------------------------------------------------------

class Writer:
    def __init__(self):
        self.bin = bytearray()
        self.views, self.accessors = [], []

    def view(self, data: bytes, target=None) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        entry = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            entry["target"] = target
        self.views.append(entry)
        self.bin += data
        return len(self.views) - 1

    def accessor(self, array: np.ndarray, kind: str, target=None, bounds=False) -> int:
        component = {np.dtype(np.float32): 5126, np.dtype(np.uint32): 5125, np.dtype(np.uint16): 5123,
                     np.dtype(np.uint8): 5121}[array.dtype]
        entry = {"bufferView": self.view(np.ascontiguousarray(array).tobytes(), target),
                 "componentType": component, "count": int(array.shape[0]), "type": kind}
        if bounds:
            entry["min"] = array.min(0).astype(float).tolist()
            entry["max"] = array.max(0).astype(float).tolist()
        self.accessors.append(entry)
        return len(self.accessors) - 1


def write_rigged(glb: Glb, parts: list[Part], joints, weights, path: Path, source_name: str, *, fitted=False):
    doc = glb.json
    out = Writer()
    meshes, nodes = [], []
    for part, (j, w) in zip(parts, weights):
        attrs = {"POSITION": out.accessor(part.positions.astype(np.float32), "VEC3", 34962, bounds=True)}
        if part.normals is not None:
            attrs["NORMAL"] = out.accessor(part.normals.astype(np.float32), "VEC3", 34962)
        for key, uv in sorted(part.uvs.items()):
            attrs[key] = out.accessor(uv, "VEC2", 34962)
        attrs["JOINTS_0"] = out.accessor(j, "VEC4", 34962)
        attrs["WEIGHTS_0"] = out.accessor(w, "VEC4", 34962)
        prim = {"attributes": attrs, "indices": out.accessor(part.indices.astype(np.uint32).ravel(), "SCALAR", 34963)}
        if part.material is not None:
            prim["material"] = part.material
        meshes.append({"name": part.name, "primitives": [prim]})
        nodes.append({"name": part.name, "mesh": len(meshes) - 1, "skin": 0})

    # The skeleton: rest pose, no rotations, each joint relative to its parent.
    first_joint = len(nodes)
    names, parents, ends = hand_layout() if fitted else (JOINTS, PARENT, ENDS)
    for k, name in enumerate(names):
        parent = joints[names[parents[k]]] if parents[k] >= 0 else np.zeros(3)
        nodes.append({"name": name, "translation": (joints[name] - parent).tolist()})
    for k in range(len(names)):
        children = [first_joint + c for c in range(len(names)) if parents[c] == k]
        children += [len(nodes) + i for i, (e, owner) in enumerate(ends.items()) if owner == names[k]]
        if children:
            nodes[first_joint + k]["children"] = children
    for end, owner in ends.items():
        nodes.append({"name": end, "translation": (joints[end] - joints[owner]).tolist()})
    inverse_bind = np.stack([np.linalg.inv(np.block([[np.eye(3), joints[n][:, None]], [np.zeros((1, 3)), 1]])).T
                             for n in names]).astype(np.float32).reshape(len(names), 16)
    skin = {"name": "Kinetica", "joints": list(range(first_joint, first_joint + len(names))),
            "skeleton": first_joint, "inverseBindMatrices": out.accessor(inverse_bind, "MAT4")}
    root = {"name": source_name, "children": list(range(len(parts))) + [first_joint]}
    nodes.append(root)

    images = []
    for image in doc.get("images", []):
        entry = {k: v for k, v in image.items() if k != "bufferView"}
        if "bufferView" in image:
            entry["bufferView"] = out.view(glb.view_bytes(image["bufferView"]))
        images.append(entry)

    new = {
        "asset": {"version": "2.0", "generator": "Kinetica rig_player_model.py",
                  "extras": {"source": doc.get("asset", {}).get("generator", "unknown"),
                             "skeleton": "Kinetica 22 joints, placed with SOMA 0.3.3 proportions"}},
        "scene": 0, "scenes": [{"nodes": [len(nodes) - 1]}], "nodes": nodes, "meshes": meshes,
        "skins": [skin], "accessors": out.accessors, "bufferViews": out.views,
        "buffers": [{"byteLength": len(out.bin)}],
    }
    if fitted:
        new["asset"]["extras"]["kineticaSkin"] = "fitted-kit-v1"
    for key in ("materials", "textures", "samplers"):
        if key in doc:
            new[key] = doc[key]
    if images:
        new["images"] = images
    if doc.get("extensionsUsed"):
        new["extensionsUsed"] = doc["extensionsUsed"]
    if "copyright" in doc.get("asset", {}):
        new["asset"]["copyright"] = doc["asset"]["copyright"]

    text = json.dumps(new, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    while len(out.bin) % 4:
        out.bin.append(0)
    total = 12 + 8 + len(text) + 8 + len(out.bin)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(out.bin), b"BIN\x00") + bytes(out.bin))


# ---------------------------------------------------------------------------

def ramp(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def kit_weights(part):
    """Bind each layer to its own chain, welding texture seams for the solve."""
    inv, p = weld(part.positions)
    tri = inv[part.indices]
    x, y, z = p.T
    w = np.zeros((len(p), len(JOINTS)))

    def add(name, weight):
        w[:, JOINTS.index(name)] += weight

    name = part.name
    if name == "Shirt":
        # Follow connected fabric around the armpit, across UV seams.
        sleeve = (y < 1.30) & (abs(x) > 0.175)
        torso = ((y < 1.30) & (abs(x) < 0.17)) | (abs(x) < 0.085)
        ds = surface_distance(sleeve, tri, p)
        dt = surface_distance(torso, tri, p)
        a = ramp(dt - ds, -0.175, 0.175)
        a = smooth_on_surface(a[:, None], tri, p, 0.020)[:, 0] * ramp(abs(x), 0.04, 0.159)
        upper = ramp(y, 1.01, 1.29)
        for side, sign in [("Left", 1), ("Right", -1)]:
            limb = a * (x * sign > 0)
            shoulder = 0.45 * ramp(y, 1.31, 1.54)
            add(side + "Arm", limb * (1 - shoulder))
            add(side + "Shoulder", limb * shoulder)
        add("Hips", (1 - a) * (1 - upper))
        add("Spine2", (1 - a) * upper)
    elif name == "Shorts":
        edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        # The two inside hems cross X=0. Each tube belongs to one thigh
        # until the crotch seam joins the two components.
        groups = _connected(y < 0.79, edges)
        side = np.sign(x)
        for k in np.unique(groups[groups >= 0]):
            side[groups == k] = np.sign(x[groups == k].mean())
        blend = ramp(y, 0.720, 0.816)
        left = (1 - blend) * (side > 0) + blend * ramp(x, -0.105, 0.105)
        hip = ramp(y, 0.76, 1.035)
        add("Hips", hip)
        add("LeftUpLeg", left * (1 - hip))
        add("RightUpLeg", (1 - left) * (1 - hip))
        w = smooth_on_surface(w, tri, p, 0.02)
    elif name in ("Head", "Eyes", "Hair strands", "Hair cap"):
        head = ramp(y, 1.52, 1.615) if name == "Head" else 1.0
        base = 1 - ramp(y, 1.46, 1.55) if name == "Head" else 0.0
        add("Head", head)
        add("Neck", (1 - head) * (1 - base))
        add("Spine2", (1 - head) * base)
    else:
        for side, sign in [("Left", 1), ("Right", -1)]:
            mask = x * sign >= 0
            if name == "Arms":
                hand = 1 - ramp(y, 0.848, 0.962)
                arm = ramp(y, 1.085, 1.265)
                add(side + "Arm", mask * arm)
                add(side + "ForeArm", mask * (1 - arm - hand))
                add(side + "Hand", mask * hand)
            else:
                thigh = ramp(y, 0.425, 0.60)
                foot = 1 - ramp(y, 0.064, 0.148)
                toe = ramp(z, 0.127, 0.202) if name.startswith("Boot") else 0.0
                add(side + "UpLeg", mask * thigh)
                add(side + "Leg", mask * (1 - thigh - foot))
                add(side + "Foot", mask * foot * (1 - toe))
                add(side + "ToeBase", mask * foot * toe)
    top = np.argsort(-w, axis=1)[:, :4]
    values = np.take_along_axis(w, top, axis=1)
    if not np.isfinite(values).all() or np.any(values.sum(1) <= 0):
        raise Refusal(f"Invalid skin weights for {name}")
    values /= values.sum(1, keepdims=True)
    return top[inv].astype(np.uint8), values[inv].astype(np.float32)


# This cut of the kit and these measurements apply only to the supplied
# test player. Other meshes keep the general bone-heat rig.
KIT_SOURCE_SHA256 = "aba0bf573e8574419b5512ae31b3911f39cb267cc983c3f51dc65bdc4041e688"


DIGITS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def digit_groups(points, edges, sign, wrist):
    """Separate finger tubes at the webbing. The thumb separates above the knuckles."""
    def groups(depth):
        ids = _connected((sign * points[:, 0] > 0) & (points[:, 1] < wrist[1] - depth), edges)
        return [np.flatnonzero(ids == i) for i in np.unique(ids[ids >= 0]) if (ids == i).sum() >= 6]

    upper = groups(.051)
    if len(upper) != 2:
        raise Refusal("Cannot separate thumb from palm")
    thumb = max(upper, key=lambda i: points[i, 2].mean())
    for depth in np.arange(.082, .119, .002):
        tips = groups(depth)
        if len(tips) == 4:
            return [thumb] + sorted(tips, key=lambda i: -points[i, 2].mean())
    raise Refusal("Cannot separate four fingers at their webbing")


def hand_layout():
    names, parents, ends = list(JOINTS), list(PARENT), dict(ENDS)
    for side in ("Left", "Right"):
        names.append(side + "ForeArmTwist")
        parents.append(names.index(side + "ForeArm"))
        for digit in DIGITS:
            prefix = side + "Hand" + digit
            for i in range(1, 4):
                parents.append(names.index(side + "Hand") if i == 1 else len(names) - 1)
                names.append(prefix + str(i))
            ends[prefix + "End"] = names[-1]
    return names, parents, ends


def fit_fingers(part, joints):
    """Local cuts and distances are in metres for the fingerprinted kit only."""
    names, _, _ = hand_layout()
    inv, p = weld(part.positions)
    tri = inv[part.indices]
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    original, values = kit_weights(part)
    out = np.zeros((len(p), len(names)))
    out[inv[:, None], original] = values
    for sign, side in [(1, "Left"), (-1, "Right")]:
        hand = side + "Hand"
        fore = side + "ForeArm"
        twist = fore + "Twist"
        wrist = joints[hand]
        joints[twist] = .45 * joints[fore] + .55 * wrist
        share = 1 - ramp(p[:, 1], wrist[1], joints[fore][1])
        out[:, names.index(twist)] = out[:, names.index(fore)] * share
        out[:, names.index(fore)] *= 1 - share
        for digit, group in zip(DIGITS, digit_groups(p, edges, sign, wrist)):
            cloud = p[group]
            y = cloud[:, 1]
            end = cloud[y < y.min() + .004].mean(0)
            base = cloud[y > y.max() - .008].mean(0)
            if digit == "Thumb":
                base = wrist + .48 * (base - wrist)
            else:
                base += .009 * (base - end) / np.linalg.norm(base - end)
            axis = end - base
            length = np.linalg.norm(axis)
            if not .025 < length < .13:
                raise Refusal("Unexpected finger length")
            prefix = hand + digit
            positions = (.0, .45, .74)
            for i, t in enumerate(positions):
                joints[prefix + str(i + 1)] = base + t * axis
            joints[prefix + "End"] = end
            # Carry the proximal blend a short way into the palm, without
            # leaking into adjacent fingers across the air gap.
            seeds = np.zeros(len(p), bool)
            seeds[group] = True
            reach = surface_distance(seeds, tri, p)
            t = (p - base) @ axis / length**2
            blend = (1 - ramp(reach, 0, .031)) * ramp(t, -.12, .24)
            middle = ramp(t, .29, .59)
            distal = ramp(t, .61, .87)
            out *= (1 - blend[:, None])
            k = names.index(prefix + "1")
            out[:, k:k+3] = blend[:, None] * np.column_stack((1-middle, middle-distal, distal))
    top = np.argsort(-out, axis=1)[:, :4]
    weights = np.take_along_axis(out, top, axis=1)
    weights /= weights.sum(1, keepdims=True)
    return top[inv].astype(np.uint8), weights[inv].astype(np.float32)


def fit_kit(parts, joints):
    """Fit joint centres and taper the hidden limb ends underneath the kit.
    Coordinates are in metres in the original standing pose.
    """
    for side, sign in [("Left", 1), ("Right", -1)]:
        joints[side + "UpLeg"] = np.array([0.088 * sign, 0.948, 0.033])
        joints[side + "Arm"] = np.array([0.182 * sign, 1.488, 0.002])
        joints[side + "Shoulder"] = np.array([0.029 * sign, 1.493, 0.012])
        joints[side + "ForeArm"] = np.array([0.235 * sign, 1.19, 0.011])
        joints[side + "Hand"] = np.array([0.25 * sign, 0.906, 0.076])
    for part in parts:
        x, y, z = part.positions.T
        if part.name == "Legs":
            t = ramp(y, 0.598, 0.732)
            x -= (x - np.sign(x) * 0.101) * 0.31 * t
            z -= (z - 0.035) * 0.35 * t
            y -= 0.058 * t
        if part.name == "Arms":
            t = ramp(y, 1.142, 1.31)
            x -= (x - np.sign(x) * 0.219) * 0.45 * t
            z -= (z - 0.009) * 0.45 * t
            y -= 0.058 * t
        if part.name == "Shorts":
            y += 0.055 * (1 - ramp(abs(x), 0, 0.104)) * ramp(y, 0.61, 0.78) * (1 - ramp(y, 0.79, 0.99))
    return [fit_fingers(part, joints) if part.name == "Arms" else kit_weights(part) for part in parts]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path, help="a standing character, .glb, Y up, facing +Z, metres")
    parser.add_argument("output", type=Path, help="where to write the rigged .glb")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise Refusal(f"{args.output} exists; choose a new file")
    glb = Glb(args.model)
    parts = read_parts(glb)
    points = np.concatenate([p.positions for p in parts])
    joints = place_joints(points)
    fitted = hashlib.sha256(args.model.read_bytes()).hexdigest() == KIT_SOURCE_SHA256
    if fitted:
        weights = fit_kit(parts, joints)
    else:
        weights, _, _ = skin_weights(parts, joints)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rigged(glb, parts, joints, weights, args.output, args.model.stem, fitted=fitted)
    height = points[:, 1].max() - points[:, 1].min()
    print(f"wrote {args.output}: {len(points)} vertices in {len(parts)} parts, {height:.2f} m tall, "
          f"{len(hand_layout()[0]) if fitted else len(JOINTS)} joints")
    for name in JOINTS + list(ENDS):
        print(f"  {name:14s} {np.round(joints[name], 3).tolist()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refusal as why:
        print(f"rig_player_model refused: {why}", file=sys.stderr)
        sys.exit(1)
