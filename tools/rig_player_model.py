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
Only numpy is needed.
"""
from __future__ import annotations

import argparse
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
    tri = to_welded[triangles]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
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


def write_rigged(glb: Glb, parts: list[Part], joints, weights, path: Path, source_name: str):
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
    for k, name in enumerate(JOINTS):
        parent = joints[JOINTS[PARENT[k]]] if PARENT[k] >= 0 else np.zeros(3)
        nodes.append({"name": name, "translation": (joints[name] - parent).tolist()})
    for k in range(len(JOINTS)):
        children = [first_joint + c for c in range(len(JOINTS)) if PARENT[c] == k]
        children += [len(nodes) + i for i, (e, owner) in enumerate(ENDS.items()) if owner == JOINTS[k]]
        if children:
            nodes[first_joint + k]["children"] = children
    for end, owner in ENDS.items():
        nodes.append({"name": end, "translation": (joints[end] - joints[owner]).tolist()})
    inverse_bind = np.stack([np.linalg.inv(np.block([[np.eye(3), joints[n][:, None]], [np.zeros((1, 3)), 1]])).T
                             for n in JOINTS]).astype(np.float32).reshape(len(JOINTS), 16)
    skin = {"name": "Kinetica", "joints": list(range(first_joint, first_joint + len(JOINTS))),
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
    weights, _, _ = skin_weights(parts, joints)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rigged(glb, parts, joints, weights, args.output, args.model.stem)
    height = points[:, 1].max() - points[:, 1].min()
    print(f"wrote {args.output}: {len(points)} vertices in {len(parts)} parts, {height:.2f} m tall, "
          f"{len(JOINTS)} joints")
    for name in JOINTS + list(ENDS):
        print(f"  {name:14s} {np.round(joints[name], 3).tolist()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refusal as why:
        print(f"rig_player_model refused: {why}", file=sys.stderr)
        sys.exit(1)
