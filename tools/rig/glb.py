"""Read the packed red mesh and write a portable GLB with one skinned player."""

import json
import struct
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .skin import NAMES, PARENTS, fit_piece, unit
from .track import RADIUS


def unpack(path):
    raw = path.read_bytes()
    magic, version, length, n = struct.unpack_from("<4sIII", raw)
    if (magic, version, length) != (b"glTF", 2, len(raw)):
        raise ValueError("Invalid glTF")
    doc = json.loads(raw[20 : 20 + n])

    def read(index):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        dt = {5126: "<f4", 5123: "<u2", 5121: "u1"}[acc["componentType"]]
        return np.frombuffer(
            raw,
            dt,
            count=view["byteLength"] // np.dtype(dt).itemsize,
            offset=28 + n + view.get("byteOffset", 0),
        ).reshape(acc["count"], -1)

    return doc, read


def fit(path, bind):
    doc, read = unpack(path)
    verts, idx, weights = [], [], []
    for node in doc["nodes"]:
        primitive = doc["meshes"][node["mesh"]]["primitives"][0]
        xyz, w = fit_piece(node["name"], read(primitive["attributes"]["POSITION"]), bind)
        idx.append(read(primitive["indices"]).astype(int).reshape(-1, 3) + sum(map(len, verts)))
        verts.append(xyz)
        weights.append(w)
    v, f, w = map(np.concatenate, (verts, idx, weights))
    if (
        not np.isfinite(v).all()
        or not np.allclose(w.sum(axis=1), 1)
        or np.max(np.count_nonzero(w, axis=1)) > 4
    ):
        raise ValueError("Invalid skin")
    return v, f, w, doc["materials"][0]


def football():
    # Truncated icosahedron. Each pentagon and hexagon has a bevelled border.
    g = (1 + np.sqrt(5)) / 2
    pts = unit(
        np.array([np.roll([0.0, i, j * g], k) for k in range(3) for i in (-1, 1) for j in (-1, 1)])
    )
    polys = [[] for _ in pts]
    for tri in ConvexHull(pts).simplices:
        ring = []
        for i, j in zip(tri, np.roll(tri, 1)):
            for a, b in [(i, j), (j, i)]:
                t = (2 * pts[a] + pts[b]) / 3
                ring.append(t)
                if not any(np.allclose(t, z) for z in polys[a]):
                    polys[a].append(t)
        polys.append(ring)
    groups = []
    for shapes in (polys[:12], polys[12:]):
        positions, faces = [], []
        for ring in shapes:
            c = unit(np.mean(ring, axis=0))
            u = unit(np.cross(c, [0.31, 0.66, 0.28]))
            ring = sorted(ring, key=lambda t: np.arctan2(t @ np.cross(c, u), t @ u))
            n = len(ring)
            index = len(positions)
            positions.append(c)
            for row, (r, h) in enumerate([(0.32, 1), (0.64, 1), (0.94, 0.999), (1, 0.982)]):
                positions.extend(unit(c * (1 - r) + unit(ring) * r) * h)
                for k in range(n):
                    a = index + 1 + row * n + k
                    b = index + 1 + row * n + (k + 1) % n
                    if row == 0:
                        faces.append((index, a, b))
                    else:
                        faces.extend([(a - n, a, b), (a - n, b, b - n)])
        groups.append((np.array(positions) * RADIUS, np.array(faces)))
    return groups


def coherent(q):
    flips = np.sum(q[1:] * q[:-1], axis=1) < 0
    return q * np.cumprod(np.where(np.r_[False, flips], -1.0, 1.0))[:, None]


def write(path, skin, bind, motion=None):
    v, f, w, red = skin
    binary = bytearray()
    accessors, views = [], []

    def add(x, kind, dtype="<f4", target=None):
        a = np.ascontiguousarray(x, dtype=dtype)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite GLB data")
        view = dict(buffer=0, byteOffset=len(binary), byteLength=a.nbytes)
        if target:
            view["target"] = target
        entry = dict(
            bufferView=len(views),
            componentType={"<f4": 5126, "<u2": 5123, "u1": 5121}[dtype],
            count=len(a),
            type=kind,
        )
        if kind in ["VEC3", "SCALAR"]:
            entry.update(
                min=a.reshape(len(a), -1).min(0).tolist(), max=a.reshape(len(a), -1).max(0).tolist()
            )
        views.append(view)
        binary.extend(a.tobytes())
        binary.extend(bytes(-len(binary) % 4))
        accessors.append(entry)
        return len(accessors) - 1

    def mesh(xyz, faces, material):
        norm = np.zeros_like(xyz)
        a, b, c = xyz[faces].transpose(1, 0, 2)
        for j in faces.T:
            np.add.at(norm, j, np.cross(b - a, c - a))
        attr = dict(
            POSITION=add(xyz, "VEC3", target=34962), NORMAL=add(unit(norm), "VEC3", target=34962)
        )
        return dict(
            attributes=attr, indices=add(faces.flatten(), "SCALAR", "<u2", 34963), material=material
        )

    player = mesh(v, f, 0)
    indices = np.argsort(-w, axis=1)[:, :4]
    vals = np.take_along_axis(w, indices, axis=1)
    indices[vals == 0] = 0
    player["attributes"].update(
        JOINTS_0=add(indices, "VEC4", "u1", 34962), WEIGHTS_0=add(vals, "VEC4", target=34962)
    )
    nodes = []
    for i, (name, parent) in enumerate(zip(NAMES, PARENTS)):
        nodes.append(dict(name=name, translation=(bind[i] - (bind[parent] if i else 0)).tolist()))
        if i:
            nodes[parent].setdefault("children", []).append(i)
    nodes.append(dict(name="Kinetica Red", mesh=0, skin=0))
    ibm = np.tile(np.eye(4), (22, 1, 1))
    ibm[:, 3, :3] = -bind
    roots = [0, 22]
    doc = dict(
        asset=dict(version="2.0", generator="Kinetica"),
        scene=0,
        scenes=[dict(nodes=roots)],
        nodes=nodes,
        skins=[
            dict(
                name="Kinetica 22",
                joints=list(range(22)),
                skeleton=0,
                inverseBindMatrices=add(ibm, "MAT4"),
            )
        ],
        meshes=[dict(name="Red", primitives=[player])],
        materials=[red],
        accessors=accessors,
        bufferViews=views,
    )
    if motion is not None:
        xyz, rot, fps, ball = motion
        samplers, channels = [], []
        times = add(np.arange(len(xyz)) / fps, "SCALAR")

        def animate(i, t, q):
            for key, data, kind in [("translation", t, "VEC3"), ("rotation", coherent(q), "VEC4")]:
                channels.append(dict(sampler=len(samplers), target=dict(node=i, path=key)))
                samplers.append(dict(input=times, output=add(data, kind), interpolation="LINEAR"))

        for i, parent in enumerate(PARENTS):
            inv = rot[:, parent].transpose(0, 2, 1) if i else np.eye(3)
            t = (inv @ (xyz[:, i] - xyz[:, parent])[..., None])[..., 0] if i else xyz[:, 0]
            animate(i, t, Rotation.from_matrix(inv @ rot[:, i]).as_quat())
        if ball is not None:
            for name, color in [("Ink", 0.015), ("Ivory", 0.91)]:
                doc["materials"].append(
                    dict(
                        name=name,
                        pbrMetallicRoughness=dict(
                            baseColorFactor=[color, color, color, 1],
                            metallicFactor=0,
                            roughnessFactor=0.61,
                        ),
                    )
                )
            doc["meshes"].append(
                dict(
                    name="Match ball",
                    primitives=[
                        mesh(pos, faces, mat) for mat, (pos, faces) in enumerate(football(), 1)
                    ],
                )
            )
            roots.append(len(nodes))
            animate(len(nodes), *ball)
            nodes.append(dict(name="Ball", mesh=1, translation=ball[0][0].tolist()))
        doc["animations"] = [dict(name="Kinetica | Match", channels=channels, samplers=samplers)]
    doc["buffers"] = [dict(byteLength=len(binary))]
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    path.write_bytes(
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
        + header
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )
