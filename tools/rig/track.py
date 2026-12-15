"""Local grass motion and a ball track. Never treat inferred depth as a measurement."""

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.spatial.transform import Rotation
from .skin import UP

RADIUS = 0.11


def observations(video, frames, labels):
    """Refine sparse hand labels using a circular template in the source image."""
    import cv2

    anchors = np.asarray(labels, dtype=float)
    times = np.array([f["frame"] for f in frames])
    if (
        anchors.ndim != 2
        or anchors.shape[1] != 3
        or not np.isfinite(anchors).all()
        or np.any(np.diff(anchors[:, 0]) <= 0)
        or anchors[0, 0] != times[0]
        or anchors[-1, 0] != times[-1]
    ):
        raise ValueError("Cover the motion interval with ordered [frame,x,y] ball labels")
    v = cv2.VideoCapture(str(video))
    if not v.isOpened() or not v.set(cv2.CAP_PROP_POS_FRAMES, int(times[0])):
        raise ValueError("Cannot seek video")
    y, x = np.mgrid[-14:15, -14:15]
    dist = np.hypot(y, x)
    kernel = np.uint8(100 + (dist <= 8) * 133 - (abs(dist - 9) < 1.5) * 28)
    penalty = 0.00065 * np.sum(np.square(np.mgrid[-20:21, -20:21]), axis=0)
    result = []
    for t in times:
        ok, img = v.read()
        if not ok or img.shape[:2] != (1080, 1920):
            raise ValueError("This ball template requires the full 1080p source")
        u, w = [round(np.interp(t, anchors[:, 0], col)) for col in anchors.T[1:]]
        patch = img[w - 34 : w + 35, u - 34 : u + 35]
        if patch.shape[:2] != (69, 69):
            raise ValueError(f"Ball too close to image boundary at {t}")
        response = cv2.matchTemplate(
            cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), kernel, cv2.TM_CCOEFF_NORMED
        )
        j, i = np.unravel_index((response - penalty).argmax(), response.shape)
        if response[j, i] < 0.55:
            raise ValueError(f"Check ball label at {t}")
        result.append([int(u + i - 20), int(w + j - 20), float(response[j, i])])
    v.release()
    return np.array(result)


def follow_grass(video, frames, centre, rot, K, heights):
    """Integrate background flow under the player to estimate a local root path."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0]["frame"])
    ground = centre - UP * heights[:, None]
    projected = (ground[:, None] @ rot.transpose(0, 2, 1))[:, 0]
    uv = projected[:, :2] / projected[:, 2:] * K[:, :1] + K[:, 1:]
    steps = [np.zeros(3)]
    last = None
    for i, f in enumerate(frames):
        ok, img = cap.read()
        if not ok:
            raise ValueError("Missing video frame")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if last is not None:
            pts = uv[i - 1] + np.mgrid[-135:136:15, -36:37:12].reshape(2, -1).T
            pts = pts[abs(pts[:, 0] - uv[i - 1, 0]) >= 60].astype("f")
            shifted, status, err = cv2.calcOpticalFlowPyrLK(
                last, gray, pts, None, winSize=(21, 21), maxLevel=3
            )
            valid = (status.ravel() == 1) & (err.ravel() < 14)
            if valid.sum() < 12:
                raise ValueError(f"Insufficient grass flow at {f['frame']}")
            prev = uv[i - 1] + np.median((shifted - pts)[valid], axis=0)
            ray = np.r_[(prev - K[i, 1:]) / K[i, 0], 1.0] @ rot[i]
            steps.append(ground[i] - ray * (ground[i, 1] / ray[1]))
        last = gray
    cap.release()
    path = np.cumsum(smooth(steps, 2, axis=0), axis=0)
    path[:, 1] = heights
    return path


def ball_motion(pixels, centre, rot, K, root, fps, flight):
    # Use a rolling ball until the annotated kick. The flight's vertical launch
    # speed is an input assumption. A single image does not resolve depth.
    rays = np.column_stack(((pixels[:, :2] - K[:, 1:]) / K[:, :1], np.ones(len(K))))
    rays = (rays[:, None] @ rot)[:, 0]
    y = np.full(len(root), RADIUS)
    if flight:
        start, speed = flight
        if not 0 <= start < len(root) or not speed > 0:
            raise ValueError("Invalid flight parameters")
        t = np.maximum(0, np.arange(len(root)) - start) / fps
        y += np.maximum(0, speed * t - 4.905 * t * t)
    depth = (y + centre[:, 1] - root[:, 1]) / rays[:, 1]
    if (depth <= 0).any() or not np.isfinite(depth).all():
        raise ValueError("Ball ray does not meet the assumed height")
    pos = rays * depth[:, None] - centre + root
    # Limit single-pixel depth noise. Do not filter across the kick.
    split = flight[0] + 1 if flight else len(pos)
    pos[:split] = smooth(pos[:split], 1.15, axis=0, mode="nearest")
    pos[:, 1] = y
    return pos


def spin(pos):
    y = pos[:, 1]
    quats = [Rotation.identity()]
    for i, d in enumerate(np.diff(pos, axis=0), 1):
        if y[i] <= RADIUS or i == 1:
            delta = Rotation.from_rotvec(np.cross(UP, d) / RADIUS)
        quats.append(delta * quats[-1])
    return Rotation.concatenate(quats).as_quat()


def fit_contacts(pos, boots, faces, touches):
    """Move only the estimated ground-plane centres. Keep 2D observations intact.

    Sample each actual skinned boot triangle at ~1 cm spacing along its long
    direction. For each point within the vertical extent of the ball, the
    exclusion zone in XZ is a circle. Find a nearby boundary by angular search.
    """
    # Boot rings have short circumferential edges. Include both triangle interiors
    # and long edges in the contact check, including the undersides of the studs.
    weights = np.array([(a, b, 8 - a - b) for a in range(9) for b in range(9 - a)]) / 8

    def correction(i, centre, force):
        if min(np.linalg.norm(boots[i] - centre, axis=1)) > 0.34:
            if force:
                raise ValueError(f"Touch too far from either boot at index {i}")
            return np.zeros(3)
        samples = (weights @ boots[i, faces]).reshape(-1, 3)
        d = samples - centre
        d = d[(abs(d[:, 1]) < RADIUS) & (np.linalg.norm(d, axis=1) < 0.34)]
        if not len(d):
            if force:
                raise ValueError(f"Boot too high for a touch at index {i}")
            return np.zeros(3)
        if np.min(np.linalg.norm(d, axis=1)) >= RADIUS:
            if not force:
                return np.zeros(3)
            flat = d[:, [0, 2]]
            mag = np.linalg.norm(flat, axis=1)
            gap = mag - np.sqrt(RADIUS**2 - d[:, 1] ** 2)
            k = gap.argmin()
            if gap[k] > 0.19:
                raise ValueError(f"Unreliable touch at index {i}")
            return np.array([d[k, 0], 0, d[k, 2]]) * (gap[k] / mag[k])
        # Resolve overlaps along the shortest unobstructed direction.
        angles = np.arange(72) * np.pi / 36
        directions = np.stack([np.cos(angles), np.zeros(72), np.sin(angles)], axis=1)
        best = np.inf
        for direction in directions:
            t = d @ direction
            disc = t * t + RADIUS**2 - (d * d).sum(1)
            ok = disc >= 0
            start = t[ok] - np.sqrt(disc[ok])
            end = t[ok] + np.sqrt(disc[ok])
            step = 0
            while True:
                nxt = end[start <= step].max(initial=0)
                if nxt <= step or nxt >= best:
                    break
                step = nxt
            if nxt < best:
                best = nxt
                delta = direction * best
        return delta

    offset = np.zeros_like(pos)
    for i in touches:
        if not 0 <= i < len(pos) or abs(pos[i, 1] - RADIUS) > 0.001:
            raise ValueError("Expected a visible ground touch in this clip")
        d = correction(i, pos[i], True)
        offset += np.exp(-0.5 * ((np.arange(len(pos)) - i) / 1.65) ** 2)[:, None] * d
    pred = pos + offset
    for i in range(len(pos)):
        pred[i] += correction(i, pred[i], False)
    return pred
