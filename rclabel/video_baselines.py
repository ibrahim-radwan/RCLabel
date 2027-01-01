"""Two published label generators that combine several images of a video, applied to the same detections as RCLabel.

``plot``: label generation of PLOT (ECCV 2026), re-implemented from Sections 3.2-3.3 of the paper; its code is not
public. Image points are tracked between adjacent key frames with AllTracker, the motion of each object follows from a
rigid alignment of the tracked depth points, and the points of a window are joined. The paper leaves the length of the
window, the percentile of the box extent and the shift away from the camera open; they were selected on the
development scenes. The known motion of the vehicle is used.

``monosowa`` of ``depth_baselines`` receives the same depth maps of all key frames.
"""
import collections
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from .constants import MAX_LINK_SECONDS
from .parallel import processes

TRACK_WIDTH = 1024             # image width for the point tracker
MIN_OVERLAP = .4               # smallest IoU of a tracked and a detected mask (Eq. 2 of PLOT)
MIN_VISIBLE = .36              # smallest visibility times confidence of a tracked point
MOVED = 2.                     # metres in the window from which the motion gives the heading


def world_points(d, samples):
    """Depth samples (u, v, depth) of one object as 3D points in the world."""
    s = samples.astype(float)
    return (np.c_[s[:, :2], np.ones(len(s))] @ np.linalg.inv(d.K).T * s[:, 2:3]) @ d.R.T + d.origin


# Links between adjacent images ---------------------------------------------------------------------------------------
def load_tracker(root, weights):
    """AllTracker from its official repository (``root``) with the official weights."""
    import torch
    sys.path.append(str(root))
    from nets.alltracker import Net
    model, state = Net(16), torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state), strict=True)
    return model.cuda().eval()


def read_image(path):
    import cv2
    im = cv2.imread(str(path))
    s = TRACK_WIDTH / im.shape[1]
    small = cv2.resize(im, (TRACK_WIDTH, int(round(im.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB), s


def flow(model, a, b):
    """Displacement of every pixel of ``a`` in ``b`` and its visibility and confidence."""
    import torch
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        x = torch.from_numpy(np.stack([a, b])).permute(0, 3, 1, 2)[None].cuda().float()
        f, v, _, _ = model(x, iters=4)
    return [z.reshape(2, *a.shape[:2]).float().cpu().numpy() for z in (f, v)]


def _sample(field, uv, scale):
    import cv2
    p = ((uv + .5) * scale - .5).astype(np.float32)
    return np.stack([cv2.remap(c.astype(np.float32), p[None, :, 0], p[None, :, 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)[0] for c in field], 1)


def _mask_pixels(mask):
    x0, y0, shape, bits = mask
    v, u = np.where(np.unpackbits(bits)[:shape[0] * shape[1]].reshape(shape))
    return np.c_[u + x0, v + y0], (x0, y0, x0 + shape[1], y0 + shape[0]), max(2., max(shape) / 24)


def _cells(p, size):
    return np.unique((p[:, 0] // size).astype(np.int64) * 100003 + (p[:, 1] // size).astype(np.int64))


def _overlap(moved, target):
    """IoU of the moved mask pixels and a mask, both on a coarse grid."""
    pixels, (x0, y0, x1, y1), size = target
    if (moved[:, 0].max() < x0 - size or moved[:, 0].min() > x1 + size
            or moved[:, 1].max() < y0 - size or moved[:, 1].min() > y1 + size):
        return 0.
    a, b = _cells(moved, size), _cells(pixels, size)
    both = len(np.intersect1d(a, b, assume_unique=True))
    return both / max(1, len(a) + len(b) - both)


def match(displacement, visible, scale, now, then):
    """{object of the first image: (object of the second, moved samples, visibility)}. now, then: {object: depth entry}."""
    rows, columns, out = list(now), list(then), {}
    targets, share = [_mask_pixels(then[k][1]) for k in columns], np.zeros((len(now), len(then)))
    for i, a in enumerate(rows):
        pixels = _mask_pixels(now[a][1])[0].astype(float)
        if len(pixels):
            pixels = pixels[np.linspace(0, len(pixels) - 1, min(len(pixels), 1500)).astype(int)]
            moved = pixels + _sample(displacement, pixels, scale) / scale
            share[i] = [_overlap(moved, t) for t in targets]
    for i, k in zip(*linear_sum_assignment(-share)):
        if share[i, k] >= MIN_OVERLAP:
            p = now[rows[i]][0][:, :2].astype(float)
            out[rows[i]] = (columns[k], (p + _sample(displacement, p, scale) / scale).astype(np.float32),
                            _sample(visible[:1] * visible[1:], p, scale)[:, 0].astype(np.float32))
    return out


def links(detections, depth, files, root, weights):
    """Links of all objects between adjacent key frames of each camera. ``files``: {(frame, camera): image path}."""
    from concurrent.futures import ThreadPoolExecutor
    objects, times, views = collections.defaultdict(dict), {}, collections.defaultdict(set)
    for i, v in depth.items():
        d = detections[i]
        if not d.background:
            objects[d.key][i], times[d.key] = v, d.time
            views[d.scene, d.camera].add(d.key)
    pairs = [(a, b) for v in sorted(views) for order in [sorted(views[v], key=times.get)]
             for a, b in zip(order, order[1:]) if (times[b] - times[a]) / 1e6 < MAX_LINK_SECONDS]
    model, out, wait = load_tracker(root, weights), {}, collections.deque()
    with ThreadPoolExecutor(3) as pool:
        def read(pair):
            return [read_image(files[k]) for k in pair]
        wait.extend(pool.submit(read, p) for p in pairs[:6])
        for n, (a, b) in enumerate(pairs):
            (first, scale), (second, _) = wait.popleft().result()
            if n + 6 < len(pairs):
                wait.append(pool.submit(read, pairs[n + 6]))
            out.update(match(*flow(model, first, second), scale, objects[a], objects[b]))
    return out


# PLOT ----------------------------------------------------------------------------------------------------------------
def rigid(a, b):
    """Rotation and translation with the smallest squared error of ``b - (R a + t)``, and the root mean square error."""
    ma, mb = a.mean(0), b.mean(0)
    u, _, v = np.linalg.svd((a - ma).T @ (b - mb))
    sign = np.diag([1., 1., np.sign(np.linalg.det(v.T @ u.T))])
    R = v.T @ sign @ u.T
    t = mb - R @ ma
    return R, t, float(np.sqrt(((a @ R.T + t - b) ** 2).sum(1).mean()))


def _chain(motion, i, j):
    """Motion of the object from image i to image j."""
    R, t = np.eye(3), np.zeros(3)
    for k in (range(i, j) if i < j else range(i - 1, j - 1, -1)):
        r, s = motion[k][:2] if i < j else (motion[k][0].T, -motion[k][0].T @ motion[k][1])
        R, t = r @ R, r @ t + s
    return R, t


def joined_box(points, motion, i, window, percentile):
    """Center (x, y), yaw and size of the object in image ``i`` from the joined points of a window of images."""
    first = last = i
    while last + 1 < len(points) and last - i < window // 2 and motion[last] is not None:
        last += 1
    while first > 0 and i - first < window // 2 and motion[first - 1] is not None:
        first -= 1
    images = range(first, last + 1)
    cost = [sum(motion[k][2] for f in images for k in range(min(r, f), max(r, f))) for r in images]
    reference = images[int(np.argmin(cost))]
    union = []
    for f in images:
        R, t = _chain(motion, f, reference)
        union.append(points[f] @ R.T + t)
    R, t = _chain(motion, reference, i)
    union, own = np.concatenate(union) @ R.T + t, points[i].mean(0)

    def center(f):
        R, t = _chain(motion, i, f)
        return (R @ own + t)[:2]
    path = center(last) - center(first)
    if np.hypot(*path) > MOVED:
        step = center(min(last, i + 1)) - center(max(first, i - 1))
        yaw = np.arctan2(*(step if np.hypot(*step) > .3 else path)[::-1])
    else:
        flat = union[:, :2] - union[:, :2].mean(0)
        yaw = np.arctan2(*np.linalg.eigh(flat.T @ flat)[1][::-1, 1])
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    low, high = np.percentile(union[:, :2] @ axes.T, [percentile, 100 - percentile], axis=0)
    return (low + high) / 2 @ axes, yaw, high - low


def _tracklet(job):
    points, samples, moved, wanted, window, percentile = job
    motion = []
    for k, (uv, visible) in enumerate(moved):
        near = samples[k + 1][:, :2]
        gap = ((uv[:, None] - near[None]) ** 2).sum(2)
        j, radius = gap.argmin(1), max(3., .03 * np.ptp(near, 0).max())
        ok = (gap[np.arange(len(j)), j] < radius ** 2) & (visible > MIN_VISIBLE)
        motion.append(rigid(points[k][ok], points[k + 1][j[ok]]) if ok.sum() >= 6 else None)
    return {i: joined_box(points, motion, n, window, percentile)[0] for n, i in wanted}


def plot(detections, depth, linked, settings, wanted, workers=8):
    """{detection: position} for ``wanted``. ``settings``: {class: {window: images, percentile: %}}."""
    follow = {a: v[0] for a, v in linked.items() if detections[a].label == detections[v[0]].label}
    later, jobs = set(follow.values()), []
    for a in depth:
        d = detections[a]
        if a in later or d.background or d.label not in settings:
            continue
        chain = [a]
        while chain[-1] in follow:
            chain.append(follow[chain[-1]])
        chosen = [(n, i) for n, i in enumerate(chain) if i in wanted]
        if chosen:
            s = settings[d.label]
            jobs.append(([world_points(detections[i], depth[i][0]) for i in chain], [depth[i][0] for i in chain],
                         [linked[i][1:3] for i in chain[:-1]], chosen, s["window"], s["percentile"]))
    out = {}
    with processes(workers) as pool:
        for part in pool.map(_tracklet, jobs, chunksize=16):
            out.update(part)
    return out
