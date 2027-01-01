"""Average precision of the detector against the human boxes."""
import numpy as np

from ..constants import CLASS_INDEX
from ..geometry import rectangle_overlap

CRITERIA = (("center", 1.), ("center", 2.), ("center", 4.), ("bev", .3), ("bev", .5), ("3d", .3), ("3d", .5))
MAX_RANGE = 60.


def _overlaps(a, b):
    """BEV and 3D IoU of two boxes (x, y, z, length, width, height, yaw)."""
    common = rectangle_overlap((a[0] - b[0], a[1] - b[1]), a[3:5], a[6], b[3:5], b[6])
    tall = max(0, min(a[2] + a[5] / 2, b[2] + b[5] / 2) - max(a[2] - a[5] / 2, b[2] - b[5] / 2))
    return common / (a[3] * a[4] + b[3] * b[4] - common), \
        common * tall / (a[3] * a[4] * a[5] + b[3] * b[4] * b[5] - common * tall)


def _counts(o):
    x, y = o["box"][:2]
    return o["visible"] and o["inside"] and 4 < np.hypot(x, y) < MAX_RANGE and abs(y) < 37


def average_precision(predictions, views, name):
    """{criterion: AP}. Detections on hardly visible objects or outside the evaluated range are ignored."""
    found, total = [], 0
    for n, (boxes, view) in enumerate(zip(predictions, views)):
        objects = [o for o in view.objects if o["label"] == name]
        truth = np.array([o["box"] for o in objects if _counts(o)]).reshape(-1, 7)
        ignored = np.array([o["box"][:2] for o in objects if not _counts(o)]).reshape(-1, 2)
        total += len(truth)
        for d in boxes:
            if d[0] != CLASS_INDEX[name] or np.hypot(d[2], d[3]) >= MAX_RANGE:
                continue
            distance = np.hypot(truth[:, 0] - d[2], truth[:, 1] - d[3])
            overlap = np.zeros((len(truth), 2))
            for j in np.where(distance < 15)[0]:
                overlap[j] = _overlaps([float(v) for v in d[2:9]], truth[j])
            other = np.hypot(ignored[:, 0] - d[2], ignored[:, 1] - d[3]).min() if len(ignored) else np.inf
            found.append((d[1], n, distance, overlap, other))
    found.sort(key=lambda f: -f[0])
    out = {}
    for kind, limit in CRITERIA:
        used, hits = set(), []
        for _, n, distance, overlap, other in found:
            cost = distance if kind == "center" else -overlap[:, 0 if kind == "bev" else 1]
            cost = np.array([np.inf if (n, j) in used else c for j, c in enumerate(cost)])
            j = int(cost.argmin()) if len(cost) else -1
            if j >= 0 and (cost[j] < limit if kind == "center" else -cost[j] >= limit):
                used.add((n, j))
                hits.append(1)
            elif other >= max(2, limit if kind == "center" else 0):
                hits.append(0)
        hits = np.cumsum(hits)
        recall, precision = hits / max(total, 1), hits / np.arange(1, len(hits) + 1)
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        q = np.searchsorted(recall, np.linspace(.01, 1, 100) - 1e-12)
        out[f"{kind} {limit:g}"] = float(100 * np.mean([precision[i] if i < len(precision) else 0. for i in q]))
    return dict(objects=total, **out)
