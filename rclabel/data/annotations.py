"""Human annotations, used for scoring only.

Both data sets annotate a tractor and its trailer as two objects, whereas camera and radar observe
one vehicle. ``join_trailers`` combines each trailer with the truck that pulls it.
"""
import numpy as np

CATEGORY = {
    "vehicle.car": "Car", "vehicle.truck": "Truck", "vehicle.bus.rigid": "Truck", "vehicle.bus.bendy": "Truck",
    "human.pedestrian.adult": "Pedestrian", "human.pedestrian.child": "Pedestrian",
    "human.pedestrian.construction_worker": "Pedestrian", "human.pedestrian.police_officer": "Pedestrian",
    "vehicle.bicycle": "Cyclist", "vehicle.motorcycle": "Cyclist",
}


def class_of(annotation):
    return CATEGORY.get(annotation["category"])


def visibility_level(table):
    """Visibility token -> 1 (least visible) ... 4 (fully visible)."""
    # "level" is a number in MAN TruckScenes and text such as "v40-60" in nuScenes
    order = sorted(table, key=lambda v: int(str(v["level"]).lstrip("v").split("-")[0]))
    return {v["token"]: i + 1 for i, v in enumerate(order)}


def _corners(a):
    l, w, h = a["size"]
    grid = np.array([[i * l / 2, j * w / 2, k * h / 2] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    return grid @ a["R"].T + a["center"]


def join_trailers(annotations):
    trailers = [a for a in annotations if a["category"] == "vehicle.trailer"]
    trucks = [a for a in annotations if a["category"] == "vehicle.truck"]
    pairs = []
    for i, t in enumerate(trailers):
        for j, k in enumerate(trucks):
            d = (k["center"] - t["center"]) @ t["R"]
            gap = d[0] - t["size"][0] / 2 - k["size"][0] / 2
            aligned = float(k["R"][:, 0] @ t["R"][:, 0]) > 0.5
            if d[0] > 0 and abs(d[1]) < 2.5 and -6.5 < gap < 2.5 and aligned:
                pairs.append((abs(d[1]) + max(gap, 0), i, j))
    partner, used = {}, set()
    for _, i, j in sorted(pairs, key=lambda p: p[0]):
        if i not in partner and j not in used:
            partner[i] = j
            used.add(j)
    joined_ids = {id(trucks[j]) for j in used}
    out = [a for a in annotations if a["category"] != "vehicle.trailer" and id(a) not in joined_ids]
    for i, t in enumerate(trailers):
        if i not in partner:
            out.append(dict(t, category="vehicle.truck"))
            continue
        k, R = trucks[partner[i]], t["R"]
        c = (np.r_[_corners(t), _corners(k)] - t["center"]) @ R
        lo, hi = c.min(0), c.max(0)
        out.append(dict(
            instance=k["instance"], category="vehicle.truck",
            center=t["center"] + R @ np.array([(lo[0] + hi[0]) / 2, 0, (lo[2] + hi[2]) / 2]),
            size=(float(hi[0] - lo[0]), max(t["size"][1], k["size"][1]), float(hi[2] - lo[2])), R=R,
            visibility=max(t["visibility"], k["visibility"]), lidar_points=t["lidar_points"] + k["lidar_points"]))
    return out
