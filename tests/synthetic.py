"""A small simulated data set in the format of MAN TruckScenes: JSON tables, radar files, 2D boxes and depth."""
import json

import numpy as np

from rclabel.config import Config, DetectorPass
from rclabel.geometry import box_corners

SCENES, FRAMES, WIDTH, HEIGHT = 6, 12, 1000, 500
K = np.array([[800., 0, 500], [0, 800., 250], [0, 0, 1]])
CAMERA_R = np.array([[0., 0, 1], [-1, 0, 0], [0, -1, 0]])     # camera axes: right, down, forward
CAMERA_T = np.array([1., 0, 2.])
CAR = (4.4, 1.85, 1.55)
IDENTITY = [1., 0, 0, 0]
CAMERA_Q = [.5, -.5, .5, -.5]


def write_radar(path, points):
    head = (f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z vrel_x vrel_y vrel_z rcs\nSIZE 4 4 4 4 4 4 4\nTYPE F F F F F F F\n"
            f"COUNT 1 1 1 1 1 1 1\nWIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA binary\n")
    path.write_bytes(head.encode() + points.astype(np.float32).tobytes())


def near_side(center, rng, n=8):
    """Radar points on the rear side of a car that drives ahead."""
    return np.c_[np.full(n, center[0] - CAR[0] / 2) + rng.normal(0, .1, n),
                 center[1] + rng.uniform(-.8, .8, n), rng.uniform(.3, 1.2, n)]


def create(root, seed=0):
    """Writes the data set. Returns (configuration, scene names, boxes per image, depth function)."""
    rng, root = np.random.default_rng(seed), root
    (root / "tables").mkdir(parents=True)
    (root / "samples" / "RADAR").mkdir(parents=True)
    t = {n: [] for n in ("scene", "sample", "sample_data", "ego_pose", "sample_annotation", "instance")}
    t["calibrated_sensor"] = [
        dict(token="cam", translation=CAMERA_T.tolist(), rotation=CAMERA_Q, camera_intrinsic=K.tolist()),
        dict(token="rad", translation=[0, 0, 0], rotation=IDENTITY, camera_intrinsic=[])]
    t["category"] = [dict(token="c", name="vehicle.car")]
    t["visibility"] = [dict(token=str(i), level=v) for i, v in enumerate(("v0-40", "v40-60", "v60-80", "v80-100"))]
    boxes, distances, names = {}, {}, []
    for s in range(SCENES):
        name = f"scene-{s}"
        names.append(name)
        t["scene"].append(dict(token=name, name=name, description=""))
        speed = 15.
        cars = [(np.array([rng.uniform(15, 25), 0.]), 14.), (np.array([rng.uniform(35, 45), -3.5]), 16.),
                (np.array([rng.uniform(25, 60), 4.]), 15.)]
        t["instance"] += [dict(token=f"{name}-{j}", category_token="c") for j in range(len(cars))]
        for i in range(FRAMES):
            token, dt = f"{s:02x}{i:06x}", .5 * i
            stamp = int(1e6 * (1000 * (s + 1) + dt))
            t["sample"].append(dict(token=token, scene_token=name, timestamp=stamp))
            t["ego_pose"].append(dict(token=f"e{token}", timestamp=stamp, translation=[speed * dt, 0, 0], rotation=IDENTITY))
            for sensor, folder in (("cam", "CAM"), ("rad", "RADAR")):
                t["sample_data"].append(dict(
                    token=f"{sensor}{token}", sample_token=token, ego_pose_token=f"e{token}", calibrated_sensor_token=sensor,
                    filename=f"samples/{folder}/{token}", is_key_frame=True, timestamp=stamp, prev="", next=""))
            found, points = [], []
            for j, (start, v) in enumerate(cars):
                center = np.array([start[0] + (v - speed) * dt, start[1]])          # in the vehicle frame
                c = (box_corners((*center, CAR[2] / 2), CAR, 0.) - CAMERA_T) @ CAMERA_R
                u = c @ K.T
                u = u[:, :2] / u[:, 2:]
                found.append((*(u.min(0) + rng.normal(0, .5, 2)), *(u.max(0) + rng.normal(0, .5, 2)), .9, 2))
                distances[token, j] = np.hypot(*(center - CAMERA_T[:2]))
                p = near_side(center, rng)
                ray = p / np.linalg.norm(p, axis=1, keepdims=True)
                points.append(np.c_[p, ray * (ray[:, :1] * (v - speed)), np.full(len(p), 5.)])
                t["sample_annotation"].append(dict(
                    sample_token=token, instance_token=f"{name}-{j}", translation=[speed * dt + center[0], center[1], CAR[2] / 2],
                    size=[CAR[1], CAR[0], CAR[2]], rotation=IDENTITY, visibility_token="3", num_lidar_pts=10))
            clutter = np.c_[rng.uniform(8, 70, 40), rng.uniform(-12, 12, 40), rng.uniform(0, 1.5, 40)]    # standing
            ray = clutter / np.linalg.norm(clutter, axis=1, keepdims=True)
            points.append(np.c_[clutter, ray * (-ray[:, :1] * speed), rng.uniform(-12, 0, 40)])
            write_radar(root / "samples" / "RADAR" / token, np.concatenate(points))
            boxes[token, "CAM"] = np.array(found, np.float32)
    for name, rows in t.items():
        (root / "tables" / f"{name}.json").write_text(json.dumps(rows))
    cfg = Config("truckscenes", str(root), "tables", (WIDTH, HEIGHT), "CAM", DetectorPass(0, 0, 0, False), 0, 0, 0., .4,
                 label_stride=1, label_offset=0)

    def depth(detections):
        """Depth samples with a relative error of 8 % per object."""
        out = {}
        for i, d in enumerate(detections):
            if not d.background:
                z = (distances[d.token, d.index] - CAR[0] / 2) * np.exp(rng.normal(0, .08))
                u, v = (d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2
                out[i] = np.tile(np.float32([u, v, z]), (20, 1)), (0, 0, (8, 8), np.packbits(np.ones(64, bool)))
        return out
    return cfg, names, boxes, depth
