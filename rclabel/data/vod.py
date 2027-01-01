"""View-of-Delft: frames, radar points and annotations. The files have the KITTI format, without times.

The recordings are cut into drives where the pose of the vehicle jumps. The frames follow at 10 Hz. As on
the other data sets, every fifth frame (0.5 s) is a key frame. The world frame is the odometry frame, whose
zero height is the road. The poses in the files are camera -> world, despite their names.
"""
import json
from pathlib import Path

import numpy as np

from ..types import Frame, Pose, Scan

RATE = 10.                  # frames per second
KEY_STEP = 5                # frames between two key frames
JUMP = 2.5                  # metres between consecutive frames that start a new drive
CAMERA = "CAM_FRONT"
RADAR = "RADAR_FRONT"
CATEGORY = {"Car": "vehicle.car", "truck": "vehicle.truck", "Pedestrian": "human.pedestrian.adult",
            "Cyclist": "vehicle.bicycle"}


def _calibration(path):
    rows = dict(line.split(":", 1) for line in Path(path).read_text().splitlines() if ":" in line)
    K = np.array(rows["P2"].split(), float).reshape(3, 4)[:, :3]
    T = np.vstack([np.array(rows["Tr_velo_to_cam"].split(), float).reshape(3, 4), [0, 0, 0, 1]])
    return K, T


def _camera_pose(path):
    for line in Path(path).read_text().splitlines():
        value = json.loads(line) if line.strip() else {}
        if "odomToCamera" in value:
            return np.array(value["odomToCamera"]).reshape(4, 4)
    return None


def drives(root):
    """[(name, [frame number], [camera pose])] of all recordings."""
    out, last = [], None
    for f in sorted(Path(root, "lidar/training/pose").glob("*.json")):
        n, pose = int(f.stem), _camera_pose(f)
        if pose is None:
            last = None
            continue
        if last is None or n != last[0] + 1 or np.hypot(*(pose - last[1])[:2, 3]) > JUMP:
            out.append((f"vod_{n:05d}", [], []))
        out[-1][1].append(n)
        out[-1][2].append(pose)
        last = n, pose
    return out


def _vehicle(pose):
    """Upright frame below the camera: x forward, z up, origin on the road."""
    x = np.array([pose[0, 2], pose[1, 2], 0.])
    x /= np.linalg.norm(x)
    R = np.c_[x, np.cross([0., 0., 1.], x), [0., 0., 1.]]
    return R, np.array([pose[0, 3], pose[1, 3], 0.])


def _scan(file, time, world, vehicle, K=None, dt=0.):
    R, t = vehicle
    return Scan(file, time, Pose(R, t, R.T @ world[:3, :3], R.T @ (world[:3, 3] - t)), K, dt)


def build_index(cfg, scene_names):
    frames, names = [], set(scene_names)
    for name, numbers, poses in drives(cfg.root):
        if name not in names:
            continue
        time = [round(n * 1e6 / RATE) for n in numbers]
        vehicle, radar_world, K = [_vehicle(p) for p in poses], [], None
        for n, p in zip(numbers, poses):
            K, T = _calibration(Path(cfg.root, f"radar/training/calib/{n:05d}.txt"))
            radar_world.append(p @ T)
        file = [f"radar/training/velodyne/{n:05d}.bin" for n in numbers]
        reach = int(cfg.sweep_window * RATE)
        for i in range(0, len(numbers), KEY_STEP):
            a, b = max(0, i - KEY_STEP), min(len(numbers) - 1, i + KEY_STEP)
            velocity = (vehicle[b][1] - vehicle[a][1]) / max((time[b] - time[a]) / 1e6, .1)
            camera = _scan(f"lidar/training/image_2/{numbers[i]:05d}.jpg", time[i], poses[i], vehicle[i], K)
            radar = _scan(file[i], time[i], radar_world[i], vehicle[i])
            radar.sweeps = [_scan(file[j], time[j], radar_world[j], vehicle[j], dt=(j - i) / RATE)
                            for j in range(max(0, i - reach), min(len(numbers), i + reach + 1))]
            frames.append(Frame(f"{numbers[i]:08x}", name, time[i], camera, velocity, {CAMERA: camera}, {RADAR: radar}, {}))
    return frames


def read_scan(cfg, scan):
    """World x, y, z, speed over ground along the ray, strength; the point is moved to the key frame."""
    a = np.fromfile(cfg.path(scan.file), np.float32).reshape(-1, 7).astype(float)
    p, pose, speed = a[:, :3], scan.pose, a[:, 5]
    ray = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-3) @ pose.R.T
    return np.c_[p @ pose.R.T + pose.origin + ray * (speed * -scan.dt)[:, None], speed, a[:, 3]]


def load_annotations(cfg, frames):
    """{frame token: [annotation]}. Frames without a label file are absent."""
    out = {}
    for f in frames:
        file = Path(cfg.root, f"lidar/training/label_2/{int(f.token, 16):05d}.txt")
        if not file.exists():
            continue
        _, T = _calibration(Path(cfg.root, f"lidar/training/calib/{file.name}"))
        pose, rows = f.reference.pose, []
        for line in file.read_text().splitlines():
            v = line.split()
            if v[0] not in CATEGORY:
                continue
            h, w, l, x, y, z, turn = map(float, v[8:15])
            # the rotation is given about the vertical axis of the LiDAR, the position in the camera frame
            angle = -(turn + np.pi / 2)
            R = pose.R @ T[:3, :3] @ np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
            bottom = pose.R @ np.array([x, y, z]) + pose.origin
            rows.append(dict(instance=v[1], category=CATEGORY[v[0]], center=bottom + R[:, 2] * h / 2, size=(l, w, h), R=R,
                             visibility=4 - int(float(v[2])), lidar_points=1, box=np.array(v[4:8], float)))
        out[f.token] = rows
    return out
