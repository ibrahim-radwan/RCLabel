"""Radar files of MAN TruckScenes and nuScenes -> points (world x, y, z, speed over ground, strength)."""
import numpy as np

from . import vod

_TYPES = {("F", 4): "<f4", ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4",
          ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4"}


def read_truckscenes(path):
    """(n, 7): x, y, z, relative velocity vx, vy, vz, radar cross section."""
    raw = open(path, "rb").read()
    start = raw.index(b"DATA binary\n") + 12
    return np.frombuffer(raw[start:], np.float32).reshape(-1, 7)


def read_nuscenes(path):
    """Structured array with the filters of the official nuScenes development kit."""
    raw = open(path, "rb").read()
    start = raw.index(b"DATA binary\n") + 12
    header = dict(line.split(" ", 1) for line in raw[:start].decode().splitlines() if " " in line and line[0] != "#")
    dtype = np.dtype([(n, _TYPES[t, int(s)]) for n, s, t in
                      zip(header["FIELDS"].split(), header["SIZE"].split(), header["TYPE"].split())])
    a = np.frombuffer(raw[start:], dtype, int(header["POINTS"]))
    return a[(a["invalid_state"] == 0) & (a["dyn_prop"] < 7) & (a["dyn_prop"] >= 0) & (a["ambig_state"] == 3)]


def _directions(xyz):
    return xyz / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-3)


def _truckscenes_scan(cfg, scan, velocity):
    p = read_truckscenes(cfg.path(scan.file))
    pose, d = scan.pose, _directions(p[:, :3])
    # the sensor measures the speed relative to the vehicle: add the motion of the vehicle
    speed = (p[:, 3:6] * d).sum(1) + d @ ((velocity @ pose.vehicle_R) @ pose.mount_R)
    world = (p[:, :3] @ pose.mount_R.T + pose.mount_t) @ pose.vehicle_R.T + pose.vehicle_t
    if scan.dt:   # move the point to the time of the key frame with its own radial speed
        shift = np.where(abs(speed) > 0.5, speed, 0.0) * scan.dt
        world = world - (d @ pose.mount_R.T @ pose.vehicle_R.T) * shift[:, None]
    return np.c_[world, speed, p[:, 6]]


def _nuscenes_scan(cfg, scan):
    a = read_nuscenes(cfg.path(scan.file))
    if not len(a):
        return np.zeros((0, 5))
    pose = scan.pose
    p = np.c_[a["x"], a["y"], a["z"]].astype(float)
    d = _directions(p)
    speed = a["vx_comp"] * d[:, 0] + a["vy_comp"] * d[:, 1]
    world = (p @ pose.mount_R.T + pose.mount_t) @ pose.vehicle_R.T + pose.vehicle_t
    ray = d @ pose.mount_R.T @ pose.vehicle_R.T
    return np.c_[world + ray * (speed * -scan.dt)[:, None], speed, a["rcs"]]


def frame_points(cfg, frame, short=False):
    """All radar points of a frame. ``short``: the smaller input that some compared methods prefer, a
    single sweep on MAN TruckScenes, and the current and up to five earlier sweeps on nuScenes."""
    parts = []
    for scan in frame.radars.values():
        if cfg.dataset in ("nuscenes", "vod"):
            scans = [s for s in scan.sweeps if s.dt <= 0][-6:] if short else scan.sweeps
        else:
            near = sorted(scan.sweeps, key=lambda s: abs(s.dt))[:2 * cfg.sweeps]
            scans = [scan] + ([] if short else near)
        for s in scans:
            try:
                parts.append(vod.read_scan(cfg, s) if cfg.dataset == "vod" else _nuscenes_scan(cfg, s) if cfg.dataset == "nuscenes"
                             else _truckscenes_scan(cfg, s, frame.velocity))
            except FileNotFoundError:
                continue
    points = np.concatenate(parts) if parts else np.zeros((0, 5))
    return points[np.isfinite(points).all(1)]
