"""Index of the key frames of a set of scenes, from the JSON tables of the data sets.

MAN TruckScenes and nuScenes use the same table format. ``build_index`` reads calibration, poses
and file names only. ``load_annotations`` is separate and is called for evaluation only.
"""
import collections
import json
import os
from pathlib import Path

import numpy as np

from ..geometry import rotation
from ..types import Frame, Pose, Scan
from . import vod
from .annotations import join_trailers, visibility_level


def _table(cfg, name):
    with open(Path(cfg.root) / cfg.tables / f"{name}.json") as f:
        return json.load(f)


def _channel(record):
    return record["filename"].split("/")[1]


def _scenes(cfg, names):
    scenes = {s["token"]: s for s in _table(cfg, "scene")}
    missing = set(names) - {s["name"] for s in scenes.values()}
    if missing:
        raise ValueError(f"{len(missing)} scenes of the split are not in {cfg.tables}, e.g. {sorted(missing)[0]}")
    samples = {s["token"]: s for s in _table(cfg, "sample") if scenes[s["scene_token"]]["name"] in names}
    return scenes, samples


def build_index(cfg, scene_names):
    """List of frames: scenes in the order of the tables, frames of a scene in the order of time."""
    if cfg.dataset == "vod":
        return vod.build_index(cfg, scene_names)
    names = set(scene_names)
    scenes, samples = _scenes(cfg, names)
    records = [d for d in _table(cfg, "sample_data") if d["sample_token"] in samples or cfg.dataset == "truckscenes"]
    if cfg.dataset == "nuscenes":
        records = [d for d in records if d["is_key_frame"] or "RADAR" in _channel(d)]
        records = [d for d in records if os.path.exists(cfg.path(d["filename"]))]
    keys = collections.defaultdict(dict)
    for d in records:
        if d["is_key_frame"] and d["sample_token"] in samples:
            keys[d["sample_token"]][_channel(d)] = d
    if cfg.dataset == "nuscenes":     # complete frames only
        keys = {k: s for k, s in keys.items()
                if sum(c.startswith("CAM") for c in s) == 6 and sum(c.startswith("RADAR") for c in s) == 5}
    sweeps = _nuscenes_sweeps(cfg, records, samples, keys) if cfg.dataset == "nuscenes" else \
        _truckscenes_sweeps(cfg, records, keys)
    del records

    needed = {d["ego_pose_token"] for s in keys.values() for d in s.values()}
    needed |= {d["ego_pose_token"] for v in sweeps.values() for d, _ in v}
    ego = {e["token"]: e for e in _table(cfg, "ego_pose") if e["token"] in needed}
    calib = {c["token"]: c for c in _table(cfg, "calibrated_sensor")}

    def scan(d, dt=0.0, mount=None):
        e, c = ego[d["ego_pose_token"]], calib[(mount or d)["calibrated_sensor_token"]]
        pose = Pose(rotation(e["rotation"]), np.array(e["translation"]), rotation(c["rotation"]), np.array(c["translation"]))
        K = np.array(c["camera_intrinsic"]) if len(c.get("camera_intrinsic") or []) else None
        return Scan(d["filename"], e["timestamp"], pose, K, dt)

    by_scene = collections.defaultdict(list)
    # the order decides the order of the training examples, and thus the exact numbers
    for token in (keys if cfg.dataset == "nuscenes" else samples):
        if token in keys:
            by_scene[samples[token]["scene_token"]].append(token)
    frames = []
    for scene, tokens in by_scene.items():
        tokens.sort(key=lambda k: samples[k]["timestamp"])
        way = [ego[keys[k][cfg.reference_camera]["ego_pose_token"]] for k in tokens]
        for i, k in enumerate(tokens):
            a, b = way[max(0, i - 1)], way[min(len(tokens) - 1, i + 1)]
            seconds = max((b["timestamp"] - a["timestamp"]) / 1e6, 0.1)
            velocity = (np.array(b["translation"]) - np.array(a["translation"])) / seconds
            groups = {"CAM": {}, "RADAR": {}, "LIDAR": {}}
            for channel, d in keys[k].items():
                kind = next(g for g in groups if channel.startswith(g))
                groups[kind][channel] = scan(d)
                groups[kind][channel].sweeps = [scan(o, dt, d) if cfg.dataset == "truckscenes" else scan(o, dt)
                                                for o, dt in sweeps.get(d["token"], [])]
            frames.append(Frame(k, scenes[scene]["name"], way[i]["timestamp"], groups["CAM"][cfg.reference_camera],
                                velocity, groups["CAM"], groups["RADAR"], groups["LIDAR"]))
    return frames


def _truckscenes_sweeps(cfg, records, keys):
    """The ``cfg.sweeps`` neighbours before and after every radar key frame."""
    radar = {d["token"]: d for d in records if "RADAR" in d["filename"]}
    out = {}
    for sensors in keys.values():
        for channel, d in sensors.items():
            if not channel.startswith("RADAR"):
                continue
            out[d["token"]] = near = []
            for direction in ("prev", "next"):
                other = d
                for _ in range(cfg.sweeps):
                    other = radar.get(other[direction]) if other[direction] else None
                    if other is None:
                        break
                    dt = (other["timestamp"] - d["timestamp"]) / 1e6
                    if abs(dt) < 0.6:
                        near.append((other, dt))
    return out


def _nuscenes_sweeps(cfg, records, samples, keys):
    """All sweeps of the same radar within ``cfg.sweep_window`` seconds, the key frame included."""
    series = collections.defaultdict(list)
    for d in records:
        if _channel(d).startswith("RADAR"):
            series[samples[d["sample_token"]]["scene_token"], _channel(d)].append(d)
    for v in series.values():
        v.sort(key=lambda d: d["timestamp"])
    out = {}
    for token, sensors in keys.items():
        for channel, d in sensors.items():
            if channel.startswith("RADAR"):
                all_ = series[samples[token]["scene_token"], channel]
                out[d["token"]] = [(o, (o["timestamp"] - d["timestamp"]) / 1e6) for o in all_
                                   if abs(o["timestamp"] - d["timestamp"]) < cfg.sweep_window * 1e6]
    return out


def frames_to_label(cfg, frames):
    """Tokens of the frames that receive labels: every ``label_stride``-th key frame of a scene."""
    by_scene = collections.defaultdict(list)
    for f in frames:
        by_scene[f.scene].append(f.token)
    return {k for v in by_scene.values() for k in v[cfg.label_offset::cfg.label_stride]}


def left_hand_scenes(cfg, scene_names):
    """Scenes recorded where traffic drives on the left (nuScenes: Singapore)."""
    if cfg.dataset != "nuscenes":
        return set()
    names, place = set(scene_names), {r["token"]: r["location"] for r in _table(cfg, "log")}
    return {s["name"] for s in _table(cfg, "scene")
            if s["name"] in names and place[s["log_token"]].startswith("singapore")}


def load_annotations(cfg, scene_names):
    """Human 3D boxes, for scoring only: {frame token: [annotation]}; tractor and trailer are joined."""
    if cfg.dataset == "vod":
        return vod.load_annotations(cfg, vod.build_index(cfg, scene_names))
    _, samples = _scenes(cfg, set(scene_names))
    category = {c["token"]: c["name"] for c in _table(cfg, "category")}
    instance = {i["token"]: category[i["category_token"]] for i in _table(cfg, "instance")}
    level = visibility_level(_table(cfg, "visibility"))
    out = collections.defaultdict(list)
    for a in _table(cfg, "sample_annotation"):
        if a["sample_token"] in samples:
            w, l, h = a["size"]
            out[a["sample_token"]].append(dict(
                instance=a["instance_token"], category=instance[a["instance_token"]], center=np.array(a["translation"]),
                size=(l, w, h), R=rotation(a["rotation"]), visibility=level[a["visibility_token"]],
                lidar_points=a["num_lidar_pts"]))
    return {k: join_trailers(v) for k, v in out.items()}


def drives(cfg):
    """{scene name: recording drive}. TruckScenes names its scenes by drive and number."""
    if cfg.dataset == "vod":
        return {name: name for name, _, _ in vod.drives(cfg.root)}
    if cfg.dataset == "truckscenes":
        return {s["name"]: s["name"].rsplit("-", 1)[0] for s in _table(cfg, "scene")}
    logs = {g["token"]: g["logfile"] for g in _table(cfg, "log")}
    return {s["name"]: logs[s["log_token"]] for s in _table(cfg, "scene")}
