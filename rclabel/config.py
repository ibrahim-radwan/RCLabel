"""Settings of one data set, read from a YAML file."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class DetectorPass:
    size: int
    confidence: float
    batch: int
    merge: bool


@dataclass
class Config:
    dataset: str                        # "truckscenes" or "nuscenes"
    root: str                           # folder of the data set
    tables: str                         # folder of the JSON tables, relative to root
    image_size: tuple
    reference_camera: str
    first_pass: DetectorPass
    second_pass_size: int
    sweeps: int                         # neighbouring sweeps per side (TruckScenes)
    sweep_window: float                 # seconds before and after the key frame (nuScenes)
    long_truck_share: float             # learned without labels on the development scenes
    label_stride: int = 4               # labels for every n-th key frame
    label_offset: int = 2
    seed: int = 0
    baselines: dict = field(default_factory=dict)
    video_baselines: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path, root: Optional[str] = None):
        values = yaml.safe_load(Path(path).read_text())
        values["first_pass"] = DetectorPass(**values["first_pass"])
        values["image_size"] = tuple(values["image_size"])
        if root:
            values["root"] = root
        cfg = cls(**values)
        cfg.root = str(Path(cfg.root).expanduser())
        return cfg

    def path(self, name):
        return str(Path(self.root) / name)
