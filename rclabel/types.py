"""Records that are passed between the steps.

None of the records of the method holds a 3D annotation. Annotations are read only by
``rclabel.evaluation`` and by the human reference of ``rclabel.detector``.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Pose:
    """Pose of a sensor at one moment (sensor -> vehicle -> world)."""
    vehicle_R: np.ndarray
    vehicle_t: np.ndarray
    mount_R: np.ndarray
    mount_t: np.ndarray

    @property
    def R(self):
        return self.vehicle_R @ self.mount_R

    @property
    def origin(self):
        return self.vehicle_R @ self.mount_t + self.vehicle_t


@dataclass
class Scan:
    """One file of one sensor. ``dt``: seconds relative to the key frame."""
    file: str
    time: int
    pose: Pose
    K: Optional[np.ndarray] = None
    dt: float = 0.0
    sweeps: List["Scan"] = field(default_factory=list)


@dataclass
class Frame:
    """All sensors of one key frame."""
    token: str
    scene: str
    time: int
    reference: Scan                 # camera whose vehicle pose defines the frame
    velocity: np.ndarray            # velocity of the vehicle, world axes
    cameras: Dict[str, Scan]
    radars: Dict[str, Scan]
    lidars: Dict[str, Scan]


@dataclass
class Cluster:
    """Radar points of similar range inside the search region of a 2D box."""
    features: np.ndarray            # the eight measurements, see clusters.py
    range: float                    # horizontal distance of the reflecting surface
    speed: float                    # speed over ground along the viewing ray
    center: np.ndarray              # implied object centre (world x, y)
    points: np.ndarray              # (n, 5): world x, y, z, speed over ground, strength


@dataclass
class Detection:
    """A 2D box with its radar clusters. ``background``: the box was moved to an empty place."""
    scene: str
    token: str
    camera: str
    index: int
    label: str
    score: float
    box: np.ndarray                 # x0, y0, x1, y1 in pixels
    time: int                       # microseconds
    viewpoint: np.ndarray           # camera position (x, y) in the plane of the vehicle
    truncated: Tuple[bool, bool, bool, bool]   # box touches the left, upper, right, lower border
    clusters: List[Cluster]
    background: bool = False
    K: Optional[np.ndarray] = None
    R: Optional[np.ndarray] = None
    origin: Optional[np.ndarray] = None
    forward: Optional[np.ndarray] = None       # driving direction of the recording vehicle
    road_point: Optional[np.ndarray] = None    # point of the ground plane relative to the camera
    road_normal: Optional[np.ndarray] = None

    @property
    def key(self):
        return self.token, self.camera

    @property
    def height_px(self):
        return self.box[3] - self.box[1]

    def ray(self):
        from .geometry import viewing_ray
        return viewing_ray(self.box, self.K, self.R)


@dataclass
class Label:
    """Output of RCLabel for one 2D detection."""
    center: np.ndarray              # world x, y
    size: Tuple[float, float]       # length, width
    yaw: float
    radar: bool                     # position based on an accepted radar cluster
    bottom: float = np.nan          # height of the lower side, world
    height: float = np.nan
