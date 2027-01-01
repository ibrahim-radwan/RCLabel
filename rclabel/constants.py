"""Quantities that are the same for all data sets (Table "Fixed constants", Table II of the paper)."""
import math

import numpy as np

CLASSES = ("Car", "Truck", "Pedestrian", "Cyclist")
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}

#: typical size (length, width, height) in metres
TYPICAL_SIZE = {
    "Car": (4.4, 1.85, 1.55),
    "Truck": (8.0, 2.5, 3.2),
    "Pedestrian": (0.6, 0.6, 1.7),
    "Cyclist": (1.8, 0.7, 1.7),
}
#: articulated truck (tractor with trailer)
LONG_TRUCK = (16.5, 2.55, 4.0)

#: distance from the reflecting surface to the centre of the object, in metres
SURFACE_TO_CENTER = {"Car": 1.6, "Truck": 3.0, "Pedestrian": 0.2, "Cyclist": 0.6}
HALF = np.array([SURFACE_TO_CENTER[c] for c in CLASSES])

MAX_CLUSTERS = 20        # K: radar clusters per detection
NUM_FEATURES = 8         # measurements per cluster

ACCEPT_PROBABILITY = 0.5       # smallest association probability of an accepted cluster
MAX_CAMERA_DEVIATION = 4.0     # largest deviation from the camera distance, in units of sigma_c
MAX_DEVIATION_PEDESTRIAN = 2.0
RANGE_SIGMA_PEDESTRIAN = 0.8   # uncertainty of a cluster as the range of a pedestrian (metres)
CARRY_SECONDS = 0.6            # an accepted cluster supports the track for this time
CARRY_UNCERTAINTY = 4.0        # ... if the camera uncertainty is larger than this (metres)
MAX_LINK_SECONDS = 1.6         # longest gap inside a track
MIN_SCORE = 0.2                # smallest 2D score used by the method
EVAL_SCORE = 0.3               # smallest 2D score that is evaluated

LOG_LONG = [math.log(v) for v in LONG_TRUCK]
