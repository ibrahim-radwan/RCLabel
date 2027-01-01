import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]


@pytest.fixture(scope="session")
def run(tmp_path_factory):
    """A run on the simulated data; perception and orientation network are replaced."""
    from rclabel.orientation import headings
    from rclabel.pipeline import Run
    from synthetic import create
    folder = tmp_path_factory.mktemp("rclabel")
    cfg, scenes, boxes, depth = create(folder / "data")
    r = Run(cfg, scenes, folder / "run")
    r.step("boxes", lambda: boxes)
    r.step("depth", lambda: depth(r.detections))
    r.step("heading", lambda: headings(r.fits[0], r.detections, r.cloud)[0])
    return r
