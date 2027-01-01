"""The learning is repeated with further recordings only if it stopped at a limit."""
import numpy as np
import pytest

from rclabel import temporal
from rclabel.association import CLASSES, Reliability, at_limit
from rclabel.pipeline import Run


def reliability(**first):
    return [Reliability(**first)] + [Reliability() for _ in CLASSES[1:]]


@pytest.mark.parametrize("values, failed", [({}, False), ({"share": .3}, True), ({"shift": -.1}, True), ({"shift": .1}, True),
                                            ({"sigma": .3}, True), ({"sigma": .03, "share": .95, "shift": .09}, False)])
def test_limits(values, failed):
    assert at_limit(reliability(**values)) == ([CLASSES[0]] if failed else [])


@pytest.mark.parametrize("fails, fallback, sizes", [(False, True, [0]), (True, True, [0, 3]), (True, False, [0])])
def test_fallback(run, monkeypatch, tmp_path, fails, fallback, sizes):
    seen = []

    def associate(detections, camera, extra=(), seed=0):
        if not seen or seen[-1] != len(extra):
            seen.append(len(extra))
        bad = fails and not extra
        return np.zeros((len(detections), 21)), None, reliability(**({"sigma": .3} if bad else {}))
    monkeypatch.setattr(temporal, "associate", associate)
    monkeypatch.setattr("rclabel.camera_distance.refine", lambda detections, values, camera, probability: camera)
    other = Run(run.cfg, run.scenes, tmp_path, fallback="other" if fallback else None)
    other._memory.update(clusters=run._clusters, depth=run.depth)
    monkeypatch.setattr(other, "_further", lambda folder: [None] * 3 if folder else [])
    result = other.association
    assert seen == sizes and bool(at_limit(result[3])) == (fails and not fallback)
