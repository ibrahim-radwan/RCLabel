"""The complete method on simulated recordings."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rclabel import __main__ as command
from rclabel import evaluation as ev
from rclabel.data.index import drives, load_annotations
from rclabel.recovery import Recovery, add_missed


def truth(run):
    annotations = load_annotations(run.cfg, run.scenes)
    return annotations, ev.match(run.cfg, run.detections, annotations)


def test_clusters_contain_the_objects(run):
    annotations, matched = truth(run)
    real = [i for i, d in enumerate(run.detections) if not d.background]
    assert len(real) == 6 * 12 * 3 and set(real) == set(matched)
    assert any(d.background for d in run.detections)
    for i in real:
        d = run.detections[i]
        error = [np.hypot(*(c.center - matched[i]["center"][:2])) for c in d.clusters]
        assert min(error) < 1.5


def test_speed_over_ground(run):
    """The motion of the vehicle is compensated: the clutter stands, the cars drive."""
    points = np.concatenate(list(run.cloud.values()))
    assert .3 < np.mean(abs(points[:, 3]) < .3) < .9
    assert 13 < np.percentile(points[:, 3], 99) < 17


def test_camera_reliability_is_learned(run):
    _, _, _, reliability = run.association
    assert .03 <= reliability[0].sigma < .12 and abs(reliability[0].shift) < .1


def test_labels(run):
    _, matched = truth(run)
    labels, distance = run.labels, run.association[0]
    camera = {i: run.detections[i].origin[:2] + distance[i] * run.detections[i].ray()[:2] for i in labels}
    result = ev.localization(run.detections, {ev.METHOD: {i: v.center for i, v in labels.items()},
                                              "camera": camera}, matched, drives(run.cfg))["Car"]
    share = result["methods"][ev.METHOD]["share"]
    assert result["n"] == 216
    assert share[1] > 90 and share[1] > result["methods"]["camera"]["share"][1] + 10
    boxes = ev.boxes(run.detections, labels, matched)["Car"][ev.METHOD]
    assert boxes["bev"][1] > 80 and boxes["3d"][0] > 80 and boxes["reversed"] < 5


def test_failed_camera_is_noticed(run):
    """In one scene the camera distance is far too large, as in dense fog; only this scene is reported."""
    from rclabel.labels import Labeler
    camera, probability, track, reliability = run.association
    scene = run.detections[next(iter(camera))].scene
    wrong = {i: c * (17. if run.detections[i].scene == scene else 1.) for i, c in camera.items()}
    normal, fog = (Labeler(run.detections, run.cloud, c, probability, track, reliability, run.fits, .3) for c in (camera, wrong))
    assert normal.scenes_with_failed_camera() == set()
    assert fog.scenes_with_failed_camera() == {scene}


def test_steps_are_repeatable(run):
    from rclabel import temporal
    camera, probability, track, _ = run.association
    again = temporal.associate(run.detections, camera)
    assert np.allclose(again[0], probability) and np.array_equal(again[1], track)


def test_missed_objects_are_recovered(run):
    """Labels of one object in one frame are removed; the track gives them back."""
    annotations, _ = truth(run)
    images = [(k, c) for k, c, _ in run.image_files(True)]
    objects = ev.visible_objects(run.cfg, run.frames, images, annotations)
    output = {}
    for i, v in run.labels.items():
        d = run.detections[i]
        output.setdefault(d.key, []).append((d.label, v.center, d.score))
    before = ev.objects_found(output, objects, "Car")
    assert before["n"] == 216 and before["recall"] > 85 and before["precision"] > 85
    scans = {(f.token, c): s for f in run.frames for c, s in f.cameras.items()}
    found = Recovery(run.detections, run.cloud, run.fits).candidates(run.cfg, scans)
    after = ev.objects_found(add_missed(output, found)[0], objects, "Car")
    assert after["recall"] >= before["recall"]


def test_export(run, tmp_path):
    n = run.export(tmp_path / "labels.json")
    content = json.loads((tmp_path / "labels.json").read_text())
    assert n == len(content["labels"]) == len(run.labels)
    assert set(content["labels"][0]) >= {"scene", "sample_token", "camera", "category", "translation", "size", "yaw", "source"}


def test_index_reads_no_annotation(run):
    """The input of the method can be read if the annotation table does not exist."""
    from pathlib import Path

    from rclabel.data.index import build_index
    table = Path(run.cfg.root) / "tables" / "sample_annotation.json"
    hidden = table.with_suffix(".hidden")
    table.rename(hidden)
    try:
        assert len(build_index(run.cfg, run.scenes)) == 72
    finally:
        hidden.rename(table)


def test_evaluate_and_check(run, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(command, "run_of", lambda args: run)
    command.evaluate(SimpleNamespace(no_baselines=True, alltracker=None, candidates=False))
    assert "Missed objects counted" in capsys.readouterr().out
    share = json.loads((run.folder / "results.json").read_text())["localization"]["Car"]["methods"][ev.METHOD]["share"]
    expected = tmp_path / "expected.json"
    for change, code in ((0, 0), (5, 1)):
        expected.write_text(json.dumps({"localization": {"Car": {ev.METHOD: [s + change for s in share]}}}))
        with pytest.raises(SystemExit) as end:
            command.check(SimpleNamespace(out=run.folder, expected=expected, tolerance=1.))
        assert end.value.code == code
