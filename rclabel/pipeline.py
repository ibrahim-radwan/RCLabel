"""The steps of RCLabel. Every step stores its result in the run folder and is skipped if it exists."""
import copy
import json
import pickle
import time
from pathlib import Path

import numpy as np

from . import camera_distance, clusters, labels, temporal
from .association import at_limit
from .completion import complete_boxes
from .data.index import build_index, frames_to_label, left_hand_scenes
from .refit import refit


class Run:
    """One set of scenes in one folder."""

    def __init__(self, cfg, scenes, folder, extra=None, fallback=None):
        self.cfg, self.scenes, self.folder = cfg, list(scenes), Path(folder)
        self.extra_folder = Path(extra) if extra else None
        self.fallback_folder = Path(fallback) if fallback else None
        self.folder.mkdir(parents=True, exist_ok=True)
        self._memory = {}

    def step(self, name, compute):
        """Result of a step, from memory, from its file, or computed now."""
        if name in self._memory:
            return self._memory[name]
        file = self.folder / f"{name}.pkl"
        if file.exists():
            with open(file, "rb") as f:
                value = pickle.load(f)
        else:
            start = time.time()
            value = compute()
            part = file.with_suffix(".part")
            with open(part, "wb") as f:
                pickle.dump(value, f, protocol=4)
            part.replace(file)
            print(f"{name}: {time.time() - start:.0f} s", flush=True)
        self._memory[name] = value
        return value

    # ---- input and perception --------------------------------------------------------------------
    @property
    def frames(self):
        return self.step("frames", lambda: build_index(self.cfg, self.scenes))

    def image_files(self, labeled_only):
        """[(frame, camera, path)] of all key frames, or of the frames that receive labels."""
        chosen = frames_to_label(self.cfg, self.frames) if labeled_only else None
        return [(f.token, c, self.cfg.path(s.file)) for f in self.frames if chosen is None or f.token in chosen
                for c, s in f.cameras.items()]

    @property
    def boxes(self):
        from .perception.detection2d import detect
        return self.step("boxes", lambda: detect(self.cfg, self.image_files(False), self.cfg.weights["yolo"]))

    @property
    def _clusters(self):
        return self.step("clusters", lambda: clusters.extract(self.cfg, self.frames, self.boxes))

    @property
    def detections(self):
        return self._clusters[0]

    @property
    def cloud(self):
        return self._clusters[1]

    @property
    def short(self):
        """Clusters and points of fewer radar sweeps, used by some of the compared methods."""
        return self.step("clusters_short", lambda: clusters.extract(self.cfg, self.frames, self.boxes, True))

    @property
    def depth(self):
        from .perception.depth import estimate

        def compute():
            paths = {(k, c): p for k, c, p in self.image_files(True)}
            return estimate(self.detections, paths, self.cfg.weights["unidepth"], self.cfg.weights["sam"])
        return self.step("depth", compute)

    # ---- association -----------------------------------------------------------------------------
    @property
    def extra(self):
        """Detections of other unlabeled recordings that help to train the association network."""
        return self._further(self.extra_folder)

    def _further(self, folder):
        if folder is None:
            return []
        with open(folder / "clusters.pkl", "rb") as f:
            found = pickle.load(f)[0]
        own = set(self.scenes)
        return [d for d in found if d.score >= .3 and not any(d.truncated) and d.height_px >= 15 and d.scene not in own]

    @property
    def association(self):
        """(camera distance, probability, track, reliability) after the refinement of the camera distance.

        If the learned camera reliability of a class stops at a limit, the learning is repeated together
        with the unlabeled recordings of the fallback folder.
        """
        def compute():
            result = learn(self.extra)
            failed = at_limit(result[3])
            if failed and self.fallback_folder is not None:
                print(f"camera reliability at a limit ({', '.join(failed)}): learning again with {self.fallback_folder}")
                result = learn(self.extra + self._further(self.fallback_folder))
                failed = at_limit(result[3])
            if failed:
                print(f"warning: camera reliability at a limit ({', '.join(failed)}); add unlabeled recordings with --fallback")
            return result

        def learn(extra):
            values = camera_distance.estimates(self.detections, self.depth)
            camera = camera_distance.fuse(values)
            probability = temporal.associate(self.detections, camera, extra, self.cfg.seed)[0]
            camera = camera_distance.refine(self.detections, values, camera, probability)
            return (camera, *temporal.associate(self.detections, camera, extra, self.cfg.seed))
        return self.step("association", compute)

    # ---- boxes and labels ------------------------------------------------------------------------
    @property
    def fits(self):
        """Box fits without and with the motion term."""
        def compute(use_motion):
            camera, probability, track, reliability = self.association
            return complete_boxes(self.detections, camera, probability, track, reliability, use_motion)
        return [self.step("fit_motion", lambda: compute(True)), self.step("fit_static", lambda: compute(False))]

    @property
    def heading(self):
        from .orientation import orient
        paths = {(k, c): p for k, c, p in self.image_files(True)}
        return self.step("heading", lambda: orient(self.fits[0], self.detections, self.cloud, paths,
                                                   self.cfg.weights["orientation"],
                                                   left_hand_scenes(self.cfg, self.scenes)))

    @property
    def labels(self):
        """{index of the detection: Label}, the output of the method."""
        def compute():
            out = labels.Labeler(self.detections, self.cloud, *self.association, self.fits,
                                 self.cfg.long_truck_share).run()
            heading = self.heading
            for j, i in enumerate(self.fits[0].rows):
                if i in out:
                    out[i].yaw = float(heading[j])
            labels.correct_height(self.detections, out, self.fits[0].index())
            return out
        return self.step("labels", compute)

    # ---- comparison ------------------------------------------------------------------------------
    @property
    def baselines(self):
        from .baselines import run
        return self.step("baselines", lambda: run(self.cfg, self.detections, self.depth, self.cloud, self.short))

    @property
    def video_depth(self):
        """Depth and masks in all key frames; the images that receive labels keep their values."""
        from .perception.depth import estimate

        def compute():
            done = {(k, c) for k, c, _ in self.image_files(True)}
            paths = {(k, c): p for k, c, p in self.image_files(False) if (k, c) not in done}
            return estimate(self.detections, paths, self.cfg.weights["unidepth"], self.cfg.weights["sam"])
        return {**self.step("video_depth", compute), **self.depth}

    def video_baselines(self, tracker, weights):
        """MonoSOWA and PLOT. ``tracker``: folder of the AllTracker repository."""
        from .baselines import run_video
        from .video_baselines import links

        def compute():
            depth, paths = self.video_depth, {(k, c): p for k, c, p in self.image_files(False)}
            linked = self.step("links", lambda: links(self.detections, depth, paths, tracker, weights))
            return run_video(self.cfg, self.detections, self.depth, depth, linked)
        return self.step("video_baselines", compute)

    def export(self, file):
        """Writes the labels as JSON, one entry per object and camera image.

        Boxes whose distance was changed after the track fit are fitted again here; the tables of the paper
        do not contain this step.
        """
        track, probability = self.association[2], self.association[1]
        rows, out = [], copy.deepcopy(self.labels)
        refit(self.detections, out, self.fits[0], self.cfg.image_size)
        for i, v in out.items():
            d = self.detections[i]
            rows.append(dict(
                scene=d.scene, sample_token=d.token, camera=d.camera, track=int(track[i]), category=d.label,
                score=round(d.score, 4), association=round(float(probability[i][:-1].max()), 4),
                source="radar" if v.radar else "camera",
                translation=[round(float(x), 3) for x in (*v.center, v.bottom + v.height / 2)],
                size=[round(float(x), 3) for x in (*v.size, v.height)],
                yaw=round(float(np.arctan2(np.sin(v.yaw), np.cos(v.yaw))), 4)))
        Path(file).write_text(json.dumps(dict(frame="world", size_order="length, width, height", labels=rows)))
        return len(rows)
