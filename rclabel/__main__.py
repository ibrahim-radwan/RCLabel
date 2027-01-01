"""Command line: ``python -m rclabel <command> --config ... --split ... --out ...``."""
import argparse
import json
import sys
from pathlib import Path

from .config import Config
from .pipeline import Run

TITLES = {"RCLabel": "RCLabel", "rodnet": "RODNet teacher", "association_net": "AssociationNet",
          "centerfusion": "CenterFusion", "caal": "4D-CAAL", "caal_camera": "4D-CAAL + camera", "fgr": "FGR (radar)",
          "ovm3d": "OVM3D-Det", "lidar_free": "LiDAR-free", "camera": "Camera only", "nearest": "Nearest cluster",
          "ground": "Ground contact", "monosowa": "MonoSOWA labels", "plot": "PLOT labels", "polynomial": "Polynomial depth fit",
          "candidates": "RCLabel + candidates"}


def run_of(args):
    cfg = Config.load(args.config, args.root)
    scenes = [s for s in Path(args.split).read_text().split() if s]
    if args.limit:
        scenes = scenes[:args.limit]
    return Run(cfg, scenes, args.out, args.extra, args.fallback)


def truth_of(run):
    from .data.index import load_annotations
    from .evaluation import match
    return run.step("annotations", lambda: (lambda a: (a, match(run.cfg, run.detections, a)))(
        load_annotations(run.cfg, run.scenes)))


def label(args):
    run = run_of(args)
    count = run.export(run.folder / "labels.json")
    print(f"{count} labels in {run.folder / 'labels.json'}")


def evaluate(args):
    from . import evaluation as ev
    from .data.index import drives
    run = run_of(args)
    annotations, truth = truth_of(run)
    positions = {ev.METHOD: {i: v.center for i, v in run.labels.items()}}
    if not args.no_baselines:
        positions.update(run.baselines)
    if args.alltracker:
        positions.update(run.video_baselines(args.alltracker, args.alltracker_weights))
    result = dict(localization=ev.localization(run.detections, positions, truth, drives(run.cfg)),
                  boxes=ev.boxes(run.detections, run.labels, truth,
                                 {m: positions[m] for m in ("rodnet", "association_net") if m in positions}))
    result["all_objects"] = _all_objects(run, annotations, positions, args.candidates)
    (run.folder / "results.json").write_text(json.dumps(result, indent=1))
    show(result)


def _all_objects(run, annotations, positions, candidates):
    from . import evaluation as ev
    images = [(k, c) for k, c, _ in run.image_files(True)]
    objects = ev.visible_objects(run.cfg, run.frames, images, annotations)
    sets = {}
    for m, p in positions.items():
        sets[m] = {}
        for i, xy in p.items():
            d = run.detections[i]
            sets[m].setdefault(d.key, []).append((d.label, xy, d.score))
    if candidates:
        from .recovery import Recovery, add_missed
        scans = {(f.token, c): s for f in run.frames for c, s in f.cameras.items() if (f.token, c) in objects}
        found = Recovery(run.detections, run.cloud, run.fits).candidates(run.cfg, scans)
        sets["candidates"] = add_missed(sets[ev.METHOD], found)[0]
    return {c: {m: ev.objects_found(s, objects, c) for m, s in sets.items()} for c in ("Car", "Truck", "Pedestrian")}


def show(result):
    for name, table in result["localization"].items():
        print(f"\n{name}: {table['n']} observations in {table['drives']} recording drives")
        print(f"{'':20s}{'<0.5':>7}{'<1':>7}{'<2':>7}{'<4 m':>7}   lead of RCLabel below 1 m [95% interval]")
        for m, v in table["methods"].items():
            lead = "" if "lead" not in v else "   {:+.1f} [{:+.1f}, {:+.1f}]".format(*v["lead"])
            print(f"{TITLES.get(m, m):20s}" + "".join(f"{x:7.1f}" for x in v["share"]) + lead)
    print("\nBoxes: share above the IoU 0.3 / 0.5 / 0.7")
    for name, table in result["boxes"].items():
        for m, v in table.items():
            print(f"{name:11s}{TITLES.get(m, m):20s} BEV " + " ".join(f"{x:5.1f}" for x in v["bev"]) +
                  "   3D " + " ".join(f"{x:5.1f}" for x in v["3d"]))
    print("\nMissed objects counted: recall / precision at 1 m")
    for name, table in result["all_objects"].items():
        for m, v in table.items():
            print(f"{name:11s}{TITLES.get(m, m):20s} {v['recall']:5.1f} / {v['precision']:5.1f}")


def check(args):
    """Compares results.json with the values of the paper."""
    expected = json.loads(Path(args.expected).read_text())
    found = json.loads((Path(args.out) / "results.json").read_text())["localization"]
    ok = True
    for name, methods in expected["localization"].items():
        for m, share in methods.items():
            if m not in found[name]["methods"]:
                print(f"{'not run':10s}{name:12s}{TITLES.get(m, m)}")
                continue
            have = found[name]["methods"][m]["share"]
            worst = max(abs(a - b) for a, b in zip(have, share))
            good = worst <= args.tolerance
            ok &= good
            print(f"{'ok ' if good else 'DIFFERENT':10s}{name:12s}{TITLES.get(m, m):20s} largest difference {worst:.1f} points")
    sys.exit(0 if ok else 1)


def view(args):
    from .evaluation import class_of
    from .visualize import in_view, view as draw
    run = run_of(args)
    annotations, _ = truth_of(run)
    images = {}
    for i, v in run.labels.items():
        if run.detections[i].score >= .5:
            images.setdefault(run.detections[i].key, []).append(i)
    # a fixed rule: the images with most labels, one per scene
    order, scenes, chosen = sorted(images, key=lambda k: (-len(images[k]), k)), set(), []
    for key in order:
        scene = run.detections[images[key][0]].scene
        if scene not in scenes:
            scenes.add(scene)
            chosen.append(key)
    frames = {f.token: f for f in run.frames}
    folder = run.folder / "views"
    folder.mkdir(exist_ok=True)
    for n, key in enumerate(chosen[:args.count]):
        rows, frame = images[key], frames[key[0]]
        truth = [a for a in annotations.get(key[0], [])
                 if class_of(a) and in_view(a, frame.cameras[key[1]], run.cfg.image_size[0])]
        draw(run.cfg, frame, key[1], run.cloud[key[0]], [run.labels[i] for i in rows],
             [run.detections[i].label for i in rows], truth, folder / f"{n:02d}_{key[1]}.png")
    print(f"{min(len(chosen), args.count)} views in {folder}")


def orientation(args):
    """Trains the orientation network with the moving vehicles of one or more runs."""
    from . import orientation as o
    cfg_runs = [Run(Config.load(c, r), [], f) for c, r, f in (entry.split(",") for entry in args.runs)]
    sets = []
    for run in cfg_runs:
        paths = {(k, c): p for k, c, p in run.image_files(True)}
        sets.append(o.training_set(run.fits[0], run.detections, run.cloud, paths))
    o.train(sets, args.weights)


def main():
    parser = argparse.ArgumentParser(prog="python -m rclabel", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, function, text in (("label", label, "create the labels of a set of scenes"),
                                 ("evaluate", evaluate, "compare labels and published methods with the annotation"),
                                 ("view", view, "draw labels in the image and from above")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", required=True)
        p.add_argument("--split", required=True, help="text file with one scene name per line")
        p.add_argument("--out", required=True, help="run folder; finished steps are reused")
        p.add_argument("--root", help="folder of the data set, replaces the value of the config")
        p.add_argument("--extra", help="run folder of further unlabeled scenes for the association network")
        p.add_argument("--fallback", help="like --extra, but used only if the learning stops at a limit")
        p.add_argument("--limit", type=int, help="use only the first scenes of the split")
        p.set_defaults(function=function)
        if name == "evaluate":
            p.add_argument("--no-baselines", action="store_true")
            p.add_argument("--alltracker", help="folder of the AllTracker repository; adds PLOT and MonoSOWA")
            p.add_argument("--alltracker-weights", default="weights/alltracker.pth")
            p.add_argument("--candidates", action="store_true", help="also score the candidates for missed objects")
        if name == "view":
            p.add_argument("--count", type=int, default=10)
    p = sub.add_parser("check", help="compare results.json with the values of the paper")
    p.add_argument("--out", required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--tolerance", type=float, default=1.0)
    p.set_defaults(function=check)
    p = sub.add_parser("train-orientation", help="train the orientation network")
    p.add_argument("--runs", nargs="+", required=True, help="config,root,folder of each run")
    p.add_argument("--weights", required=True)
    p.set_defaults(function=orientation)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
