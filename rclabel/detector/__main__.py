"""Detector experiment: ``python -m rclabel.detector <views|train|test> ...``."""
import argparse
import json
from pathlib import Path

from ..__main__ import run_of, truth_of
from . import data


def views(args):
    run = run_of(args)
    folder = Path(args.views)
    data.save_views(folder, *data.create_views(run, truth_of(run)[0], args.every))
    print(f"{len(data.load_views(folder)[0])} views in {folder}")


def train(args):
    from .train import train as fit
    found, images = data.load_views(args.views)
    generated = None
    if args.labels != "human":
        generated = data.generated_labels(run_of(args), found)
    if args.labels == "rclabel":
        labels = generated
    else:                                   # human labels of a share of the scenes, with or without RCLabel
        labels = data.label_set(found, args.share, generated)
    fit(found, images, labels, args.seed, args.weights, max_steps=args.steps)


def test(args):
    from .evaluation import average_precision
    from .train import predict
    found, images = data.load_views(args.views)
    result = {}
    for weights in args.weights:
        boxes = predict(weights, found, images)
        result[weights] = {c: average_precision(boxes, found, c) for c in ("Car", "Truck")}
        for c, r in result[weights].items():
            print(weights, c, " ".join(f"{k}: {v:.1f}" if k != "objects" else f"{v} objects" for k, v in r.items()), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(prog="python -m rclabel.detector", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_run(p, required):
        p.add_argument("--config", required=required)
        p.add_argument("--split", required=required)
        p.add_argument("--out", required=required, help="run folder of the labels")
        p.add_argument("--root")
        p.set_defaults(extra=None, limit=None)

    p = sub.add_parser("views", help="write images and radar points of the labeled views")
    add_run(p, True)
    p.add_argument("--views", required=True, help="output folder")
    p.add_argument("--every", type=int, default=1, help="use every n-th view (the paper tests on every second one)")
    p.set_defaults(function=views)
    p = sub.add_parser("train")
    add_run(p, False)
    p.add_argument("--views", required=True)
    p.add_argument("--labels", choices=("rclabel", "human", "human+rclabel"), default="rclabel")
    p.add_argument("--share", type=float, default=1., help="share of the scenes with human labels")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, help="only for a short trial")
    p.add_argument("--weights", required=True, help="output file")
    p.set_defaults(function=train)
    p = sub.add_parser("test", help="average precision on the human boxes")
    p.add_argument("--views", required=True)
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--out")
    p.set_defaults(function=test)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
