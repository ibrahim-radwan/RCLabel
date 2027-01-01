"""2D detection (YOLOv8-L, COCO weights): a pass at full size and a pass at half size.

The second pass adds large vehicles and near persons that the first pass cuts or misses; only its
boxes taller than 80 pixels are used.
"""
import collections
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ..constants import MIN_SCORE
from ..geometry import iou_2d

COCO = [0, 1, 2, 3, 5, 7]                               # person, bicycle, car, motorcycle, bus, truck
GROUP = {0: 0, 1: 1, 3: 1, 2: 2, 5: 2, 7: 2}            # classes that suppress each other
NMS_IOU = 0.6
SECOND_PASS_MIN_HEIGHT = 80


def _disable_nms_time_limit():
    """ultralytics stops non-maximum suppression after a time limit and then returns no boxes for the
    remaining images of the batch, without an error. On a busy GPU this removes detections."""
    from ultralytics.utils import nms
    if getattr(nms, "_rclabel", False):
        return
    original = nms.non_max_suppression

    def without_limit(prediction, *args, **kwargs):
        kwargs["max_time_img"] = 1e6
        prediction = prediction[0] if isinstance(prediction, (list, tuple)) else prediction
        return [x.to(prediction.device) for x in original(prediction.cpu(), *args, **kwargs)]

    nms.non_max_suppression, nms._rclabel = without_limit, True


def _suppress(boxes):
    """Indices kept by non-maximum suppression among the classes of one group."""
    import torch
    from torchvision.ops import nms
    b = torch.tensor(np.asarray(boxes, np.float32))
    group = torch.tensor([float(GROUP[int(c)]) for c in b[:, 5]])
    return nms(b[:, :4] + group[:, None] * 5000, b[:, 4], NMS_IOU).numpy()


def _batches(paths, size, workers=5, ahead=6):
    """Images in batches, read in advance by several threads."""
    cv2.setNumThreads(1)
    parts = [paths[i:i + size] for i in range(0, len(paths), size)]

    def read(part):
        return [cv2.imread(p) for p in part]

    with ThreadPoolExecutor(workers) as pool:
        queue = collections.deque(pool.submit(read, p) for p in parts[:ahead])
        for i in range(len(parts)):
            images = queue.popleft().result()
            if i + ahead < len(parts):
                queue.append(pool.submit(read, parts[i + ahead]))
            yield i * size, images


def detect(cfg, images, weights="yolov8l.pt"):
    """{(frame, camera): (n, 6) array x0, y0, x1, y1, score, COCO class}. ``images``: [(frame, camera, path)]."""
    from ultralytics import YOLO
    _disable_nms_time_limit()
    model = YOLO(weights)
    paths = [p for *_, p in images]

    def run(size, confidence, batch):
        for start, part in _batches(paths, batch):
            results = model.predict(part, imgsz=size, conf=confidence, iou=NMS_IOU, half=True, device=0,
                                    verbose=False, classes=COCO)
            if start // batch % 500 == 0:
                print(f"2D detection, size {size}: {start} of {len(paths)} images", flush=True)
            for j, r in enumerate(results):
                b = r.boxes
                yield start + j, np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()].astype(np.float32)

    out = [None] * len(images)
    first = cfg.first_pass
    for i, boxes in run(first.size, first.confidence, first.batch):
        out[i] = boxes[_suppress(boxes)] if first.merge and len(boxes) else boxes
    if cfg.second_pass_size:
        for i, boxes in run(cfg.second_pass_size, 0.1, 16):
            boxes = boxes[boxes[:, 3] - boxes[:, 1] > SECOND_PASS_MIN_HEIGHT]
            if len(boxes):
                both = np.r_[out[i].reshape(-1, 6), boxes]
                out[i] = both[_suppress(both)]
    return {(k, c): b for (k, c, _), b in zip(images, out)}


def to_objects(boxes):
    """COCO boxes -> [(class, box, score)]. A rider and the two-wheeler below become one cyclist."""
    persons = [b for b in boxes if b[5] == 0]
    objects, riders = [], set()
    for b in (b for b in boxes if b[5] in (1, 3)):
        overlap = [(min(p[2], b[2]) - max(p[0], b[0]), i) for i, p in enumerate(persons)
                   if i not in riders and min(p[2], b[2]) - max(p[0], b[0]) > .5 * (p[2] - p[0])
                   and p[3] > b[1] and p[1] < b[3]]
        if overlap:
            i = max(overlap)[1]
            riders.add(i)
            p = persons[i]
            objects.append(("Cyclist", (min(p[0], b[0]), min(p[1], b[1]), max(p[2], b[2]), max(p[3], b[3])), b[4]))
    objects += [("Pedestrian", tuple(p[:4]), p[4]) for i, p in enumerate(persons) if i not in riders]
    vehicles = []
    for b in sorted((b for b in boxes if b[5] in (2, 5, 7)), key=lambda b: -b[4]):
        if not vehicles or iou_2d(b[:4], np.array([v[:4] for v in vehicles])).max() < NMS_IOU:
            vehicles.append(b)
    objects += [("Car" if v[5] == 2 else "Truck", tuple(v[:4]), v[4]) for v in vehicles]
    return [(c, tuple(map(float, b)), float(s)) for c, b, s in objects
            if s >= MIN_SCORE and b[3] - b[1] >= 8 and b[2] - b[0] >= 4]
