"""Metric depth (UniDepth V2, ViT-L) and masks (SAM 2.1 tiny) for the 2D boxes.

Returns per detection up to 400 depth samples (u, v, depth) inside the slightly shrunk mask, and
the mask itself, cropped and packed.
"""
import collections
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

SAMPLES = 400


def unpack_mask(mask):
    """(x0, y0, boolean array) of a packed mask."""
    x0, y0, shape, bits = mask
    return x0, y0, np.unpackbits(bits)[:shape[0] * shape[1]].reshape(shape).astype(bool)


def _shrunk(mask):
    n = int(np.clip(round(.05 * np.sqrt(max(mask.sum(), 1))), 0, 12))
    return cv2.erode(np.pad(mask, 1), np.ones((2 * n + 1,) * 2, np.uint8))[1:-1, 1:-1] if n else mask


def estimate(detections, paths, unidepth, sam_checkpoint, sam_config="configs/sam2.1/sam2.1_hiera_t.yaml"):
    """{index of the detection: (samples, mask)} for the images in ``paths`` {(frame, camera): file}.

    ``unidepth``: folder with ``config.json`` and ``model.safetensors`` of UniDepth V2 ViT-L.
    """
    import json

    import torch
    from safetensors.torch import load_file
    sys.modules.setdefault("wandb", types.ModuleType("wandb"))      # imported by UniDepth, not needed here
    from unidepth.models.unidepthv2.unidepthv2 import UniDepthV2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    cv2.setNumThreads(2)
    by_image = collections.defaultdict(list)
    for i, d in enumerate(detections):
        if not d.background and d.key in paths:
            by_image[d.key].append(i)
    model = UniDepthV2(json.load(open(f"{unidepth}/config.json")))
    model.load_state_dict(load_file(f"{unidepth}/model.safetensors"), strict=False)
    model = model.cuda().eval()
    model.resolution_level, model.interpolation_mode = 5, "bilinear"
    segment = SAM2ImagePredictor(build_sam2(sam_config, sam_checkpoint, device="cuda"))
    rng, out, keys = np.random.default_rng(0), {}, list(by_image)

    def read(key):
        return cv2.cvtColor(cv2.imread(paths[key]), cv2.COLOR_BGR2RGB)

    with ThreadPoolExecutor(4) as pool, torch.inference_mode(), torch.autocast("cuda", torch.float16):
        queue = collections.deque(pool.submit(read, k) for k in keys[:12])
        for n, key in enumerate(keys):
            if n % 500 == 0:
                print(f"depth and masks: {n} of {len(keys)} images", flush=True)
            image = queue.popleft().result()
            if n + 12 < len(keys):
                queue.append(pool.submit(read, keys[n + 12]))
            rows = by_image[key]
            K = torch.tensor(detections[rows[0]].K, dtype=torch.float32)
            depth = model.infer(torch.from_numpy(image).permute(2, 0, 1), K)["depth"][0, 0].float().cpu().numpy()
            segment.set_image(image)
            boxes = np.array([detections[i].box for i in rows], np.float32)
            masks = segment.predict(box=boxes, multimask_output=False)[0]
            masks = masks.reshape(-1, *masks.shape[-2:]) > 0
            for i, mask, b in zip(rows, masks, boxes):
                x0, y0, x1, y1 = [int(v) for v in (max(0, b[0] - 3), max(0, b[1] - 3), b[2] + 4, b[3] + 4)]
                crop = mask[y0:y1, x0:x1].astype(np.uint8)
                inner = _shrunk(crop) if mask.sum() else crop
                if inner.sum() < 10:
                    inner = crop
                if inner.sum() < 10:
                    inner = np.ones_like(crop)
                v, u = np.where(inner)
                s = rng.permutation(len(u))[:SAMPLES]
                samples = np.c_[u[s] + x0, v[s] + y0, depth[v[s] + y0, u[s] + x0]].astype(np.float32)
                out[i] = samples, (x0, y0, crop.shape, np.packbits(crop))
    return out
