# RCLabel: Radar–Camera 3D Auto-Labeling via Probabilistic Association and Temporal Completion

Ibrahim Radwan\*, Wael Issa\* (\*equal contribution), University of Canberra

RCLabel turns camera and radar recordings into 3D boxes of cars, trucks, pedestrians and cyclists, without LiDAR
and without 3D annotation of the recordings. The boxes can be used to train a 3D object detector.

<p>
  <a href="assets/overview_light.png#gh-light-mode-only"><img alt="RCLabel boxes in the image and from above, and the steps for one car" src="assets/overview_light.png"></a>
  <a href="assets/overview_dark.png#gh-dark-mode-only"><img alt="RCLabel boxes in the image and from above, and the steps for one car" src="assets/overview_dark.png"></a>
</p>

## Method

<p>
  <a href="assets/method_light.png#gh-light-mode-only"><img alt="The steps of RCLabel" src="assets/method_light.png"></a>
  <a href="assets/method_dark.png#gh-dark-mode-only"><img alt="The steps of RCLabel" src="assets/method_dark.png"></a>
</p>

## Results

Detected objects that are placed within 1 m of their true position (%), 150 test scenes per dataset. Green: RCLabel is best.

| | TruckScenes cars | trucks | pedestrians | nuScenes cars | trucks | pedestrians |
|---|---|---|---|---|---|---|
| Camera depth only | 20.6 | 7.8 | 46.4 | 45.4 | 20.9 | 52.1 |
| OVM3D-Det | 15.9 | 5.8 | 43.7 | 33.6 | 4.9 | 53.3 |
| MonoSOWA | 19.0 | 4.8 | 45.1 | 41.2 | 20.0 | 52.5 |
| PLOT | 21.4 | 9.4 | 45.1 | 44.0 | 28.9 | 54.3 |
| CenterFusion | 26.8 | 5.3 | 52.2 | 29.9 | 7.2 | 56.3 |
| 4D-CAAL + camera | 31.7 | 11.5 | 52.2 | 47.5 | 15.4 | 48.6 |
| AssociationNet | 47.5 | 8.7 | 57.0 | 43.8 | 9.9 | 38.9 |
| RODNet teacher | 44.8 | 11.8 | 60.1 | 60.7 | 22.4 | 60.8 |
| **RCLabel** | $\color{#2da44e}{\textbf{63.5}}$ | $\color{#2da44e}{\textbf{23.4}}$ | $\color{#2da44e}{\textbf{64.2}}$ | $\color{#2da44e}{\textbf{66.8}}$ | $\color{#2da44e}{\textbf{30.7}}$ | $\color{#2da44e}{\textbf{62.2}}$ |

On a second set of 377 scenes that was not used before, RCLabel again leads for cars, pedestrians and TruckScenes trucks:

| | TruckScenes cars | trucks | pedestrians | nuScenes cars | trucks | pedestrians |
|---|---|---|---|---|---|---|
| Best other method | 46.3 | 13.0 | 60.8 | 60.7 | **28.7** | 55.8 |
| **RCLabel** | $\color{#2da44e}{\textbf{66.4}}$ | $\color{#2da44e}{\textbf{27.3}}$ | $\color{#2da44e}{\textbf{73.2}}$ | $\color{#2da44e}{\textbf{67.0}}$ | 26.9 | $\color{#2da44e}{\textbf{61.1}}$ |

The compared methods are our re-implementations of the step that places the objects, all with the same detections.

### Examples

Six test scenes, one of TruckScenes (top) and five of nuScenes, chosen from those where RCLabel leads most. The numbers
count the objects found within 1 m. Radar points are colored by their speed relative to the recording
vehicle (blue: getting closer, red: moving away).

<p>
  <a href="assets/comparison_light.png#gh-light-mode-only"><img alt="RCLabel compared with the RODNet teacher and AssociationNet in rain, clear weather and at night" src="assets/comparison_light.png"></a>
  <a href="assets/comparison_dark.png#gh-dark-mode-only"><img alt="RCLabel compared with the RODNet teacher and AssociationNet in rain, clear weather and at night" src="assets/comparison_dark.png"></a>
</p>

## Installation

Linux, Python 3.10, one GPU with at least 5 GB of free memory.

```bash
git clone https://github.com/ibrahim-radwan/RCLabel.git
cd RCLabel
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
pip install --no-deps git+https://github.com/lpiccinelli-eth/UniDepth.git
pip install --no-deps git+https://github.com/facebookresearch/sam2.git
pip install hydra-core iopath
```

Download the weights (YOLOv8 and DINOv2 are fetched on first use):

```bash
huggingface-cli download lpiccinelli/unidepth-v2-vitl14 config.json model.safetensors --local-dir weights/unidepth-v2-vitl14
wget -P weights https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

Test the installation (about 30 s, no data needed):

```bash
python -m pytest -q tests
```

## Usage

**1. Get the data.** Download [nuScenes](https://www.nuscenes.org/nuscenes) (v1.0-trainval) or
[MAN TruckScenes](https://www.man.eu/truckscenes) (v1.2-trainval).

**2. Create the labels.**

```bash
python -m rclabel label --config configs/nuscenes.yaml --root /path/to/nuscenes \
    --split splits/nuscenes_unseen.txt --out runs/nuscenes
```

Add `--limit 5` for a quick try with five scenes. An interrupted run continues where it stopped. For your own scenes, write
their names into a text file and pass it with `--split`. Use some dozens of scenes, because RCLabel learns from them.

**3. Use the labels.** `runs/nuscenes/labels.json` has one entry per object and image:

| Field | Meaning |
|---|---|
| `scene`, `sample_token`, `camera`, `track` | where the object was seen, and its track number |
| `category`, `score` | class and detection score |
| `translation` | box center x, y, z in the world frame (m) |
| `size`, `yaw` | length, width, height (m) and heading (rad) |

**4. Look at them.** This draws one image per scene into `runs/nuscenes/views`:

```bash
python -m rclabel view --config configs/nuscenes.yaml --root /path/to/nuscenes \
    --split splits/nuscenes_unseen.txt --out runs/nuscenes --count 10
```

<details>
<summary><b>Reproduce the results</b></summary>

```bash
# nuScenes
python -m rclabel evaluate --config configs/nuscenes.yaml --split splits/nuscenes_unseen.txt --out runs/nuscenes_unseen
python -m rclabel check --out runs/nuscenes_unseen --expected results/nuscenes_unseen.json

# TruckScenes, which also learns from the unlabeled development scenes
python -m rclabel label    --config configs/truckscenes.yaml --split splits/truckscenes_dev.txt --out runs/truckscenes_dev
python -m rclabel evaluate --config configs/truckscenes.yaml --split splits/truckscenes_unseen.txt --out runs/truckscenes_unseen --extra runs/truckscenes_dev
python -m rclabel check --out runs/truckscenes_unseen --expected results/truckscenes_unseen.json

# View-of-Delft
python -m rclabel evaluate --config configs/vod.yaml --split splits/vod_all.txt --out runs/vod --fallback runs/truckscenes_dev
```

Set the data folder in `configs/*.yaml` or add `--root`. MonoSOWA and PLOT also need
[AllTracker](https://github.com/aharley/alltracker): add `--alltracker <folder> --alltracker-weights <file>` to `evaluate`.

</details>

<details>
<summary><b>Train a detector with the labels</b></summary>

```bash
C="--config configs/truckscenes.yaml"
python -m rclabel.detector views $C --split splits/truckscenes_dev.txt    --out runs/truckscenes_dev    --views views/train
python -m rclabel.detector views $C --split splits/truckscenes_unseen.txt --out runs/truckscenes_unseen --views views/test --every 2
python -m rclabel.detector train $C --split splits/truckscenes_dev.txt    --out runs/truckscenes_dev    --views views/train --labels rclabel --seed 0 --weights detector.pt
python -m rclabel.detector test  --views views/test --weights detector.pt
```

With RCLabel labels, the detector reaches an average precision (2 m) of 77.9% for cars and 22.1% for trucks. With human
labels, it reaches 83.0% and 60.8%.

</details>

## Citation

```bibtex
@article{rclabel,
  title  = {{RCLabel}: Radar--Camera {3D} Auto-Labeling via Probabilistic Association and Temporal Completion},
  author = {Radwan, Ibrahim and Issa, Wael},
  year   = {2027},
  note   = {Under review}
}
```

## Acknowledgments and license

Funded by the National Road Safety Program of the Australian Government (Grant No. NRSAGP-TI1-A48). We thank the authors of
[UniDepth](https://github.com/lpiccinelli-eth/UniDepth), [SAM 2](https://github.com/facebookresearch/sam2),
[YOLOv8](https://github.com/ultralytics/ultralytics), [DINOv2](https://github.com/facebookresearch/dinov2) and
[BEVFusion](https://github.com/mit-han-lab/bevfusion).

The code is released under [GPL-3.0](LICENSE). Datasets and pretrained networks have their own licenses. The images on this page
come from MAN TruckScenes and nuScenes.
