<div align="center">

# DO3D: Dynamic Object 3D Detector

**3D object detection of moving objects from point clouds lifted out of monocular video**

KAIST U-AIM Lab

</div>

DO3D detects the 3D bounding boxes of dynamic objects (cars, buses, bicycles, motorbikes and aeroplanes) in
[DynSuperCLEVR](https://github.com/XingruiWang/DynSuperCLEVR) video scenes. Each RGB frame is lifted to a dense,
colored point cloud, and a [LION](https://github.com/happinesslz/LION) detector with a Mamba linear-RNN backbone
predicts 7-DoF boxes (center, size, yaw) in metric world coordinates.

<p align="center">
  <img src="assets/do3d_example_1056_00033.jpg" width="49%" alt="DO3D predictions: aeroplanes, car, motorbike and bus">
  <img src="assets/do3d_example_1081_00006.jpg" width="49%" alt="DO3D predictions: car and motorbike">
  <br>
  <em>DO3D V1.0 predictions on held-out validation frames, projected onto the RGB image (class and confidence).</em>
</p>

## Results

DynSuperCLEVR validation split (99 held-out scenes, 11,880 frames, 51,638 ground-truth boxes) with the released
DO3D V1.0 weights:

| Class | 3D AP@0.25 (%) | **3D AP@0.50 (%)** | GT boxes |
|---|---:|---:|---:|
| Car | 92.84 | **88.64** | 11,993 |
| Bus | 91.95 | **87.44** | 6,367 |
| Bicycle | 81.76 | **60.10** | 7,759 |
| Motorbike | 86.32 | **79.02** | 9,380 |
| Aeroplane | 87.26 | **66.72** | 16,139 |
| **mAP (5 classes)** | **88.02** | **76.38** | 51,638 |

- **mAP@0.50 = 76.38%** is the headline number. mAP@0.25 = 88.02% is reported for reference.
- A detection counts as a true positive when its 3D IoU with an unmatched ground-truth box of the same class
  reaches the threshold. 3D IoU uses rotated (yaw) boxes. Detections are matched greedily in descending score
  order. AP is the 101-point interpolated area under the precision-recall curve, and mAP is the mean over the five
  classes. This metric is specific to this task. It is not the KITTI metric and has no difficulty levels.
- Validation scenes (1001–1099) never appear in training (scenes 0–999).
- GPU non-determinism makes repeated evaluations of the same checkpoint differ by about ±0.01 AP.

## How it works

```mermaid
flowchart LR
    A["RGB frame<br/>(DynSuperCLEVR)"] --> B["Depth Anything 3<br/>metric depth"]
    B --> C["Mask-guided CNN<br/>depth correction"]
    C --> D["Dense XYZ+RGB<br/>point cloud"]
    D --> E["DO3D detector<br/>(LION-Mamba)"]
    E --> F["3D boxes<br/>5 classes"]
```

**Point cloud input.** Depth Anything 3 (DA3-Large 1.1) predicts depth for each 504×378 frame using the known camera
intrinsics. A floor-plane scale calibration and a mask-guided CNN then correct the depth on object pixels, using the
dataset's 2D instance masks. Background depth is left unchanged. The corrected depth map is back-projected into
metric world coordinates (z up) and cropped to `[-16, -16, -2, 16, 16, 6]` m. Every point is kept, with its RGB color.
Ground-truth 3D boxes are never used to build the input.

**Detector.** All settings are in [`tools/cfgs/do3d_models/do3d_v1.0.yaml`](tools/cfgs/do3d_models/do3d_v1.0.yaml).

| Component | Setting |
|---|---|
| Input features | x, y, z, r, g, b (RGB scaled to [0, 1]) |
| Voxelization | Dynamic voxels, 0.125 × 0.125 × 0.25 m |
| Voxel encoder | `DynamicVoxelVFE` (64 channels) |
| 3D backbone | `LION3DBackboneOneStride` with Mamba linear group RNN: 4 stages, window 13×13, group sizes 4096/2048/1024/512 |
| BEV and head | `HeightCompression` → `BaseBEVBackbone` → `AnchorHeadSingle` |
| Post-processing | Score threshold 0.1, class-agnostic NMS (IoU 0.1) |
| Parameters | 7.26 M |

## Installation

DO3D V1.0 was tested with Ubuntu 20.04, NVIDIA A100 80GB GPUs, Python 3.8.20, CUDA 11.8 (gcc 9.4), PyTorch 2.1.0,
spconv-cu118 2.3.6, mamba_ssm 1.1.1 and causal-conv1d 1.2.0.post2.

```bash
git clone https://github.com/U-AIM-SW-STARLab/DO3D.git
cd DO3D

conda create -n do3d python=3.8 -y
conda activate do3d
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# Mamba operator used by the LION backbone (needs nvcc from CUDA 11.8)
cd pcdet/ops/mamba && python setup.py install && cd ../../..

# Build the CUDA ops and install the pcdet package (editable)
python setup.py develop

# Optional: interactive result viewer
pip install gradio==4.44.1
```

If `spconv-cu118` fails to import, try `spconv-cu116` instead, as the
[LION install notes](docs/INSTALL.md) suggest.

## Data preparation

1. Download the source dataset from [DynSuperCLEVR](https://github.com/XingruiWang/DynSuperCLEVR).
2. Convert the frames to DO3D point clouds as described in [How it works](#how-it-works).
   The conversion pipeline is not part of this repository.
3. Link both folders under `data/`:

```bash
ln -s /path/to/dynsuperclevr_point_clouds data/dynsuperclevr   # required for training and evaluation
ln -s /path/to/DynSuperCLEVR             data/DynSuperCLEVR   # native frames; only for RGB visualizations
```

Expected layout:

```
data/
├── dynsuperclevr/
│   ├── points/<scene>_<frame>.npz      # xyz: float32[N,3], rgb: uint8[N,3]
│   ├── depth/<scene>_<frame>.npz       # depth_z_m, intrinsic, camera_to_world (used to draw boxes on RGB)
│   ├── metadata/<scene>_<frame>.json   # per-frame point counts and provenance
│   ├── dyn_infos_train.pkl             # GT boxes: name, gt_boxes_lidar [x,y,z,l,w,h,yaw]
│   ├── dyn_infos_val.pkl
│   └── ImageSets/{train,val}.txt
└── DynSuperCLEVR/
    └── videos/frames/super_clevr_<scene>/rgba_<frame>.png
```

| Split | Scenes | Frames | Size |
|---|---|---:|---:|
| Train | 0–999 | 120,000 | 112 GB |
| Validation | 1001–1099 (scene 1000 is unavailable in the source release) | 11,880 | 11 GB |

Classes: `Car`, `Bus`, `Bicycle`, `Motorbike`, `Aeroplane`.

## Pretrained model

| Model | Download | mAP@0.50 | mAP@0.25 |
|---|---|---:|---:|
| DO3D V1.0 | [`do3d_v1.0.pth`](https://github.com/U-AIM-SW-STARLab/DO3D/releases/download/v1.0/do3d_v1.0.pth) (84 MB) | 76.38 | 88.02 |

```bash
mkdir -p checkpoints
wget -P checkpoints https://github.com/U-AIM-SW-STARLab/DO3D/releases/download/v1.0/do3d_v1.0.pth
sha256sum checkpoints/do3d_v1.0.pth
# 4dd45abcf97a3db9e83763a6d4ac2d197ed3994677753f9d8eaddb06106c08b9
```

## Evaluation

```bash
conda activate do3d
bash tools/run_eval_do3d.sh                      # GPUs 0,1; checkpoints/do3d_v1.0.pth; data/dynsuperclevr
GPUS=0 BATCH_SIZE=4 bash tools/run_eval_do3d.sh  # single GPU
```

The full validation split takes about 5 minutes on two A100 GPUs. The script prints the class-wise AP table above
and writes the following to `output/do3d_eval_<timestamp>/`:

| File | Contents |
|---|---|
| `metrics.json`, `metrics.txt` | Per-class AP, mAP, thresholds, frame and scene counts, checkpoint SHA-256 |
| `result.pkl` | One prediction record per validation frame |
| `visualizations/*.png` | Predicted 3D boxes drawn on the RGB frame |
| `checkpoint_snapshot.pth`, `config.yaml`, `run.json`, `evaluation.log` | Run record |

Variables you can override:

| Variable | Default |
|---|---|
| `GPUS` | `0,1` |
| `CKPT` | `../checkpoints/do3d_v1.0.pth` |
| `DATA_PATH` | `../data/dynsuperclevr` |
| `SOURCE_PATH` | `../data/DynSuperCLEVR` |
| `OUTPUT_DIR` | `../output/do3d_eval_<timestamp>` |
| `BATCH_SIZE` (total across GPUs) | `8` |
| `VISUAL_NUM` (`0` disables images) | `10` |

Relative paths are resolved from `tools/`. For more options, such as `--score_thresh`, `--visual_frames` and
`--predictions` (re-score a saved `result.pkl` on CPU), run `python tools/evaluate_dynsuperclevr.py --help`.

## Training

```bash
conda activate do3d
bash tools/run_train_do3d.sh                        # GPUs 0,1, global batch 32, 80-epoch schedule
GPUS=0,1,2,3 BATCH_SIZE=64 bash tools/run_train_do3d.sh
```

The detector is trained from scratch with Adam and a one-cycle schedule (peak LR 0.003, weight decay 0.01), SyncBN,
a fixed random seed, and random flip, ±45° rotation and 0.95–1.05 scaling. Checkpoints and TensorBoard logs are saved
to `output/do3d_models/do3d_v1.0/<EXTRA_TAG>/`. Running the script again with the same `EXTRA_TAG` resumes from the
latest checkpoint.

The released weights were trained on 2× A100 80GB with a global batch of 32 (3,750 iterations per epoch). They are
the snapshot at iteration 160,660 (about 42.8 of the 80 scheduled epochs, roughly 99 hours).

## Visualization

```bash
# Web viewer: GT and predictions on RGB, 3D boxes and colored point cloud; reads output/*/result.pkl
bash tools/run_view_dynsuperclevr_gradio.sh

# One frame as an interactive 3D HTML page (point cloud + GT boxes), served on port 8766
bash tools/run_view_dynsuperclevr_browser.sh
```

Neither viewer needs a GPU or a display. On a remote server, forward the printed port.

## Repository structure

DO3D keeps the LION / OpenPCDet code base. The files added for DO3D are:

```
DO3D/
├── pcdet/datasets/dynsuperclevr/          # dataset loader + 3D AP metric
├── tools/
│   ├── cfgs/do3d_models/do3d_v1.0.yaml    # model config
│   ├── cfgs/dataset_configs/do3d_dynsuperclevr_dataset.yaml
│   ├── run_train_do3d.sh                  # training launcher
│   ├── run_eval_do3d.sh                   # evaluation launcher
│   ├── evaluate_dynsuperclevr.py          # evaluation (+ dynsuperclevr_eval_outputs.py, render_*.py)
│   ├── dynsuperclevr_gradio_viewer.py     # web result viewer
│   └── view_dynsuperclevr_open3d.py       # point-cloud viewer
├── assets/                                # README figures
└── NOTICE                                 # attribution and list of changes
```

The other model configs, dataset loaders and operators come from LION (Waymo, nuScenes, Argoverse 2, ONCE, KITTI)
and are unchanged. See the [LION repository](https://github.com/happinesslz/LION) for how to use them.

## Acknowledgement

DO3D builds on these projects:

- [LION](https://github.com/happinesslz/LION): linear group RNN 3D detector (NeurIPS 2024). DO3D is based on LION commit `f7cbdf9`.
- [OpenPCDet](https://github.com/open-mmlab/OpenPCDet): 3D detection framework
- [DynSuperCLEVR](https://github.com/XingruiWang/DynSuperCLEVR): dynamic scene dataset (Johns Hopkins University)
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3): monocular depth estimation
- [Mamba](https://github.com/state-spaces/mamba): selective state-space model

If you use this code, please also cite LION:

```bibtex
@inproceedings{liu2024lion,
  title     = {LION: Linear Group RNN for 3D Object Detection in Point Clouds},
  author    = {Liu, Zhe and Hou, Jinghua and Wang, Xinyu and Ye, Xiaoqing and Wang, Jingdong and Zhao, Hengshuang and Bai, Xiang},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2024}
}
```

## License

Apache License 2.0, the same license as LION. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The DynSuperCLEVR data
and the Depth Anything 3 weights are not distributed here and keep their own licenses.
