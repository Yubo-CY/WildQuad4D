# WildQuad4D

Data processing pipeline for building an animal video dataset from YouTube, with segmentation, tracking, and multi-modal annotation (depth, optical flow, pose, DINO features). Designed to produce training data for 4D animal reconstruction (Animals / Fauna).

## Pipeline Overview

```
Stage 1                Stage 2               Stage 3                Stage 4              Stage 5
Search &         →     Split &         →     Detect, Track,   →     Build Train/Test  →  Run Fauna
Download Videos        Filter Clips          Crop Animals           Dataset              Reconstruction
```

Each stage has a CLI script in `tools/` and reads config from a yaml file (see `configs/default.yml` for all options with defaults).

## Setup

```bash
pip install -r requirements.txt
```

You'll also need the external repos for some stages. Clone them into `externals/`:

```bash
mkdir -p externals
git clone https://github.com/facebookresearch/sam2.git externals/sam2
git clone https://github.com/princeton-vl/SEA-RAFT.git externals/SEA_RAFT
git clone https://github.com/IDEA-Research/Grounded-SAM-2.git externals/Grounded_SAM2
git clone https://github.com/KevinQH/Animals.git externals/Animals
```

Download the Fauna pretrained checkpoint into `externals/Animals/results/fauna/pretrained_fauna/`.

## Usage

All scripts are run from the repo root. Each takes a `--config` flag pointing to a yaml file.

**Stage 1: Download videos**
```bash
python tools/download_videos.py --config configs/default.yml --base_path data --categories cat dog
```

**Stage 2: Split into clips**
```bash
python tools/split_clips.py --config configs/default.yml --base_path data --version v1
```

**Stage 3: Track and crop animals**
```bash
python tools/build_tracks.py --config configs/default.yml --base_path data \
    --compute_occlusion --compute_flow --compute_pose
```

**Stage 4: Build dataset**
```bash
python tools/build_dataset.py --config configs/default.yml --base_path data --train_proportion 0.8
```

**Stage 5: Extract DINO features** (optional, runs on the built dataset)
```bash
python tools/extract_features.py --config configs/default.yml --dataset_dir data/data_v1/train \
    --pca_mode fit --model_type dinov2_vits14
```

**Stage 6: Fauna reconstruction**
```bash
python tools/reconstruct_fauna.py +data_dir=data/track_v1/cat
```

## Project Layout

```
configs/
    default.yml            # all config keys with defaults
tools/
    download_videos.py     # stage 1 entry point
    split_clips.py         # stage 2 entry point
    build_tracks.py        # stage 3 entry point
    build_dataset.py       # stage 4 entry point
    extract_features.py    # stage 5 entry point
    reconstruct_fauna.py   # stage 6 entry point
data/
    categories.py          # animal category id/name mapping
    filter_ids.py          # curated track ids for benchmark splits
core/
    downloader.py          # YouTube scraping + downloading
    preprocessor.py        # scene detection + clip splitting
    tracker.py             # orchestrates detection, tracking, crop
    segmenter.py           # Grounding DINO + SAM2
    depth.py               # Depth Anything + occlusion maps
    flow.py                # SEA-RAFT optical flow
    pose.py                # ViTPose animal keypoints
    features.py            # DINO feature extraction + PCA
    vit.py                 # DINO/DINOv2 ViT descriptor
    denoiser.py            # DINO feature denoiser (optional)
    dataset_builder.py     # train/test split + file linking
    database.py            # SQLite pipeline state management
    utils.py               # shared logging, image/video helpers
```

## Config

All tunable parameters live in `configs/default.yml`. The key groups are:

- **download**: `max_download`, `max_video_per_category`
- **clip splitting**: `shot_detector_threshold`, `clip_filter_threshold`, `min_scene_len`, `max_scene_len`
- **tracking**: `overlap_iou_threshold`, `bbox_area_threshold`, `crop_height`, `crop_width`, `crop_margin`, `consistency_iou_threshold`, `tracking_sam_step`, `max_track_gap`
- **annotation**: `compute_occlusion`, `compute_flow`, `compute_pose`, and corresponding batch sizes
- **features**: `pca_mode`, `pca_dim`, `model_type`, `denoise`

## Notes

- The pipeline uses SQLite (`data/database.sqlite`) to track processing state across stages. Re-running a stage picks up where it left off.
- `data/filter_ids.py` contains a curated list of track IDs for the benchmark test set. Adjust as needed.
- Pose estimation requires mmcv and mmpose (`pip install mmcv-full<2 mmpose<1`).
