# WildQuad4D

WildQuad4D is organized as a staged animal-video data pipeline:

1. Search and download YouTube videos by animal category.
2. Split raw videos into short clips and filter unusable clips.
3. Detect, segment, track, clean, and crop single-animal tracks.
4. Optionally generate depth/occlusion, optical flow, pose, and DINO features.
5. Build train/test datasets and run external Animals/Fauna reconstruction.

## File Map

- `download_youtube_videos.py`: CLI entrypoint for YouTube search and download.
- `youtube_video_downloader.py`: YouTube scraping, downloading, and video database updates.
- `animal_categories.py`: animal category ids, labels, and category normalization.
- `split_videos_to_clips.py`: CLI entrypoint for raw video to clip preprocessing.
- `clip_preprocessor.py`: scene detection, clip splitting, and clip filtering.
- `build_animal_tracks.py`: CLI entrypoint for clip to animal-track processing.
- `animal_track_processor.py`: high-level detection, segmentation, tracking cleanup, crop export, and optional modality orchestration.
- `grounded_sam2_segment_tracker.py`: Grounding DINO + SAM2 detection, segmentation, and mask propagation.
- `depth_occlusion_processor.py`: Depth Anything wrappers plus depth and occlusion generation.
- `optical_flow_processor.py`: SEA-RAFT wrapper plus track optical-flow generation.
- `animal_pose_processor.py`: ViTPose wrapper plus track pose/keypoint generation.
- `build_track_dataset.py`: CLI entrypoint for train/test dataset construction from tracks.
- `track_dataset_builder.py`: dataset filtering, split creation, and file linking/copying.
- `dataset_filter_ids.py`: curated include/exclude ids for dataset construction.
- `extract_dino_features.py`: CLI entrypoint for DINO feature extraction.
- `dino_feature_processor.py`: DINO feature extraction, PCA fitting/application, and feature saving.
- `dino_vit_model.py`: low-level DINO/DINOv2 ViT descriptor extractor.
- `dino_feature_denoiser.py`: optional DINO feature denoiser.
- `reconstruct_fauna_videos.py`: external Animals/Fauna reconstruction runner.
- `pipeline_database.py`: SQLite schema, status management, and database wrapper.
- `pipeline_utils.py`: shared logging, profiling, image/video, tensor, and result-copy helpers.
