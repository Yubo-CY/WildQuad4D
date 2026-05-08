import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from pathlib import Path
from configargparse import ArgumentParser
from omegaconf import OmegaConf
from core.tracker import AnimalTracker
from core.utils import Logger
from core.database import parse_version


TRACK_CONFIG_KEYS = (
    "overlap_iou_threshold",
    "truncation_border_width",
    "bbox_area_threshold",
    "crop_margin",
    "crop_height",
    "crop_width",
    "track_min_scene_len",
    "consistency_iou_threshold",
    "occlusion_batch_size",
    "flow_batch_size",
    "pose_method",
    "pose_batch_size",
    "tracking_sam_step",
    "max_track_gap",
)


def load_track_config(config_path):
    cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    missing_keys = [key for key in TRACK_CONFIG_KEYS if key not in cfg]
    if missing_keys:
        raise ValueError(f"Missing track config keys in {config_path}: {missing_keys}")
    return {key: cfg[key] for key in TRACK_CONFIG_KEYS}



def parse_args():
    parser = ArgumentParser()
    parser.add_argument("-c", "--config", type=str, required=True, is_config_file=True, help="Path to yaml config file")
    parser.add_argument("--base_path", type=str, help='Path to base directory of data')
    parser.add_argument("--db_path", type=str, help="Path to database file")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--version", type=str, help="version of the dataset")
    parser.add_argument("--fps", type=int, default=10, help="Resample frames to this fps before tracking")
    parser.add_argument(
        "--categories", type=str, nargs='+', default=None,
        help="Category ids or names to process, available categories in animal_categories.py"
    )
    parser.add_argument(
        "--compute_occlusion", action="store_true",
        help="Compute depth map and detect object occlusion"
    )
    parser.add_argument(
        "--compute_flow", action="store_true",
        help="Compute optical flow for tracks"
    )
    parser.add_argument(
        "--compute_pose", action="store_true",
        help="Compute pose estimation for animals"
    )
    parser.add_argument(
        "--grounding_text_format", type=str, default="{}.",
        help="Format of grounding text input, the string will be formatted by category description"
    )
    parser.add_argument(
        "--depth_method", type=str, choices=["depth_anything", "depth_anything_v2"],
        default="depth_anything", help="Method used for depth estimation on each frame"
    )
    parser.add_argument(
        "--flow_method", type=str, default="sea_raft", choices=["sea_raft"],
        help="Method used for depth estimation on each frame"
    )
    parser.add_argument("--save_visualization", action="store_true", help="Save visualization of tracking results")
    parser.add_argument("--image_suffix", type=str, default="rgb.png", help="Suffix of the image file")
    parser.add_argument("--masked_image_suffix", type=str, default="rgb_masked.png", help="Suffix of the masked image file")
    parser.add_argument("--mask_suffix", type=str, default="mask.png", help="Suffix of the mask file")
    parser.add_argument("--metadata_suffix", type=str, default="metadata.json", help="Suffix of the metadata file")
    parser.add_argument("--occlusion_suffix", type=str, default="occlusion.png", help="Suffix of the occlusion file")
    parser.add_argument("--flow_suffix", type=str, default="flow.png", help="Suffix of the flow file")
    parser.add_argument("--depth_suffix", type=str, default="depth.png", help="Suffix of the depth file")
    parser.add_argument("--keypoint_suffix", type=str, default="keypoint.txt", help="Suffix of the keypoint file")
    parser.add_argument("--pose_image_suffix", type=str, default="pose.png", help="Suffix of the pose image file")
    args, _ = parser.parse_known_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    track_config = load_track_config(args.config)
    track_version = parse_version(args.version).get("track")
    track_dir = f"track_{track_version}" if track_version else "track"
    output_dir = Path(args.base_path) / track_dir
    sys.stdout = Logger(output_dir / "log.txt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    animal_tracker = AnimalTracker(
        output_dir=output_dir,
        depth_method=args.depth_method,
        db_path=args.db_path,
        compute_occlusion=args.compute_occlusion,
        compute_flow=args.compute_flow,
        flow_method=args.flow_method,
        flow_batch_size=track_config["flow_batch_size"],
        compute_pose=args.compute_pose,
        pose_method=track_config["pose_method"],
        pose_batch_size=track_config["pose_batch_size"],
        tracking_sam_step=track_config["tracking_sam_step"],
        overlap_iou_threshold=track_config["overlap_iou_threshold"],
        truncation_border_width=track_config["truncation_border_width"],
        grounding_text_format=args.grounding_text_format,
        bbox_area_threshold=track_config["bbox_area_threshold"],
        crop_height=track_config["crop_height"],
        crop_width=track_config["crop_width"],
        crop_margin=track_config["crop_margin"],
        min_scene_len=track_config["track_min_scene_len"],
        verbose=args.verbose,
        save_visualization=args.save_visualization,
        consistency_iou_threshold=track_config["consistency_iou_threshold"],
        occlusion_batch_size=track_config["occlusion_batch_size"],
        categories=args.categories,
        max_track_gap=track_config["max_track_gap"],
        fps=args.fps,
        version=args.version,
        device=device,
        image_suffix= args.image_suffix,
        masked_image_suffix=args.masked_image_suffix,
        mask_suffix=args.mask_suffix,
        metadata_suffix=args.metadata_suffix,
        occlusion_suffix=args.occlusion_suffix,
        flow_suffix=args.flow_suffix,
        depth_suffix=args.depth_suffix,
        keypoint_suffix=args.keypoint_suffix,
        pose_image_suffix=args.pose_image_suffix,
    )
    animal_tracker.run()
