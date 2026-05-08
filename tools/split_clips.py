import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configargparse import ArgumentParser
from pathlib import Path
from omegaconf import OmegaConf
from core import database as db
from core.preprocessor import VideoPreprocessor
from core.utils import Logger


PREPROCESS_CONFIG_KEYS = (
    "shot_detector_threshold",
    "clip_filter_threshold",
    "min_scene_len",
    "max_scene_len",
    "still_frame_filter_threshold",
)


def load_preprocess_config(config_path):
    cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    missing_keys = [key for key in PREPROCESS_CONFIG_KEYS if key not in cfg]
    if missing_keys:
        raise ValueError(f"Missing preprocess config keys in {config_path}: {missing_keys}")
    return {key: cfg[key] for key in PREPROCESS_CONFIG_KEYS}


def parse_args():
    parser = ArgumentParser(description='')
    parser.add_argument("--config", type=str, required=True, is_config_file=True, help="Specify a config file path")
    parser.add_argument("--base_path", type=str, help="Base path to the dataset")
    parser.add_argument("--db_path", type=str, help="Path to database file")
    parser.add_argument("--verbose", type=bool, default=True)
    parser.add_argument("--version", type=str, default=None, help="Version of the dataset")
    parser.add_argument(
        "--keep_discarded", action="store_true", help="Keep discarded clips in a discarded folder, otherwise remove"
    )
    parser.add_argument(
        "--categories", type=str, nargs="+", default=None, help="List of categories to process"
    )
    parsed_args, _ = parser.parse_known_args()
    return parsed_args


if __name__ == "__main__":
    args = parse_args()
    preprocess_config = load_preprocess_config(args.config)
    clip_version = db.parse_version(args.version).get("clip")
    clip_dir = f"clip_{clip_version}" if clip_version else "clip"
    sys.stdout = Logger(Path(args.base_path) / clip_dir / "log.txt")
    preprocessor = VideoPreprocessor(
        db_path=args.db_path,
        output_dir=Path(args.base_path) / clip_dir,
        clip_filter_threshold=preprocess_config["clip_filter_threshold"],
        shot_detector_threshold=preprocess_config["shot_detector_threshold"],
        min_scene_len=preprocess_config["min_scene_len"],
        max_scene_len=preprocess_config["max_scene_len"],
        still_frame_filter_threshold=preprocess_config["still_frame_filter_threshold"],
        keep_discarded=args.keep_discarded,
        version=args.version,
        categories=args.categories
    )
    preprocessor.run()
