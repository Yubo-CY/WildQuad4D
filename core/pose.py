import os.path
import logging
import cv2
from glob import glob
from tqdm import tqdm
import numpy as np
import mmcv
from mmcv.runner import load_checkpoint
from mmpose.apis import inference_top_down_pose_model, vis_pose_result
from mmpose.datasets import DatasetInfo
from mmpose.models import build_posenet
from torch.utils.data import Dataset, DataLoader


class ViTPose:
    def __init__(
        self, cfg_path, ckpt_path, device, return_heatmap=False, output_layer_names=None, radius=8,
        thickness=4, kpt_thr=0.3, return_pose_image=False
    ):
        self.model = self.init_pose_model(cfg_path, ckpt_path, device=device)
        self.dataset = self.model.cfg.data["test"]["type"]
        dataset_info = self.model.cfg.data["test"].get("dataset_info", None)
        self.dataset_info = DatasetInfo(dataset_info)
        self.return_heatmap = return_heatmap
        self.output_layer_names = output_layer_names
        self.radius = radius
        self.kpt_thr = kpt_thr
        self.thickness = thickness
        self.return_pose_image = return_pose_image

    @staticmethod
    def init_pose_model(config, checkpoint, device):
        """Rewrite mmpose.apis.init_pose_model for silent logging."""
        if isinstance(config, str):
            config = mmcv.Config.fromfile(config)
        elif not isinstance(config, mmcv.Config):
            raise TypeError(f"config must be a filename or Config object, but got {type(config)}")
        config.model.pretrained = None
        model = build_posenet(config.model)
        if checkpoint is not None:
            logger = logging.getLogger()
            logger.addHandler(logging.NullHandler())
            logger.propagate = False
            load_checkpoint(model, checkpoint, map_location="cpu", logger=logger)

        model.cfg = config
        model.to(device)
        model.eval()
        return model

    def __call__(self, image):
        h, w = image.shape[:2]
        person_results = [{"bbox": np.array([0, 0, w, h])}]
        pose_results, returned_outputs = inference_top_down_pose_model(
            self.model,
            image,
            person_results,
            format="xyxy",
            dataset=self.dataset,
            dataset_info=self.dataset_info,
            return_heatmap=self.return_heatmap,
            outputs=self.output_layer_names
        )
        if self.return_pose_image:
            vis_img = vis_pose_result(
                self.model,
                image,
                pose_results,
                radius=self.radius,
                thickness=self.thickness,
                dataset=self.dataset,
                dataset_info=self.dataset_info,
                kpt_score_thr=self.kpt_thr,
                show=False
            )
            return pose_results, vis_img
        return pose_results



class PoseProcessor:
    def __init__(
        self, pose_method, image_suffix, keypoint_suffix, pose_image_suffix, batch_size, device, save_pose_image=True
    ):
        self.image_suffix = image_suffix
        self.keypoint_suffix = keypoint_suffix
        self.pose_image_suffix = pose_image_suffix
        self.batch_size = batch_size
        assert self.batch_size == 1, "only support 1 numpy image input"
        self.device = device
        self.save_pose_image = save_pose_image
        if pose_method == "vitpose":
            cfg_path = "externals/ViTPose/configs/animal/2d_kpt_sview_rgb_img/topdown_heatmap/apt36k/ViTPose_huge_apt36k_256x192.py"
            ckpt_path = "externals/ViTPose/ckpt/apt36k.pth"
            self.model = ViTPose(
                cfg_path=cfg_path, ckpt_path=ckpt_path, device=device, return_pose_image=save_pose_image
            )
        else:
            raise NotImplementedError

    def run_track(self, track_dir):
        dataloader = DataLoader(
            PoseDataset(track_dir, self.image_suffix, self.keypoint_suffix, self.pose_image_suffix),
            batch_size=self.batch_size, shuffle=True, pin_memory=True
        )
        for batch in tqdm(dataloader):
            images, pose_paths, pose_image_paths = batch
            if all([os.path.exists(p) for p in pose_image_paths]):
                print(f"Skip {pose_paths}")
                continue
            images = images.squeeze().cpu().numpy()
            result = self.model(images)
            pose_image = None
            if self.save_pose_image:
                pose_result, pose_image = result
            else:
                pose_result = result
            keypoints = pose_result[0]["keypoints"]
            np.savetxt(pose_paths[0], keypoints, fmt="%.6f")
            if self.save_pose_image:
                assert pose_image is not None
                cv2.imwrite(pose_image_paths[0], pose_image)


class PoseDataset(Dataset):
    def __init__(self, data_dir, image_suffix, keypoint_suffix, pose_image_suffix):
        temp_image_paths = list(glob(f"{str(data_dir).rstrip('/')}/**/*{image_suffix}", recursive=True))
        temp_pose_paths = [str(path).replace(image_suffix, keypoint_suffix) for path in temp_image_paths]
        temp_pose_image_paths = [
            str(path).replace(image_suffix, pose_image_suffix) for path in temp_image_paths
        ]
        assert len(temp_image_paths) == len(temp_pose_paths) == len(temp_pose_image_paths)
        self.all_image_paths, self.all_pose_paths, self.all_pose_image_paths = [], [], []
        for image_path, pose_path, pose_image_path in zip(temp_image_paths, temp_pose_paths, temp_pose_image_paths):
            if not os.path.exists(pose_path):
                self.all_image_paths.append(image_path)
                self.all_pose_paths.append(pose_path)
                self.all_pose_image_paths.append(pose_image_path)
        assert len(self.all_image_paths) == len(self.all_pose_paths) == len(self.all_pose_image_paths)
        if len(self.all_image_paths) == 0:
            print("All images already processed")
            exit()

    def __len__(self):
        return len(self.all_image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(str(self.all_image_paths[idx]))
        return image, self.all_pose_paths[idx], self.all_pose_image_paths[idx]
