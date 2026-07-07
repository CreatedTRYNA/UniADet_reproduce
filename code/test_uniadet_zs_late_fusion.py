import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from UniADet_lib import UniADetZeroShotLateFusion, get_backbone_data_config, load_backbone
from utils.logger import get_logger
from utils.transforms import get_transform
from utils.uniadet_eval import evaluate_uniadet_model


class ImageScoreModeWrapper(torch.nn.Module):
    def __init__(self, model, image_score_mode, score_fusion_weight, gaussian_sigma=0.0, map_score_topk_ratio=0.01):
        super().__init__()
        self.model = model
        self.image_score_mode = image_score_mode
        self.score_fusion_weight = float(score_fusion_weight)
        self.gaussian_sigma = float(gaussian_sigma)
        self.map_score_topk_ratio = float(map_score_topk_ratio)

    def _smooth_map(self, anomaly_map):
        if self.gaussian_sigma <= 0:
            return anomaly_map
        sigma = self.gaussian_sigma
        radius = max(int(np.ceil(4.0 * sigma)), 1)
        coords = torch.arange(-radius, radius + 1, device=anomaly_map.device, dtype=anomaly_map.dtype)
        kernel_1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d).view(1, 1, 2 * radius + 1, 2 * radius + 1)
        padded_map = F.pad(anomaly_map.unsqueeze(1), pad=(radius, radius, radius, radius), mode="reflect")
        return F.conv2d(padded_map, kernel_2d).squeeze(1)

    def forward(self, image):
        outputs = dict(self.model(image))
        outputs["anomaly_map"] = self._smooth_map(outputs["anomaly_map"])
        flat_map = outputs["anomaly_map"].flatten(1)
        cls_score = outputs["cls_score"]
        if self.image_score_mode in ("paper", "late_fuse_max"):
            map_score = flat_map.amax(dim=1)
            outputs["map_score"] = map_score
            outputs["image_score"] = (1.0 - self.score_fusion_weight) * cls_score + self.score_fusion_weight * map_score
        elif self.image_score_mode == "late_fuse_topk_mean":
            k = max(1, int(np.ceil(flat_map.shape[1] * self.map_score_topk_ratio)))
            map_score = torch.topk(flat_map, k, dim=1).values.mean(dim=1)
            outputs["map_score"] = map_score
            outputs["image_score"] = (1.0 - self.score_fusion_weight) * cls_score + self.score_fusion_weight * map_score
        elif self.image_score_mode == "late_fuse_mean":
            map_score = flat_map.mean(dim=1)
            outputs["map_score"] = map_score
            outputs["image_score"] = (1.0 - self.score_fusion_weight) * cls_score + self.score_fusion_weight * map_score
        elif self.image_score_mode in ("map_final_mean", "final_mean"):
            outputs["image_score"] = flat_map.mean(dim=1)
        else:
            raise ValueError(f"Unsupported image_score_mode: {self.image_score_mode}")
        return outputs


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"


def load_model_from_checkpoint(checkpoint_path, device, image_score_mode, gaussian_sigma, map_score_topk_ratio):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    backbone = load_backbone(checkpoint["backbone"], device=device, image_size=checkpoint["image_size"])
    model = UniADetZeroShotLateFusion(
        backbone=backbone,
        feature_layers=checkpoint["features_list"],
        image_size=checkpoint["image_size"],
        temperature=checkpoint.get("temperature", 0.07),
        score_fusion_weight=checkpoint.get("score_fusion_weight", 0.5),
        map_score_mode=checkpoint.get("map_score_mode", "max"),
        map_score_topk_ratio=checkpoint.get("map_score_topk_ratio", 0.01),
    ).to(device)
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    model.eval()
    model = ImageScoreModeWrapper(model, image_score_mode, checkpoint.get("score_fusion_weight", 0.5), gaussian_sigma, map_score_topk_ratio).to(device).eval()
    return model, checkpoint, missing, unexpected


def write_metrics_json(path, args, checkpoint, metric_summary, missing, unexpected):
    if not path:
        return
    payload = {
        "args": vars(args),
        "checkpoint": {
            "path": args.checkpoint_path,
            "backbone": checkpoint.get("backbone"),
            "features_list": checkpoint.get("features_list"),
            "image_size": checkpoint.get("image_size"),
            "epoch": checkpoint.get("epoch"),
            "fusion_mode": checkpoint.get("fusion_mode"),
            "map_score_mode": checkpoint.get("map_score_mode"),
            "map_score_topk_ratio": checkpoint.get("map_score_topk_ratio"),
            "final_seg_loss_weight": checkpoint.get("final_seg_loss_weight"),
            "best_metric_name": checkpoint.get("best_metric_name"),
            "best_metric_value": checkpoint.get("best_metric_value"),
            "best_metric_epoch": checkpoint.get("best_metric_epoch"),
        },
        "load_info": {"missing_keys": list(missing), "unexpected_keys": list(unexpected)},
        "metrics": metric_summary,
    }
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)


def test(args):
    logger = get_logger(args.save_path)
    device = torch.device(args.device)
    model, checkpoint, missing, unexpected = load_model_from_checkpoint(
        args.checkpoint_path,
        device,
        args.image_score_mode,
        args.gaussian_sigma,
        args.map_score_topk_ratio,
    )
    args.image_size = checkpoint["image_size"]
    backbone_cfg = get_backbone_data_config(checkpoint["backbone"], image_size=args.image_size)
    preprocess, target_transform = get_transform(args, mean=backbone_cfg["mean"], std=backbone_cfg["std"])
    logger.info(
        "UniADet clean test | checkpoint: %s | image_score_mode: %s | topk_ratio: %.4f | gaussian_sigma: %.2f",
        args.checkpoint_path,
        args.image_score_mode,
        args.map_score_topk_ratio,
        args.gaussian_sigma,
    )
    logger.info("Missing keys: %s", missing)
    logger.info("Unexpected keys: %s", unexpected)
    metric_summary = evaluate_uniadet_model(
        model=model,
        dataset_root=args.test_data_path,
        dataset_name=args.test_dataset,
        preprocess=preprocess,
        target_transform=target_transform,
        device=device,
        logger=logger,
        data_mode=args.data_mode,
        num_workers=args.num_workers,
        desc="UniADet clean test",
        compute_original_size_metrics=args.eval_original_size,
    )
    write_metrics_json(args.metrics_json, args, checkpoint, metric_summary, missing, unexpected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("UniADet Clean Zero-Shot Test", add_help=True)
    parser.add_argument("--test_data_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, default="./test_results_uniadet_clean")
    parser.add_argument("--test_dataset", type=str, required=True)
    parser.add_argument("--data_mode", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--metrics_json", type=str, default=None)
    parser.add_argument(
        "--image_score_mode",
        type=str,
        default="late_fuse_max",
        choices=["paper", "late_fuse_max", "late_fuse_topk_mean", "late_fuse_mean", "map_final_mean", "final_mean"],
    )
    parser.add_argument("--map_score_topk_ratio", type=float, default=0.01)
    parser.add_argument("--gaussian_sigma", type=float, default=0.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--eval_original_size", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    setup_seed(args.seed)
    test(args)
