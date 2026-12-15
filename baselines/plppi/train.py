"""Train the journal PLPPI adaptation with the shared FairBench trainer."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from datasets.longterm import LongTermDataset
from geometry import calibration_tensors
from training import run_training, seed_all, select_device

from .models import build_model, motion_matrices, motion_parameters


def pearson_loss(prediction, target):
    x = prediction - prediction.mean(dim=1, keepdim=True)
    y = target - target.mean(dim=1, keepdim=True)
    correlation = F.cosine_similarity(x, y, dim=1, eps=1e-6)
    valid = y.norm(dim=1) > 1e-6
    return ((1 - correlation) * valid).sum() / valid.sum().clamp_min(1)


def triplet_ranking_loss(embedding, target, margin):
    """Equations 4–6, with every untied comparison in the physical batch."""
    feature_squared = torch.cdist(embedding, embedding).square()
    motion_squared = torch.cdist(target.flatten(1), target.flatten(1)).square()
    direction = (motion_squared[:, :, None] - motion_squared[:, None, :]).sign()
    indices = torch.arange(len(embedding), device=embedding.device)
    anchor, left, right = indices[:, None, None], indices[None, :, None], indices[None, None, :]
    valid = (left < right) & (anchor != left) & (anchor != right) & (direction != 0)
    feature_difference = feature_squared[:, :, None] - feature_squared[:, None, :]
    penalties = F.relu(margin - direction * feature_difference)
    return (penalties * valid).sum() / valid.sum().clamp_min(1)


def objective(model, batch, spatial, corners_mm, config, device):
    frames = batch["frames"].to(device)
    poses = batch["tforms"].to(device, dtype=torch.float64)
    relative_tool = torch.linalg.solve(poses[:, :-1], poses[:, 1:])
    image_motion = torch.linalg.solve(spatial, relative_tool @ spatial)
    target = motion_parameters(image_motion).float()
    prediction, embedding = model(frames)
    prediction, embedding = prediction.float(), embedding.float()
    # Regress rotations in equivalent displacement units while leaving the
    # exposed trajectory representation in radians and millimetres.
    rotation_scale = config.get("rotation_scale_mm_per_rad", 1.0)
    parameter_scale = target.new_tensor([rotation_scale] * 3 + [1.0] * 3)
    scaled_target = target * parameter_scale
    mse = F.mse_loss(prediction * parameter_scale, scaled_target)
    correlation = pearson_loss(prediction, target)
    ranking = triplet_ranking_loss(embedding, scaled_target, config["margin"])
    loss = (config["mse_weight"] * mse + config["correlation_weight"] * correlation
            + config["ranking_weight"] * ranking)
    with torch.no_grad():
        pred_points = motion_matrices(prediction).double() @ corners_mm
        label_points = image_motion @ corners_mm
        distance = (pred_points[..., :3, :] - label_points[..., :3, :]).norm(dim=-2)
    return loss, {"MSE": mse, "COR": correlation, "TRL": ranking,
                  "distance_mm": distance.mean(), "selection_distance_mm": distance[:, 0].mean()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="baselines/plppi/configs/fairbench_v1.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output")
    parser.add_argument("--resume", default="")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--val-steps", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    config["method"] = "plppi"
    if args.epochs is not None:
        config["epochs"] = args.epochs
    seed_all(config["seed"])
    device = select_device(args.device)
    torch.set_num_threads(args.cpu_threads)
    root = Path(config["root"])
    height, width = config["height"], config["width"]
    pixel, spatial = calibration_tensors(root / "calib_matrix.csv", device, torch.float64)
    corners = pixel.new_tensor([[1, 640, 1, 640], [1, 1, 480, 480], [0] * 4, [1] * 4])
    corners_mm = pixel @ corners
    model = build_model(config).to(device)
    data_args = dict(preprocessed=config["preprocessed"], num_samples=config["num_samples"],
                     sample_range=config["sample_range"], size=(height, width),
                     seed=config["seed"], val_windows=config["val_windows"],
                     frame_cache=config["frame_cache"])
    train = LongTermDataset(root, "train", **data_args)
    val = LongTermDataset(root, "val", **data_args)
    workers = config["workers"] if args.workers is None else args.workers
    run_training(model, train, val, lambda m, batch: objective(m, batch, spatial, corners_mm, config, device),
                 config, device, args.output or config["output"], config["epochs"],
                 config["batch_size"], config["lr"], workers, args.resume,
                 args.steps, args.val_steps, config["weight_decay"])


if __name__ == "__main__":
    main()
