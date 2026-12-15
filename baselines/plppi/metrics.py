"""PLPPI journal metrics on the calibrated, rigid FairBench trajectories."""

import torch

from geometry import ScanPrediction, global_from_labels, local_from_global


@torch.no_grad()
def paper_metrics(prediction, tool_to_world, height=480, width=640):
    """DE and FE use the full image corners. FD uses the final slice center."""
    pred_global = prediction.image_global()
    labels = torch.as_tensor(tool_to_world).to(pred_global)
    reference = ScanPrediction(global_from_labels(labels), prediction.pixel_to_mm,
                               prediction.image_mm_to_tool)
    true_global = reference.image_global()
    pred_local = local_from_global(pred_global)
    true_local = local_from_global(true_global)
    points = pred_global.new_tensor([
        [1, width, 1, width, (width + 1) / 2],
        [1, 1, height, height, (height + 1) / 2],
        [0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1],
    ])
    points_mm = prediction.pixel_to_mm @ points
    global_delta = ((pred_global[1:] - true_global[1:]) @ points_mm)[:, :3]
    local_delta = ((pred_local - true_local) @ points_mm)[:, :3]
    normal_delta = local_delta[:, 2, -1]
    return {
        'DE': global_delta[:, :, :4].norm(dim=1).mean().item(),
        'FD': global_delta[-1, :, -1].norm().item(),
        'FE': local_delta[:, :, :4].norm(dim=1).mean().item(),
        'elevational_RMSE_mm': normal_delta.square().mean().sqrt().item(),
    }
