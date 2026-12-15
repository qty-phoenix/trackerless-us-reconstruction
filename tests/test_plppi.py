import torch

from baselines.plppi.metrics import paper_metrics
from baselines.plppi.models import build_model, correlation_volume, motion_matrices, motion_parameters
from baselines.plppi.train import triplet_ranking_loss


def test_consecutive_plppi_decodes_scaled_rotation_and_preserves_legacy_weights():
    config = {'model': 'plppi_journal', 'num_samples': 4, 'patch_size': 3}
    legacy = build_model(config).eval()
    config.update(model='plppi_journal_consecutive', sample_range=4, rotation_scale_mm_per_rad=52.3)
    repaired = build_model(config).eval()
    repaired.load_state_dict(legacy.state_dict(), strict=True)
    frames = torch.zeros(1, 4, 64, 64)
    with torch.no_grad():
        old_motion, _ = legacy(frames)
        new_motion, _ = repaired(frames)
    torch.testing.assert_close(new_motion[..., :3] * 52.3, old_motion[..., :3])
    torch.testing.assert_close(new_motion[..., 3:], old_motion[..., 3:])
from geometry import ScanPrediction


def test_correlation_volume_matches_signed_offsets_and_gradients():
    left = torch.arange(1., 13.).reshape(1, 2, 2, 3).requires_grad_()
    right = left.detach().flip(-1).requires_grad_()
    observed = correlation_volume(left, right, 3).reshape(3, 3, 2, 3)
    padded = torch.nn.functional.pad(right, (1, 1, 1, 1))
    reference = torch.stack([
        (left * padded[:, :, y:y + 2, x:x + 3]).sum(dim=1).squeeze(0)
        for y in range(3) for x in range(3)
    ]).reshape_as(observed)
    torch.testing.assert_close(observed, reference)
    weights = torch.arange(1., observed.numel() + 1).reshape_as(observed)
    actual_grads = torch.autograd.grad((observed * weights).sum(), (left, right))
    expected_grads = torch.autograd.grad((reference * weights).sum(), (left, right))
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected)


def test_plppi_motion_order_and_paper_metrics():
    step = torch.tensor([.2, -.1, .05, 0., 0., 2.], dtype=torch.float64)
    torch.testing.assert_close(motion_parameters(motion_matrices(step)), step)
    poses = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
    estimates = poses.clone()
    estimates[:, 2, 3] = torch.tensor([0., 2., 4.])
    prediction = ScanPrediction(estimates, poses[0], poses[0])
    assert paper_metrics(prediction, poses) == {
        'DE': 3., 'FD': 4., 'FE': 2., 'elevational_RMSE_mm': 2.,
    }


def test_triplet_ranking_prefers_correct_order():
    motion = torch.tensor([[0.], [1.], [3.]])
    assert triplet_ranking_loss(motion, motion, .2).item() == 0
    assert triplet_ranking_loss(motion[[0, 2, 1]], motion, .2).item() > 0
