import json
import inspect
from pathlib import Path
import tempfile
import unittest
import h5py
import numpy as np
import torch
from geometry import (ScanPrediction, image_points, landmark_ddfs, score_scan,
                      global_from_labels, local_from_global)
from inference import moglo_window_transforms, stitch_window_edges, stitch_windows
from datasets.longterm import LongTermDataset
from baselines.nr_rec_fus.datasets.nr_rec_dataset import NRRecDataset
from baselines.nr_rec_fus.models.rigid_pose import se3_from_vec
from baselines.nr_rec_fus.models.nr_rec_fus import NRRecFUS
from baselines.nr_rec_fus.models.volume import splat, volume_bounds, bending_energy
from baselines.nr_rec_fus.train import loss_and_metrics
from models_longterm import LongTermEfficientNet, relative_tool_transforms
from training import run_training, seed_all
from baselines.moglo_net.models import MoGLoNet
from baselines.recon.models import (RecON, chain_relative, dof_to_matrix,
                                    matrix_to_dof, pair_inputs)
from baselines.dc2_net.models import DC2Net
from baselines.dc2_net.train import margin_ranking_loss, pearson_case_loss
from baselines.two_frame_cnn.models import TwoFrameCNN
from baselines.two_frame_cnn.dataset import TwoFrameDataset
from baselines.two_frame_cnn.train import motion_labels as two_frame_motion_labels
from baselines.ultranba.models import BARFField, PoseCorrections, se3_exp as ultranba_se3_exp
from baselines.ultranba.refine import (UltraNBAConfig, UltraNBARefiner,
                                      apply_pose_corrections)
from baselines.ultranba.rendering import linear_probe_rays, render_acoustic
from baselines.gau_nerf.models import (GAUField, GAUPoseCorrections,
                                       GeometryAwareGradient, pose_delta)
from baselines.gau_nerf.refine import (GAUNeRFConfig, GAUNeRFRefiner,
                                      apply_pose_corrections as apply_gau_corrections)
from baselines.gau_nerf.rendering import (SeparablePSF, linear_probe_points,
                                         render_acoustic as render_gau_acoustic)
from baselines.pose_refinement import SmoothPoseTable, temporal_pose_losses


class GeometryTests(unittest.TestCase):
    def test_official_pixels_calibration_landmark_index_and_direction(self):
        points = image_points(2, 3)
        torch.testing.assert_close(points[:2], torch.tensor([[1., 2., 3., 1., 2., 3.], [1., 1., 1., 2., 2., 2.]], dtype=torch.float64))
        # Nontrivial spatial calibration: image x maps to tool y.
        c = torch.tensor([[0., -1., 0., 7.], [1., 0., 0., -3.], [0., 0., 1., 2.], [0., 0., 0., 1.]], dtype=torch.float64)
        s = torch.diag(torch.tensor([.2, .3, 1., 1.], dtype=torch.float64))
        g = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
        g[1, 1, 3], g[2, 1, 3] = 2, 5
        prediction = ScanPrediction(g, s, c)
        gl, ll = landmark_ddfs(prediction, np.array([[1, 2, 1], [2, 3, 2]]))
        torch.testing.assert_close(gl, torch.tensor([[2., 5.], [0., 0.], [0., 0.]], dtype=torch.float64))
        torch.testing.assert_close(ll, torch.tensor([[2., 3.], [0., 0.], [0., 0.]], dtype=torch.float64))
        # Identity ground truth: mean global displacement 3.5, local 2.5 mm.
        metrics = score_scan(prediction, torch.eye(4).repeat(3, 1, 1), [[1, 2, 1], [2, 3, 2]], 2, 3, 2)
        self.assertEqual(metrics, {'GPE': 3.5, 'GLE': 3.5, 'LPE': 2.5, 'LLE': 2.5})

    def test_noncommuting_rotations_and_chunk_invariance(self):
        params = torch.tensor([[0., 0., 0., 0., 0., 0.], [1., 2., 3., .3, -.2, .1], [-2., 1., 4., -.1, .4, .2]], dtype=torch.float64)
        labels = se3_from_vec(params)
        global_t = global_from_labels(labels)
        torch.testing.assert_close(local_from_global(global_t), torch.linalg.inv(labels[:-1]) @ labels[1:])
        prediction = ScanPrediction(global_t, torch.eye(4, dtype=torch.float64), labels[1])
        a = score_scan(prediction, labels, [[1, 2, 1], [2, 3, 2]], 2, 3, 1)
        b = score_scan(prediction, labels, [[1, 2, 1], [2, 3, 2]], 2, 3, 20)
        self.assertEqual(a, b)
        self.assertTrue(all(v == 0 for v in a.values()))
        # Released official landmarks can contain frame 0. The official
        # converter indexes its N-1 transform array at frame_id-1, so 0 maps
        # to the final transform rather than being rejected.
        zero = landmark_ddfs(prediction, [[0, 1, 1]])
        final = landmark_ddfs(prediction, [[2, 1, 1]])
        for actual, expected in zip(zero, final):
            torch.testing.assert_close(actual, expected)
        with self.assertRaises(ValueError):
            landmark_ddfs(prediction, [[-1, 1, 1]])
        with self.assertRaises(ValueError):
            landmark_ddfs(prediction, [[3, 1, 1]])

    def test_stitch_tail_short_and_rotations(self):
        for n in (2, 4, 5, 7, 8, 11):
            params = torch.zeros(n, 6, dtype=torch.float64)
            params[:, 0] = torch.arange(n)
            params[:, 5] = torch.arange(n) * .12
            expected = se3_from_vec(params)
            calls = []
            def predict(start, stop):
                calls.append((start, stop))
                return torch.linalg.inv(expected[start]) @ expected[start:stop]
            actual = stitch_windows(n, 4, predict)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(calls[-1][1], n)

    def test_overlapping_edge_fusion_recovers_oracle_and_covers_tail(self):
        for n in (2, 4, 5, 7, 8, 11):
            params = torch.zeros(n, 6, dtype=torch.float64)
            params[:, :3] = torch.arange(n, dtype=torch.float64)[:, None] * torch.tensor([1., -.2, .3])
            params[:, 3:] = torch.arange(n, dtype=torch.float64)[:, None] * torch.tensor([.02, -.03, .05])
            expected = se3_from_vec(params)
            calls = []
            def predict(start, stop):
                calls.append((start, stop))
                relative = torch.linalg.inv(expected[start]) @ expected[start:stop]
                return torch.stack((relative, relative))
            actual = stitch_window_edges(n, 4, predict, stride=2)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
            self.assertEqual(calls[-1][1], n)

    def test_edge_fusion_averages_pose9_and_is_deterministic(self):
        from baselines.cat_flow.models import matrix_to_pose9, pose9_to_matrix

        edge_a = se3_from_vec(torch.tensor([[1., 0., 0., 0., 0., .1]], dtype=torch.float64))[0]
        edge_b = se3_from_vec(torch.tensor([[3., 0., 0., 0., 0., .3]], dtype=torch.float64))[0]
        identity = torch.eye(4, dtype=torch.float64)
        calls = []
        def predict(start, stop):
            calls.append((start, stop))
            edge = edge_a if len(calls) == 1 else edge_b
            relative = [identity]
            for _ in range(start + 1, stop):
                relative.append(relative[-1] @ edge)
            return torch.stack(relative)
        first = stitch_window_edges(5, 4, predict, stride=2)
        expected_middle = pose9_to_matrix(
            (matrix_to_pose9(edge_a) + matrix_to_pose9(edge_b)) / 2)
        torch.testing.assert_close(torch.linalg.inv(first[2]) @ first[3], expected_middle)
        calls.clear()
        second = stitch_window_edges(5, 4, predict, stride=2)
        torch.testing.assert_close(first, second)

    def test_edge_fusion_rejects_uncovered_stride(self):
        with self.assertRaises(ValueError):
            stitch_window_edges(8, 4, lambda start, stop: torch.eye(4).repeat(stop-start, 1, 1), 4)

    def test_moglo_adjacent_image_motion_becomes_window_first_tool_motion(self):
        motion = torch.tensor([[1., 0., 0., 0., 0., .25],
                               [0., 2., 0., .15, 0., 0.],
                               [-1., 0., 3., 0., -.2, 0.]], dtype=torch.float64)
        adjacent = se3_from_vec(motion)
        expected_image = torch.stack((torch.eye(4, dtype=torch.float64),
                                      adjacent[0],
                                      adjacent[0] @ adjacent[1],
                                      adjacent[0] @ adjacent[1] @ adjacent[2]))
        # Nonidentity image-to-tool calibration makes a missing conjugation visible.
        spatial = torch.tensor([[0., -1., 0., 7.],
                                [1., 0., 0., -3.],
                                [0., 0., 1., 2.],
                                [0., 0., 0., 1.]], dtype=torch.float64)
        expected_tool = spatial @ expected_image @ torch.linalg.inv(spatial)
        actual = moglo_window_transforms(motion, spatial)
        torch.testing.assert_close(actual, expected_tool)
        torch.testing.assert_close(actual[0], torch.eye(4, dtype=torch.float64))

    def test_nonrigid_identity_anchor_and_zero_field_reduction(self):
        eye = torch.eye(4, dtype=torch.float64)
        g = eye.repeat(3, 1, 1)
        g[1, 0, 3], g[2, 0, 3] = 1, 2
        bounds = (torch.tensor([[-10., -10., -10.]]), torch.tensor([[10., 10., 10.]]))
        field = torch.zeros(1, 3, 8, 8, 8)
        p = image_points(2, 3)
        rigid = ScanPrediction(g, eye, eye)
        refined = ScanPrediction(g, eye, eye, field, bounds)
        torch.testing.assert_close(refined.positions(0, p), p[:3])
        for local in (False, True):
            torch.testing.assert_close(refined.displacement(2, p, local), rigid.displacement(2, p, local))
        # d_x(x)=0.1*x: first plane stays fixed; x translation grows 10%.
        field[:, 0] = torch.linspace(-1, 1, 8)[None, None, :]
        torch.testing.assert_close(refined.positions(0, p), p[:3])
        expected = torch.zeros(3, 6, dtype=torch.float64)
        expected[0] = 2.2
        torch.testing.assert_close(refined.displacement(2, p), expected, atol=1e-6, rtol=1e-6)
        for chunk in (1, 6):
            metrics = score_scan(refined, eye.repeat(3, 1, 1), [[1, 1, 1], [2, 3, 2]], 2, 3, chunk)
            for key in ('GPE', 'GLE'):
                self.assertAlmostEqual(metrics[key], 1.65, places=6)
            for key in ('LPE', 'LLE'):
                self.assertAlmostEqual(metrics[key], 1.1, places=6)


class TrainingTests(unittest.TestCase):
    def test_gau_nerf_anchor_calibration_and_no_label_interface(self):
        spatial = torch.tensor([[0., -1., 0., 7.], [1., 0., 0., -3.],
                                [0., 0., 1., 2.], [0., 0., 0., 1.]], dtype=torch.float64)
        tool = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
        tool[1, 0, 3], tool[2, 1, 3] = 2, 4
        initializer = ScanPrediction(tool, torch.diag(torch.tensor(
            [.2, .3, 1., 1.], dtype=torch.float64)), spatial)
        zero = torch.zeros(3, 6, dtype=torch.float64)
        reduced = apply_gau_corrections(initializer, zero)
        torch.testing.assert_close(reduced.tool_global, initializer.tool_global)
        correction = zero.clone()
        correction[1, 3] = 1
        refined = apply_gau_corrections(initializer, correction)
        torch.testing.assert_close(refined.tool_global[0], initializer.tool_global[0])
        self.assertFalse(torch.allclose(refined.tool_global[1], initializer.tool_global[1]))
        poses = GAUPoseCorrections(3)
        torch.testing.assert_close(poses.all_values()[0], torch.zeros(6))
        self.assertNotIn('target', inspect.signature(GAUNeRFRefiner.refine).parameters)

    def test_gau_nerf_gradient_schedule_and_pose_only_hook(self):
        smoother = GeometryAwareGradient(10, .4)
        self.assertEqual([smoother.weight(i) for i in (0, 3, 4, 10)], [0., 0., .4, 1.])
        torch.testing.assert_close(smoother.transform(torch.tensor([2.]), 0), torch.tensor([2.]))
        torch.testing.assert_close(smoother.transform(torch.tensor([6.]), 1), torch.tensor([4.]))
        torch.testing.assert_close(smoother.transform(torch.tensor([10.]), 5), torch.tensor([9.]))
        # The coordinate hook changes the pose path but not the direct field-parameter path.
        smoother = GeometryAwareGradient(10, .4)
        smoother.previous[None] = torch.tensor([2.])
        pose = torch.tensor([3.], requires_grad=True)
        field_weight = torch.tensor([5.], requires_grad=True)
        coordinates = smoother.attach(pose * 1, 1)
        (coordinates * field_weight).sum().backward()
        self.assertEqual(pose.grad.item(), 3.5)  # average of current 5 and previous 2
        self.assertEqual(field_weight.grad.item(), 3.)

        keyed = GeometryAwareGradient(10, .4)
        keyed.transform(torch.tensor([2.]), 0, key=3)
        # A different frame must not inherit frame 3's gradient.
        torch.testing.assert_close(keyed.transform(torch.tensor([8.]), 1, key=4),
                                   torch.tensor([8.]))
        torch.testing.assert_close(keyed.transform(torch.tensor([6.]), 1, key=3),
                                   torch.tensor([4.]))

    def test_smooth_pose_controls_regularization_and_projection(self):
        table = SmoothPoseTable(9, control_stride=4)
        self.assertEqual(table.num_controls, 3)
        with torch.no_grad():
            table.rotation[:] = torch.tensor([[.1, 0., 0.], [.2, 0., 0.]])
            table.translation[:] = torch.tensor([[1., 0., 0.], [2., 0., 0.]])
        values = table.all_values()
        torch.testing.assert_close(values[0], torch.zeros(6))
        torch.testing.assert_close(values[4], torch.tensor([.1, 0., 0., 1., 0., 0.]))
        torch.testing.assert_close(values[8], torch.tensor([.2, 0., 0., 2., 0., 0.]))
        losses = temporal_pose_losses(values, rotation_scale_mm=10.)
        self.assertLess(float(losses['pose_acceleration']), 1e-10)
        table.project_(max_rotation_deg=1., max_translation_mm=.5)
        self.assertLessEqual(float(torch.linalg.vector_norm(table.rotation, dim=-1).max()),
                             np.deg2rad(1.) + 1e-7)
        self.assertLessEqual(float(torch.linalg.vector_norm(table.translation, dim=-1).max()),
                             .5 + 1e-7)

    def test_gau_nerf_paper_rotation_parameterization_gradients(self):
        value = torch.zeros(1, 6, requires_grad=True)
        matrix = pose_delta(value)
        torch.testing.assert_close(matrix[0], torch.eye(4))
        (matrix[0, 0, 1] + matrix[0, 0, 3]).backward()
        self.assertAlmostEqual(value.grad[0, 2].item(), 1.)
        self.assertAlmostEqual(value.grad[0, 3].item(), 1.)

    def test_gau_nerf_psf_renderer_and_tiny_loss_decrease(self):
        torch.manual_seed(3)
        field = GAUField(depth=2, width=16, frequencies=2, c2f=(.1, .5))
        psf = SeparablePSF(8, 8)
        expected = torch.tensor([[.0751136, .1238414, .0751136],
                                 [.1238414, .2041799, .1238414],
                                 [.0751136, .1238414, .0751136]])
        torch.testing.assert_close(psf.kernel_at(4, 4), expected, atol=1e-5, rtol=1e-5)
        points = linear_probe_points(torch.eye(4), torch.diag(torch.tensor(
            [.5, .75, 1., 1.])), 8, 8)
        rendered = render_gau_acoustic(field, points, psf, stochastic=False)
        self.assertEqual(rendered['intensity_map'].shape, (8, 8))
        rendered['intensity_map'].mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in [*field.parameters(), *psf.parameters()]))
        frames = np.full((3, 8, 8), 128, dtype=np.uint8)
        scale = torch.diag(torch.tensor([.5, .75, 1., 1.], dtype=torch.float64))
        initializer = ScanPrediction(torch.eye(4, dtype=torch.float64).repeat(3, 1, 1),
                                     scale, torch.eye(4, dtype=torch.float64))
        config = GAUNeRFConfig(steps=20, height=8, width=8, source_height=8,
                               source_width=8, network_depth=2, network_width=16,
                               frequencies=2, rays_per_update=64, learning_rate=.005,
                               weight_decay=0, stochastic_masks=False, log_every=20,
                               pose_control_stride=0,
                               acceptance_monitor_frames=3,
                               minimum_relative_pose_improvement=0.,
                               pose_application_enabled=False)
        refined, diagnostics = GAUNeRFRefiner(config, 'cpu', 4).refine(frames, initializer)
        self.assertLess(diagnostics['last_loss'], diagnostics['first_loss'])
        self.assertLess(diagnostics['final_monitor_loss'], diagnostics['initial_monitor_loss'])
        torch.testing.assert_close(refined.tool_global, initializer.tool_global,
                                   rtol=0, atol=0)
        self.assertFalse(diagnostics['acceptance']['accepted'])
        self.assertTrue(diagnostics['acceptance']['photometric_gate_accepted'])
        self.assertFalse(diagnostics['acceptance']['application_enabled'])
        self.assertEqual(diagnostics['acceptance']['decision_reason'],
                         'disabled_by_validation_observability_audit')
        self.assertEqual(diagnostics['resolved_pose_control_stride'], 2)
        self.assertEqual(diagnostics['optimized_correction'].shape, (3, 6))
        self.assertTrue(torch.isfinite(refined.tool_global).all())

    def test_ultranba_pose_anchor_calibration_and_zero_reduction(self):
        spatial = torch.tensor([[0., -1., 0., 7.], [1., 0., 0., -3.],
                                [0., 0., 1., 2.], [0., 0., 0., 1.]], dtype=torch.float64)
        tool = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
        tool[1, 0, 3], tool[2, 1, 3] = 2, 4
        initializer = ScanPrediction(tool, torch.diag(torch.tensor(
            [.2, .3, 1., 1.], dtype=torch.float64)), spatial)
        zero = torch.zeros(3, 6, dtype=torch.float64)
        reduced = apply_pose_corrections(initializer, zero)
        torch.testing.assert_close(reduced.tool_global, initializer.tool_global)
        correction = zero.clone()
        correction[1, 3] = 1
        refined = apply_pose_corrections(initializer, correction)
        torch.testing.assert_close(refined.tool_global[0], initializer.tool_global[0])
        self.assertFalse(torch.allclose(refined.tool_global[1], initializer.tool_global[1]))
        poses = PoseCorrections(3)
        torch.testing.assert_close(poses.all_values()[0], torch.zeros(6))
        self.assertNotIn('target', inspect.signature(UltraNBARefiner.refine).parameters)

    def test_ultranba_field_renderer_and_tiny_loss_decrease(self):
        torch.manual_seed(3)
        field = BARFField(depth=2, width=16, frequencies=2, c2f=(.1, .5))
        transform = torch.eye(4)
        scale = torch.diag(torch.tensor([.5, .75, 1., 1.]))
        origins, directions, depth = linear_probe_rays(transform, scale, 8, 8)
        rendered = render_acoustic(field, origins, directions, depth, 8,
                                   stochastic_scatter=False)
        self.assertEqual(rendered['intensity_map'].shape, (8, 8))
        rendered['intensity_map'].mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in field.parameters()))
        frames = np.full((3, 8, 8), 128, dtype=np.uint8)
        initializer = ScanPrediction(torch.eye(4, dtype=torch.float64).repeat(3, 1, 1),
                                     scale.double(), torch.eye(4, dtype=torch.float64))
        config = UltraNBAConfig(steps=20, height=8, width=8, network_depth=2,
                                network_width=16, frequencies=2, network_lr=.005,
                                network_lr_end=.005, pose_lr=0, pose_lr_end=0,
                                source_height=8, source_width=8, ssim_weight=0,
                                stochastic_scatter=False, log_every=20,
                                pose_control_stride=0,
                                acceptance_monitor_frames=3,
                                minimum_relative_pose_improvement=0.,
                                pose_application_enabled=False)
        refined, diagnostics = UltraNBARefiner(config, 'cpu', 4).refine(frames, initializer)
        self.assertLess(diagnostics['last_loss'], diagnostics['first_loss'])
        self.assertLess(diagnostics['final_monitor_loss'], diagnostics['initial_monitor_loss'])
        torch.testing.assert_close(refined.tool_global, initializer.tool_global,
                                   rtol=0, atol=0)
        self.assertFalse(diagnostics['acceptance']['accepted'])
        self.assertTrue(diagnostics['acceptance']['photometric_gate_accepted'])
        self.assertFalse(diagnostics['acceptance']['application_enabled'])
        self.assertEqual(diagnostics['acceptance']['decision_reason'],
                         'disabled_by_validation_observability_audit')
        self.assertEqual(diagnostics['resolved_pose_control_stride'], 2)
        self.assertEqual(diagnostics['optimized_correction'].shape, (3, 6))
        self.assertTrue(torch.isfinite(refined.tool_global).all())

    def test_ultranba_se3_zero_has_rotation_and_translation_gradients(self):
        value = torch.zeros(1, 6, requires_grad=True)
        matrix = ultranba_se3_exp(value)
        torch.testing.assert_close(matrix[0], torch.eye(4))
        (matrix[0, 0, 1] + matrix[0, 0, 3]).backward()
        self.assertAlmostEqual(value.grad[0, 2].item(), -1.)
        self.assertAlmostEqual(value.grad[0, 3].item(), 1.)

    def test_recon_motion_inputs_backbone_and_composition(self):
        torch.manual_seed(0)
        motion = torch.tensor([[[1., 2., 3., .1, -.2, .3],
                                [-1., .5, 2., -.2, .1, .05]]])
        torch.testing.assert_close(matrix_to_dof(dof_to_matrix(motion)), motion,
                                   atol=1e-6, rtol=1e-6)
        chained = chain_relative(dof_to_matrix(motion))
        self.assertEqual(chained.shape, (1, 3, 4, 4))
        torch.testing.assert_close(chained[:, 0], torch.eye(4)[None])
        frames = torch.rand(1, 4, 32, 40)
        inputs = pair_inputs(frames)
        self.assertEqual(inputs.shape, (1, 3, 6, 32, 40))
        model = RecON(False).eval()
        with torch.no_grad():
            prediction, feature = model.backbone(inputs, True)
        self.assertEqual(prediction.shape, (1, 3, 6))
        self.assertEqual(feature.shape, (1, 3, 512))
        self.assertTrue(torch.isfinite(prediction).all())

    def test_moglo_net_heads_and_attention(self):
        torch.manual_seed(0)
        model = MoGLoNet(num_samples=5, base=8).eval()
        with torch.no_grad():
            predictions, embedding, attention = model(torch.rand(2, 5, 1, 120, 160))
        self.assertEqual(predictions.shape, (2, 2, 4, 6))
        self.assertEqual(embedding.shape[:2], (2, 4))
        self.assertEqual(attention.shape, (2, 4, 4))
        self.assertTrue(torch.isfinite(predictions).all())

    def test_moglo_patch_search_recovers_signed_shift_on_rectangular_input(self):
        from baselines.moglo_net.spatial import patch_correlation

        generator = torch.Generator().manual_seed(5)
        first = torch.randn(1, 4, 28, 36, generator=generator)
        second = torch.roll(first, shifts=(2, -3), dims=(-2, -1))
        scores = patch_correlation(first, second)
        self.assertEqual(scores.shape, (1, 63, 15, 15))
        self.assertEqual(scores[0, 31].argmax().item(), 9 * 15 + 4)

    def test_dc2_net_attention_and_contextual_contrastive_losses(self):
        torch.manual_seed(0)
        model = DC2Net((1, 1, 1, 1), groups=1, base_width=4).eval()
        with torch.no_grad():
            prediction, embedding, attention = model(torch.rand(2, 5, 32, 40))
        self.assertEqual(prediction.shape, (2, 6))
        self.assertEqual(embedding.shape, (2, 2048))
        self.assertEqual(attention.shape[:2], (2, 1))
        self.assertTrue(((attention >= 0) & (attention <= 1)).all())
        target = torch.tensor([[[0., 0.], [1., 1.], [2., 2.]],
                               [[2., 1.], [1., 0.], [0., -1.]]])
        self.assertLess(float(pearson_case_loss(target, target)), 1e-5)
        features = torch.tensor([[0., 0.], [1., 0.], [3., 0.]])
        labels = torch.tensor([[0., 0.], [1., 0.], [3., 0.]])
        self.assertGreaterEqual(float(margin_ranking_loss(features, labels, .25)), 0.)

    def test_two_frame_cnn_architecture_and_flip_geometry(self):
        torch.manual_seed(0)
        model = TwoFrameCNN(dropout=.25).eval()
        with torch.no_grad():
            prediction = model(torch.rand(3, 2, 128, 128))
        self.assertEqual(prediction.shape, (3, 6))
        self.assertTrue(torch.isfinite(prediction).all())
        self.assertEqual(model.fc1.in_features, 64 * 2 * 2)
        tforms = torch.eye(4).repeat(2, 2, 1, 1)
        tforms[:, 1, 0, 3] = 2
        scale = torch.diag(torch.tensor([.5, .75, 1., 1.]))
        labels = two_frame_motion_labels(tforms, torch.eye(4), scale,
                                         torch.tensor([False, True]))
        torch.testing.assert_close(labels[0], torch.tensor([2., 0., 0., 0., 0., 0.]))
        torch.testing.assert_close(labels[1], torch.tensor([-2., 0., 0., 0., 0., 0.]))

    def test_split_file_loader_fixed_validation_and_epoch_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with h5py.File(root / 'frames.h5', 'w') as f:
                f['frames'] = np.arange(30 * 8 * 8, dtype=np.uint8).reshape(30, 8, 8)
            with h5py.File(root / 'poses.h5', 'w') as f:
                f['tforms'] = np.tile(np.eye(4), (30, 1, 1))
            row = {'frames_path': 'frames.h5', 'tforms_path': 'poses.h5', 'id': '050/scan', 'subject': '050'}
            for split in ('train', 'val'):
                (root / f'{split}.jsonl').write_text(json.dumps(row) + '\n')
            for cls in (NRRecDataset, LongTermDataset):
                ds = cls(root, 'val', root, 4, 8, size=(8, 8))
                ids = [ds[i]['indices'] for i in range(len(ds))]
                ds.set_epoch(19)
                for i in range(len(ds)):
                    torch.testing.assert_close(ids[i], ds[i]['indices'])
                    self.assertEqual(ds[i]['tforms'].shape, (4, 4, 4))
                self.assertEqual(len(ds._files), 2)
                ds.close()
            train_rows = [{**row, 'id': f'050/scan_{i}'} for i in range(3)]
            (root / 'train.jsonl').write_text(''.join(json.dumps(value) + '\n'
                                                      for value in train_rows))
            packed = TwoFrameDataset(root, 'train', root, pairs_per_scan=2)
            single = TwoFrameDataset(root, 'train', root, pairs_per_scan=1)
            for virtual_epoch in range(2):
                single.set_epoch(virtual_epoch)
                for position in range(3):
                    expected = single[position]
                    actual = packed[virtual_epoch * 3 + position]
                    self.assertEqual(expected['scan_id'], actual['scan_id'])
                    for key in ('frames', 'tforms', 'indices', 'flipped'):
                        torch.testing.assert_close(expected[key], actual[key])
            packed.close()
            single.close()

    def test_rodrigues_zero_has_rotation_gradient(self):
        params = torch.zeros(1, 6, requires_grad=True)
        rotation = se3_from_vec(params)
        torch.testing.assert_close(rotation[0], torch.eye(4))
        rotation[0, 0, 1].backward()
        self.assertAlmostEqual(params.grad[0, 5].item(), -1.)
        self.assertTrue(torch.isfinite(params.grad).all())

    def test_longterm_configured_frame_count(self):
        model = LongTermEfficientNet(num_samples=4).eval()
        with torch.no_grad():
            self.assertEqual(model(torch.rand(1, 4, 32, 32)).shape, (1, 6, 6))
        self.assertEqual(relative_tool_transforms(torch.eye(4).repeat(1, 4, 1, 1)).shape, (1, 6, 4, 4))

    def test_trilinear_splat_conserves_mass_and_point_gradient(self):
        points = torch.tensor([[[[.25], [.5], [.75]]]], requires_grad=True)
        bounds = (torch.zeros(1, 3), torch.ones(1, 3))
        sums, weights = splat(points, torch.ones(1, 1, 1, 1) * .7, bounds, (4, 4, 4), True)
        self.assertAlmostEqual(weights.sum().item(), 1.)
        self.assertAlmostEqual(sums.sum().item(), .7, places=6)
        (sums * torch.arange(4)[None, None, None, None, :]).sum().backward()
        self.assertGreater(points.grad.abs().sum().item(), 0)

    def test_nr_geometry_and_registration_are_coupled(self):
        torch.manual_seed(0)
        model = NRRecFUS(4, volume_shape=(8, 8, 8), deform_channels=2).eval()
        frames = torch.rand(1, 4, 32, 32)
        scale = torch.diag(torch.tensor([.2, .3, 1., 1.]))
        t = torch.eye(4).repeat(1, 4, 1, 1)
        t[0, :, 2, 3] = torch.arange(4)
        config = {'reg_loss_weight': 1000., 'smooth_weight': .01, 'refined_loss_weight': 1.}
        loss, metrics = loss_and_metrics(model, {'frames': frames, 'tforms': t}, scale, torch.eye(4), config, 'cpu')
        rigid_grad = torch.autograd.grad(metrics['registration_loss'], tuple(model.rigid.parameters()), retain_graph=True, allow_unused=True)
        self.assertGreater(sum(float(g.abs().sum()) for g in rigid_grad if g is not None), 0)
        deform_grad = torch.autograd.grad(metrics['refined_loss'], tuple(model.deform.parameters()), retain_graph=True, allow_unused=True)
        self.assertGreater(sum(float(g.abs().sum()) for g in deform_grad if g is not None), 0)
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_checkpoint_resume_matches_uninterrupted_training(self):
        class TinyDataset(torch.utils.data.Dataset):
            def __init__(self, subject):
                self.rows = [{'subject': subject}]
            def __len__(self): return 3
            def __getitem__(self, i): return {'frames': torch.tensor([float(i)])}
            def set_epoch(self, epoch): pass
            def close(self): pass
        def objective(model, batch):
            error = model(batch['frames']) - 2
            return error.square().mean(), {'distance_mm': error.abs().mean()}
        def run(path, epochs, resume=''):
            seed_all(7)
            model = torch.nn.Sequential(torch.nn.Linear(1, 4), torch.nn.Dropout(.2), torch.nn.Linear(4, 1))
            run_training(model, TinyDataset('000'), TinyDataset('050'), objective,
                         {'seed': 7, 'method': 'tiny', 'lr_step_size': 1, 'lr_gamma': .5},
                         'cpu', path, epochs, 2, .01, resume=resume)
            return torch.load(path / 'last.pt', weights_only=False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = run(root / 'full', 2)
            run(root / 'resumed', 1)
            resumed = run(root / 'resumed', 2, str(root / 'resumed/last.pt'))
            self.assertEqual(full['history'], resumed['history'])
            for key in full['model']:
                torch.testing.assert_close(full['model'][key], resumed['model'][key], rtol=0, atol=0)
            self.assertTrue((root / 'resumed/best.pt').exists())


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
