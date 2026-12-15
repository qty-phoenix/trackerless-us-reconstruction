import unittest

import torch

from baselines.cat_flow.models import (CATFlowModel, MAEVisionTransformerEncoder,
                                       chain_pose_deltas, load_cat_flow_encoder_state,
                                       matrix_to_pose9, pose9_to_matrix)
from baselines.cat_flow.mae import MaskedAutoencoder
from baselines.cat_flow.train import motion_labels, objective
from baselines.recon.models import dof_to_matrix


class CATFlowGeometryTests(unittest.TestCase):
    def test_pose9_round_trip_and_chain(self):
        dof = torch.tensor([[1., 2., 3., .2, -.1, .3],
                            [-2., 1., .5, -.1, .25, .05]], dtype=torch.float64)
        matrix = dof_to_matrix(dof)
        pose = matrix_to_pose9(matrix, translation_scale_mm=2.)
        torch.testing.assert_close(pose9_to_matrix(pose, 2.), matrix)
        pivot = matrix_to_pose9(torch.eye(4, dtype=torch.float64))[None]
        sequence = torch.cat((pivot, pose), 0)[None]
        chained = chain_pose_deltas(sequence, 2.)
        torch.testing.assert_close(chained[0, 0], torch.eye(4, dtype=torch.float64))
        torch.testing.assert_close(chained[0, 1], matrix[0])
        torch.testing.assert_close(chained[0, 2], matrix[0] @ matrix[1])

    def test_labels_apply_image_tool_calibration_conjugation(self):
        spatial = torch.tensor([[0., -1., 0., 7.], [1., 0., 0., -3.],
                                [0., 0., 1., 2.], [0., 0., 0., 1.]],
                               dtype=torch.float64)
        tforms = torch.eye(4, dtype=torch.float64).repeat(1, 3, 1, 1)
        tforms[0, 1, 0, 3] = 2
        tforms[0, 2, 1, 3] = 4
        labels = motion_labels(tforms, spatial)
        matrices = pose9_to_matrix(labels)
        expected = torch.linalg.inv(spatial) @ (
            torch.linalg.inv(tforms[:, :-1]) @ tforms[:, 1:]) @ spatial
        torch.testing.assert_close(matrices[:, 1:], expected)
        torch.testing.assert_close(matrices[0, 0], torch.eye(4, dtype=torch.float64))


class CATFlowModelTests(unittest.TestCase):
    @staticmethod
    def tiny_config():
        return {'num_samples': 4, 'height': 16, 'width': 16, 'patch_size': 8,
                'hidden_dim': 16, 'heads': 4, 'encoder_depth': 1,
                'query_tokens': 2, 'query_depth': 1, 'dit_depth': 1,
                'correspondence_temperature': 1., 'translation_scale_mm': 1.,
                'flow_noise_sigma': 1., 'seed': 3}

    def test_pair_time_encoding_makes_frame_pair_order_observable(self):
        from unittest.mock import patch

        torch.manual_seed(4)
        model = CATFlowModel(self.tiny_config()).eval()
        features = torch.rand(1, 4, 4, 16)
        relation = model.tokenizer(features)
        pose = torch.rand(1, 4, 9)
        timestep = torch.tensor([.3])
        with torch.no_grad():
            for enabled in (False, True):
                model.pair_time_encoding = enabled
                ordered = model.velocity(pose, timestep, model.condition_features(features))
                with patch.object(model.tokenizer, 'forward', return_value=relation.flip(1)):
                    reversed_pairs = model.velocity(
                        pose, timestep, model.condition_features(features))
                if enabled:
                    self.assertGreater((ordered - reversed_pairs).abs().max().item(), 1e-5)
                else:
                    torch.testing.assert_close(ordered, reversed_pairs)

    def test_confidence_gate_survives_memory_normalization(self):
        from unittest.mock import patch

        torch.manual_seed(4)
        config = {**self.tiny_config(), 'confidence_value_gate': True}
        model = CATFlowModel(config).eval()
        features = torch.rand(1, 4, 4, 16)
        relation, diagnostics = model.tokenizer(features, True, weight_tokens=False)
        full = torch.full_like(diagnostics['confidence'], .8)
        reduced = full.clone()
        reduced[..., 0] = .2
        with torch.no_grad():
            with patch.object(model.tokenizer, 'forward',
                              return_value=(relation, {'confidence': full})):
                ordered = model.condition_features(features)
            with patch.object(model.tokenizer, 'forward',
                              return_value=(relation, {'confidence': reduced})):
                gated = model.condition_features(features)
        self.assertGreater((ordered - gated).abs().max().item(), 1e-3)

    def test_tiny_model_gradient_diagnostics_and_ode(self):
        torch.manual_seed(4)
        config = self.tiny_config()
        model = CATFlowModel(config)
        frames = torch.rand(1, 4, 16, 16)
        target = matrix_to_pose9(torch.eye(4).repeat(1, 4, 1, 1))
        noise = torch.randn_like(target)
        timestep = torch.tensor([.3])
        noisy = .7 * noise + .3 * target
        context, diagnostics = model.condition(frames, return_diagnostics=True)
        velocity = model.velocity(noisy, timestep, context)
        loss = (velocity - (target - noise)).square().mean()
        loss.backward()
        self.assertEqual(velocity.shape, (1, 4, 9))
        self.assertEqual(context.shape, (1, 8, 16))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()
                            if parameter.grad is not None))
        probability = diagnostics['probability']
        torch.testing.assert_close(probability.sum(-1), torch.ones_like(probability.sum(-1)))
        self.assertTrue(((diagnostics['confidence'] >= 0) &
                         (diagnostics['confidence'] <= 1 + 1e-6)).all())
        generator = torch.Generator().manual_seed(9)
        sampled = model.sample(frames, steps=2, generator=generator)
        self.assertEqual(sampled.shape, (1, 4, 9))
        torch.testing.assert_close(pose9_to_matrix(sampled)[0, 0], torch.eye(4))
        multi = model.sample(frames, steps=2,
                             generator=torch.Generator().manual_seed(9), num_samples=3)
        self.assertEqual(multi.shape, (1, 3, 4, 9))
        repeated = model.sample(frames, steps=2,
                                generator=torch.Generator().manual_seed(9), num_samples=3)
        torch.testing.assert_close(multi, repeated)
        torch.testing.assert_close(pose9_to_matrix(multi)[0, :, 0],
                                   torch.eye(4).repeat(3, 1, 1))

    def test_validation_flow_draw_is_window_deterministic(self):
        config = {**self.tiny_config(), 'validation_ode_selection': True,
                  'ode_steps': 2}
        model = CATFlowModel(config).eval()
        batch = {'frames': torch.rand(1, 4, 16, 16),
                 'tforms': torch.eye(4).repeat(1, 4, 1, 1),
                 'scan_id': ['000/example'], 'indices': torch.tensor([[2, 3, 4, 5]])}
        scale = torch.eye(4)
        first = objective(model, batch, scale, torch.eye(4), config,
                          torch.device('cpu'))
        second = objective(model, batch, scale, torch.eye(4), config,
                           torch.device('cpu'))
        torch.testing.assert_close(first[0], second[0])
        for key in first[1]:
            torch.testing.assert_close(first[1][key], second[1][key])
        self.assertIn('proxy_distance_mm', first[1])
        self.assertIn('trajectory_distance_mm', first[1])
        self.assertIn('proxy_trajectory_distance_mm', first[1])

    def test_direct_adjacent_preserves_pose9_output_and_geometric_metrics(self):
        config = {**self.tiny_config(), 'pose_head': 'direct_adjacent'}
        model = CATFlowModel(config)
        frames = torch.rand(1, 4, 16, 16)
        batch = {'frames': frames, 'tforms': torch.eye(4).repeat(1, 4, 1, 1)}
        loss, metrics = objective(model, batch, torch.eye(4), torch.eye(4),
                                  config, torch.device('cpu'))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(metrics['trajectory_distance_mm']))
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model.sample(frames), model(frames))

    def test_local_pair_uses_only_its_frames_and_supervises_all_edges(self):
        from unittest.mock import patch

        config = {**self.tiny_config(), 'pose_head': 'local_pair', 'encoder_trainable': False}
        model = CATFlowModel(config).eval()
        frames = torch.rand(2, 4, 16, 16)
        swapped = frames.clone()
        swapped[:, -1] = swapped.flip(0)[:, -1]
        predicted = model(frames)
        changed = model(swapped)
        self.assertEqual(predicted.shape, (2, 3, 6))
        torch.testing.assert_close(predicted[:, :-1], changed[:, :-1])
        self.assertGreater((predicted[:, -1] - changed[:, -1]).abs().max().item(), 1e-7)

        transforms = torch.eye(4).repeat(2, 4, 1, 1)
        transforms[:, 2:, 0, 3] = 2.
        batch = {'frames': frames, 'tforms': transforms}
        identity = torch.eye(4)
        args = batch, identity, identity, config, torch.device('cpu')
        loss, _ = objective(model, *args)
        loss.backward()
        self.assertGreater(model.tokenizer.relation[0].weight.grad.norm().item(), 0.)
        self.assertGreater(model.local_head.output[-1].weight.grad.norm().item(), 0.)
        self.assertTrue(all(param.grad is None for param in model.encoder.parameters()))

        with patch.object(model, 'forward', return_value=torch.zeros_like(predicted)):
            _, metrics = objective(model, *args)
        torch.testing.assert_close(metrics['adjacent_distance_mm'], torch.tensor(2. / 3))
        torch.testing.assert_close(metrics['adjacent_distance_mm'], metrics['zero_motion_distance_mm'])

    def test_local_pair_inference_covers_chunk_boundaries(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import numpy as np

        from inference import Predictor

        config = {**self.tiny_config(), 'pose_head': 'local_pair', 'method': 'cat_flow',
                  'inference_batch_size': 2}
        model = CATFlowModel(config)
        with torch.no_grad():
            model.local_head.output[-1].weight.zero_()
            model.local_head.output[-1].bias[3] = 2.
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'model.pt'
            torch.save({'config': config, 'model': model.state_dict()}, checkpoint)
            calibration = Path(directory) / 'calib_matrix.csv'
            calibration.write_text(
                'scaling_from_pixel_to_mm\n1,0,0,0\n0,1,0,0\n0,0,1,0\n0,0,0,1\n'
                'spatial_calibration_from_image_coordinate_system_to_tracking_tool_coordinate_system\n'
                '0,-1,0,7\n1,0,0,-3\n0,0,1,2\n0,0,0,1\n')
            predictor = Predictor(checkpoint, device='cpu')
            prediction = predictor.predict_scan(np.zeros((6, 480, 640), np.uint8), calibration)
        torch.testing.assert_close(prediction.tool_global[:, 0, 3],
                                   2 * torch.arange(6, dtype=torch.float64))
        torch.testing.assert_close(prediction.tool_global[:, 1, 3],
                                   torch.zeros(6, dtype=torch.float64))

    def test_local_pair_cnn_matching_branches_share_grid_and_initial_weights(self):
        config = {'num_samples': 3, 'height': 120, 'width': 160, 'hidden_dim': 16,
                  'encoder_family': 'spatial_cnn', 'pose_head': 'local_pair'}
        frames = torch.rand(1, 3, 120, 160)
        transforms = torch.eye(4).repeat(1, 3, 1, 1)
        transforms[:, 1:, 0, 3] = 1.
        batch = {'frames': frames, 'tforms': transforms}
        identity = torch.eye(4)
        states = []
        for match_tokens in (True, False):
            torch.manual_seed(0)
            model = CATFlowModel({**config, 'match_tokens': match_tokens})
            states.append(model.state_dict())
            self.assertEqual(model.encoder.grid, (8, 10))
            self.assertEqual(model.encoder(frames).shape, (1, 3, 80, 16))
            self.assertEqual(model(frames).shape, (1, 2, 6))
            loss, _ = objective(model, batch, identity, identity, config, torch.device('cpu'))
            loss.backward()
            self.assertGreater(model.encoder.features[0].weight.grad.norm().item(), 0.)
        torch.testing.assert_close(*states)

    def test_inplane_residual_preserves_frozen_rotation_and_normal_translation(self):
        config = {'num_samples': 3, 'height': 120, 'width': 160, 'hidden_dim': 16,
                  'encoder_family': 'spatial_cnn', 'encoder_stride': 8,
                  'pose_head': 'inplane_residual'}
        model = CATFlowModel(config).train()
        self.assertEqual(model.encoder.grid, (15, 20))
        self.assertFalse(model.pose_initializer.training)
        frames = torch.rand(1, 3, 120, 160)
        initial, base = model(frames)
        torch.testing.assert_close(initial, base, atol=0, rtol=0)
        translation = torch.tensor([.125, -.25])
        with torch.no_grad():
            model.local_head.output[-1].bias.copy_(translation)
        corrected, base = model(frames)
        torch.testing.assert_close(corrected[..., :2, 3] - base[..., :2, 3],
                                   translation.expand(1, 2, 2))
        torch.testing.assert_close(corrected[..., :3], base[..., :3], atol=0, rtol=0)
        torch.testing.assert_close(corrected[..., 2:, 3], base[..., 2:, 3], atol=0, rtol=0)

        transforms = torch.eye(4).repeat(1, 3, 1, 1)
        batch = {'frames': frames, 'tforms': transforms}
        identity = torch.eye(4)
        loss, _ = objective(model, batch, identity, identity, config, torch.device('cpu'))
        loss.backward()
        self.assertGreater(model.local_head.output[-1].weight.grad.norm().item(), 0.)
        self.assertTrue(all(param.grad is None for param in model.pose_initializer.parameters()))

    def test_condition_ablations_preserve_token_shape(self):
        features = torch.rand(2, 4, 4, 16)
        for options in ({'match_tokens': False}, {'pool_context': True}):
            model = CATFlowModel({**self.tiny_config(), **options})
            context = model.condition_features(features)
            self.assertEqual(context.shape, (2, 8, 16))
            self.assertTrue(torch.isfinite(context).all())

    def test_longterm_head_training_and_scan_stitching(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import numpy as np

        from inference import Predictor

        config = {**self.tiny_config(), 'pose_head': 'longterm',
                  'pair_time_encoding': True, 'method': 'cat_flow'}
        model = CATFlowModel(config)
        frames = torch.rand(1, 4, 16, 16)
        tforms = torch.eye(4).repeat(1, 4, 1, 1)
        tforms[0, :, 0, 3] = torch.arange(4)
        self.assertEqual(model(frames).shape, (1, 6, 6))
        self.assertEqual(model.dit.pairs.tolist(),
                         [[0, 1], [0, 2], [1, 2], [0, 3], [1, 3], [2, 3]])
        loss, metrics = objective(model, {'frames': frames, 'tforms': tforms},
                                  torch.eye(4), torch.eye(4), config, torch.device('cpu'))
        loss.backward()
        self.assertTrue(torch.isfinite(model.dit.output[-1].weight.grad).all())
        self.assertIn('trajectory_distance_mm', metrics)

        with torch.no_grad():
            model.dit.output[-1].weight.zero_()
            model.dit.output[-1].bias.copy_(torch.tensor([0., 0., 0., 1., 0., 0.]))
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'model.pt'
            torch.save({'config': config, 'model': model.state_dict()}, checkpoint)
            predictor = Predictor(checkpoint, device='cpu')
            calibration = Path(directory) / 'calib_matrix.csv'
            identity = '1,0,0,0\n0,1,0,0\n0,0,1,0\n0,0,0,1\n'
            calibration.write_text('scaling_from_pixel_to_mm\n' + identity +
                                   'spatial_calibration_from_image_coordinate_system_to_tracking_tool_coordinate_system\n'
                                   + identity)
            prediction = predictor.predict_scan(np.zeros((6, 480, 640), np.uint8), calibration)
            adjacent_predictor = Predictor(checkpoint, device='cpu',
                                           cat_longterm_window_edges='adjacent')
            adjacent_prediction = adjacent_predictor.predict_scan(
                np.zeros((6, 480, 640), np.uint8), calibration)
        # The final window starts at index 2, and each (0,j) edge translates by 1.
        torch.testing.assert_close(prediction.tool_global[:, 0, 3],
                                   torch.tensor([0, 1, 1, 1, 2, 2], dtype=torch.float64))
        torch.testing.assert_close(adjacent_prediction.tool_global[:, 0, 3],
                                   torch.arange(6, dtype=torch.float64))

    def test_longterm_adjacent_supervision_excludes_cross_span_errors(self):
        from unittest.mock import patch

        config = {**self.tiny_config(), 'pose_head': 'longterm'}
        model = CATFlowModel(config).eval()
        predictions = torch.zeros(1, 6, 6)
        predictions[0, 1, 3] = 2.  # Error only on (0,2), a nonadjacent pair.
        batch = {'frames': torch.zeros(1, 4, 16, 16),
                 'tforms': torch.eye(4).repeat(1, 4, 1, 1)}
        identity = torch.eye(4)
        device = torch.device('cpu')
        with patch.object(model, 'forward', return_value=predictions):
            all_loss, _ = objective(model, batch, identity, identity, config, device)
            adjacent_loss, metrics = objective(
                model, batch, identity, identity,
                {**config, 'longterm_supervision': 'adjacent'}, device)
        self.assertGreater(all_loss.item(), 0.)
        self.assertEqual(adjacent_loss.item(), 0.)
        self.assertEqual(metrics['adjacent_trajectory_distance_mm'].item(), 0.)

    def test_patch_encoder_pads_fairbench_shape_for_patch16(self):
        config = {**self.tiny_config(), 'height': 18, 'width': 16,
                  'patch_size': 8}
        model = CATFlowModel(config)
        features = model.encoder(torch.rand(1, 4, 18, 16))
        self.assertEqual(model.encoder.padded_size, (24, 16))
        self.assertEqual(features.shape, (1, 4, 6, 16))

    def test_frozen_encoder_can_remove_constant_positional_response(self):
        config = {**self.tiny_config(), 'encoder_trainable': False,
                  'correspondence_subtract_constant_features': True}
        model = CATFlowModel(config).eval()
        _, diagnostics = model.condition(
            torch.zeros(1, 4, 16, 16), return_diagnostics=True)
        probability = diagnostics['probability']
        expected = torch.full_like(probability, 1 / probability.shape[-1])
        torch.testing.assert_close(probability, expected)
        self.assertEqual(model._encoder_constant_features.shape, (1, 1, 4, 16))

    def test_mae_reconstructs_only_masked_patches_and_exports_encoder(self):
        config = {**self.tiny_config(), 'height': 16, 'width': 16,
                  'patch_size': 8, 'decoder_dim': 16, 'decoder_heads': 4,
                  'decoder_depth': 1, 'mask_ratio': .75}
        model = MaskedAutoencoder(config)
        loss, prediction, target, masked = model(torch.rand(2, 16, 16),
                                                 torch.Generator().manual_seed(2))
        self.assertEqual(prediction.shape, (2, 4, 64))
        self.assertEqual(target.shape, prediction.shape)
        self.assertEqual(masked.sum().item(), 6)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.encoder.parameters()
                               if p.grad is not None), 0)
        downstream = CATFlowModel(config)
        state = {name.removeprefix('encoder.'): value for name, value in model.state_dict().items()
                 if name.startswith('encoder.')}
        downstream.encoder.load_state_dict(state)

    def test_external_facebook_mae_encoder_maps_all_weights_and_keeps_cls(self):
        reference = MAEVisionTransformerEncoder(16, 16, 8, 16, 4, 1).eval()
        native = reference.state_dict()
        source = {
            'patch_embed.proj.weight': native['projection.weight'].clone(),
            'patch_embed.proj.bias': native['projection.bias'].clone(),
            'cls_token': native['cls_token'].clone(),
            'pos_embed': native['position'].clone(),
            'norm.weight': native['transformer.norm.weight'].clone(),
            'norm.bias': native['transformer.norm.bias'].clone(),
            'decoder_pred.weight': torch.randn(8, 8),
        }
        pairs = {
            'norm1.weight': 'norm1.weight',
            'norm1.bias': 'norm1.bias',
            'attn.qkv.weight': 'self_attn.in_proj_weight',
            'attn.qkv.bias': 'self_attn.in_proj_bias',
            'attn.proj.weight': 'self_attn.out_proj.weight',
            'attn.proj.bias': 'self_attn.out_proj.bias',
            'norm2.weight': 'norm2.weight',
            'norm2.bias': 'norm2.bias',
            'mlp.fc1.weight': 'linear1.weight',
            'mlp.fc1.bias': 'linear1.bias',
            'mlp.fc2.weight': 'linear2.weight',
            'mlp.fc2.bias': 'linear2.bias',
        }
        for original, target in pairs.items():
            source[f'blocks.0.{original}'] = native[
                f'transformer.layers.0.{target}'].clone()
        loaded = MAEVisionTransformerEncoder(16, 16, 8, 16, 4, 1).eval()
        report = load_cat_flow_encoder_state(loaded, {'model': source})
        self.assertEqual(report['checkpoint_format'], 'facebook_mae')
        self.assertEqual(report['encoder_tensors'], len(native))
        self.assertEqual(report['ignored_tensors'], 1)
        for name, expected in native.items():
            torch.testing.assert_close(loaded.state_dict()[name], expected)
        frames = torch.rand(2, 3, 16, 16)
        torch.testing.assert_close(loaded(frames), reference(frames))
        self.assertEqual(loaded(frames).shape, (2, 3, 4, 16))
        self.assertEqual(loaded.position.shape, (1, 5, 16))


if __name__ == '__main__':
    unittest.main()
