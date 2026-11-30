"""Audit whether a pretrained CAT-Flow encoder yields non-uniform correspondences."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from training import select_device
from .dataset import CATFlowDataset
from .models import (CorrespondenceAwareTokenizer, build_cat_flow_encoder,
                     load_cat_flow_encoder_state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--windows', type=int, default=8)
    parser.add_argument('--temperatures', type=float, nargs='+',
                        help='Optional correspondence-temperature sweep')
    parser.add_argument('--constant-baseline', action='store_true',
                        help='Compare matches with a constant zero-image positional baseline')
    parser.add_argument('--subtract-constant-features', action='store_true',
                        help='Remove the frozen encoder zero-image response before matching')
    args = parser.parse_args()
    if args.windows < 1:
        raise ValueError('--windows must be positive')

    config = json.loads(Path(args.config).read_text())
    device = select_device(args.device)
    size = int(config['height']), int(config['width'])
    encoder = build_cat_flow_encoder(config).to(device).eval()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    load_report = load_cat_flow_encoder_state(
        encoder, checkpoint, config.get('encoder_checkpoint_format', 'auto'))
    temperatures = (args.temperatures or
                    [float(config.get('correspondence_temperature', 1.))])
    if any(value <= 0 for value in temperatures):
        raise ValueError('--temperatures must contain positive values')
    tokenizers = {
        value: CorrespondenceAwareTokenizer(
            int(config['hidden_dim']), encoder.grid, value).to(device).eval()
        for value in temperatures
    }

    dataset = CATFlowDataset(
        config['root'], 'val', config['preprocessed'], int(config['num_samples']),
        int(config['sample_range']), size, int(config['seed']),
        max(args.windows, int(config.get('val_windows', args.windows))),
        config.get('frame_cache'))
    confidences = {value: [] for value in temperatures}
    peaks = {value: [] for value in temperatures}
    constant_confidences = {value: [] for value in temperatures}
    constant_peaks = {value: [] for value in temperatures}
    constant_probability_deltas = {value: [] for value in temperatures}
    constant_argmax_agreements = {value: [] for value in temperatures}
    means, temporal_changes = [], []
    constant_features_cache = None
    try:
        with torch.inference_mode():
            for index in range(min(args.windows, len(dataset))):
                # CATFlowDataset/LongTermDataset already returns float frames in [0, 1].
                # Dividing by 255 again makes real B-mode inputs indistinguishable from
                # the all-zero positional baseline and invalidates this audit.
                frames = dataset[index]['frames'].to(device)
                if tuple(frames.shape[-2:]) != size:
                    frames = F.interpolate(frames[:, None], size=size, mode='bilinear',
                                           align_corners=False).squeeze(1)
                features = encoder(frames[None])
                constant_features = None
                if args.constant_baseline or args.subtract_constant_features:
                    if constant_features_cache is None:
                        constant_features_cache = encoder(torch.zeros_like(frames)[None])
                    if index == 0:
                        constant_features = constant_features_cache
                matching_features = features
                if args.subtract_constant_features:
                    matching_features = features - constant_features_cache
                for value, tokenizer in tokenizers.items():
                    _, diagnostics = tokenizer(matching_features, return_diagnostics=True)
                    probability = diagnostics['probability']
                    confidences[value].append(diagnostics['confidence'].flatten().cpu())
                    peaks[value].append(probability.max(-1).values.flatten().cpu())
                    if constant_features is not None:
                        constant_input = constant_features
                        if args.subtract_constant_features:
                            constant_input = constant_input - constant_features_cache
                        _, constant = tokenizer(constant_input, return_diagnostics=True)
                        constant_probability = constant['probability']
                        constant_confidences[value].append(
                            constant['confidence'].flatten().cpu())
                        constant_peaks[value].append(
                            constant_probability.max(-1).values.flatten().cpu())
                        constant_probability_deltas[value].append(
                            (probability - constant_probability).abs().mean().cpu())
                        constant_argmax_agreements[value].append(
                            (probability.argmax(-1) == constant_probability.argmax(-1))
                            .float().mean().cpu())
                means.append(features.mean((1, 2)).cpu())
                temporal_changes.append(
                    (features[:, 1:] - features[:, :-1]).square().mean().sqrt().cpu())
    finally:
        dataset.close()

    window_means = torch.cat(means)
    tokens = encoder.grid[0] * encoder.grid[1]
    result = {
        'checkpoint': str(Path(args.checkpoint).resolve()),
        **load_report,
        'windows': len(means),
        'token_grid': list(encoder.grid),
        'tokens': tokens,
        'uniform_probability': 1 / tokens,
        'window_mean_feature_variance': window_means.var(0, unbiased=False).mean().item(),
        'temporal_feature_rmse': torch.stack(temporal_changes).mean().item(),
        'entropy_denominator': math.log(tokens),
    }
    sweep = []
    for value in temperatures:
        confidence = torch.cat(confidences[value])
        peak = torch.cat(peaks[value])
        item = {
            'temperature': value,
            'confidence_mean': confidence.mean().item(),
            'confidence_q50': confidence.quantile(.5).item(),
            'confidence_q95': confidence.quantile(.95).item(),
            'match_peak_mean': peak.mean().item(),
            'match_peak_q50': peak.quantile(.5).item(),
            'match_peak_q95': peak.quantile(.95).item(),
            'finite': bool(torch.isfinite(confidence).all() and torch.isfinite(peak).all()),
        }
        if args.constant_baseline:
            constant_confidence = torch.cat(constant_confidences[value])
            constant_peak = torch.cat(constant_peaks[value])
            item.update({
                'constant_confidence_mean': constant_confidence.mean().item(),
                'constant_match_peak_mean': constant_peak.mean().item(),
                'constant_probability_mean_absolute_delta':
                    torch.stack(constant_probability_deltas[value]).mean().item(),
                'constant_argmax_agreement':
                    torch.stack(constant_argmax_agreements[value]).mean().item(),
            })
        sweep.append(item)
    if len(sweep) == 1:
        result.update(sweep[0])
    else:
        result['temperature_sweep'] = sweep
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
