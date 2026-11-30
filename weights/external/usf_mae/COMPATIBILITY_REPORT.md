# USF-MAE / CAT-Flow compatibility report

Date: 2026-11-24

## Result

The upstream USF-MAE 100-epoch checkpoint is structurally and numerically
compatible with the external Facebook-MAE encoder path. It is suitable for a
CAT-Flow external-pretraining smoke run when the frozen zero-image encoder
response is subtracted before correspondence matching.

This is not the unpublished MAE checkpoint used by the CAT-Flow paper and must
remain outside the train-subject-only FairBench table.

## Checkpoint integrity

- File size: 447,746,224 bytes
- SHA256: `f815c629878c17136985af9f4fdc81c2cfa02a94e4d992c026699957f75ccb66`
- State tensors: 254
- Encoder tensors loaded: 150
- Decoder tensors ignored: 104
- Patch projection: `[768, 3, 16, 16]`
- Positional embedding: `[1, 197, 768]`
- Output patch grid: `[14, 14]` / 196 tokens

## Numerical compatibility

One 224x224 frame was compared against a direct implementation of the upstream
timm MAE qkv/MLP equations on GPU0:

- cosine similarity: 0.9999981
- mean absolute error: 0.0004350
- maximum absolute error: 0.0073759

The small elementwise difference is consistent with different CUDA attention
kernel accumulation paths; tensor layout and encoder semantics match.

## Real B-mode correspondence gate

Sixteen validation windows were tested at temperature 0.1.

| Mode | Confidence mean | Match peak mean | Zero-baseline argmax agreement |
|---|---:|---:|---:|
| Raw final tokens | 0.3923 | 0.3140 | 0.99885 |
| Zero-response subtracted | 0.5114 | 0.3641 | 0.005102 |

The chance-level agreement is `1/196 = 0.005102`. Raw final tokens retain a
dominant absolute-position response; the content-residual path exposes usable
image-dependent correspondence.

## End-to-end checks

- Real input: one 32-frame validation window, `[1, 32, 224, 224]`
- Context: `[1, 512, 768]`
- DiT velocity: `[1, 32, 9]`
- Forward outputs: finite
- Forward elapsed time: 0.345 s on RTX 3090
- Forward allocated memory: 0.704 GiB
- AMP backward elapsed time: 1.384 s
- Trainable gradient tensors: 212, all finite
- Frozen encoder gradient tensors: 0
- Backward allocated memory: 1.074 GiB

No optimizer step, checkpoint save, or training queue was started during this
compatibility audit.
