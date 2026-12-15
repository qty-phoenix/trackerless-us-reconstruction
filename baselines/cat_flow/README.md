# CAT-Flow FairBench adaptation

This directory starts with a deliberately small smoke implementation of
*Trackerless Ultrasound Pose Estimation via Correspondence-aware Tokenization
and Flow-Matching Transformers*.  It validates the complete interface while
making no claim to reproduce the paper's unavailable code or ultrasound-MAE
checkpoint.

The smoke path retains contiguous pose-delta sequences, mutual token
correspondence, entropy confidence, query-token compression, conditional flow
matching, Euler ODE sampling, calibrated image/tool transforms, and FairBench
scoring.  It replaces the frozen ViT-B with a one-layer trainable patch
transformer and reduces all latent dimensions.  Smoke metrics are diagnostic
only and must never enter the formal comparison table. Validation flow noise is
derived deterministically from the scan/window identity so model selection is
not contaminated by a fresh generative draw.

## CAT local-pair regression

`configs/cat_local_pair_usf_mae.json` uses frozen USF-MAE image features and
trains the CAT relation projection and a two-layer pose head. The head pools
each pair's unweighted relation tokens into a `2×4` spatial grid and predicts a
six-parameter tool-to-tool transform. A 10-frame training window shares the
image encoding across all nine adjacent pairs. Each prediction uses only the
two frames for that edge. The head scales its angular outputs by `0.01` radians
to balance rotation and translation updates in the point loss. Training uses
calibrated four-corner MSE and selects
the checkpoint by mean adjacent four-corner distance over the fixed validation
windows. The logs include rotation, translation and the zero-motion reference.

```bash
python -m baselines.cat_flow.train \
  --config baselines/cat_flow/configs/cat_local_pair_usf_mae.json \
  --device cuda --workers 4

python evaluate.py --method cat_flow --device cuda \
  --checkpoint runs/cat_local_pair_usf_mae_seed0/best.pt \
  --manifest data/tus-rec2024/preprocessed/fairbench_v1/val.jsonl \
  --output runs/cat_local_pair_usf_mae_seed0/val
```

The scorer predicts every adjacent edge once and composes the scan trajectory.
Use the same `val.jsonl` manifest to score the archived 2-Frame CNN and
Long-Term checkpoints and compare LPE and LLE. The local configuration imports
external USF-MAE weights so its results retain that pretraining provenance.

`configs/cat_local_pair_cnn.json` replaces the frozen image encoder with a
trainable four-layer shared CNN. It retains the `8×10` feature grid, feature
width, pair readout and geometric objective. For a paired comparison, use the
same config and seed with `match_tokens` set to `false` and a separate output
directory. This uses the same-position features from the two frames and a
zero lattice-displacement cue in the same relation projection.

`configs/cat_inplane_residual.json` loads an archived 2-Frame CNN and freezes
its weights. A stride-8 CNN supplies a `15×20` CAT token grid. A zero-initialized
readout predicts the x and y translation corrections in millimetres in the
reference image coordinate system, with the initializer supplying rotation and
normal translation. Training selects by the in-plane displacement error of the
image center. Toggle `match_tokens` to train the same-position control.

## Flow-Matching smoke

Run one training and validation micro-batch:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/qty/anaconda3/bin/python \
  -m baselines.cat_flow.train \
  --config baselines/cat_flow/configs/smoke.json \
  --device cpu --steps 1 --val-steps 1 \
  --output runs/cat_flow_smoke
```

After training, evaluate one complete scan with the common scorer:

```bash
/data/qty/anaconda3/bin/python evaluate.py \
  --checkpoint runs/cat_flow_smoke/best.pt --method cat_flow \
  --manifest data/tus-rec2024/preprocessed/fairbench_v1/internal_test.jsonl \
  --device cuda --metric-device cpu --max-scans 1 \
  --output runs/eval_cat_flow_smoke
```

For full scans, the legacy policy anchors disjoint `K-1`-stride windows and
discards duplicate predictions in the tail overlap.  CAT-Flow can instead
convert every window trajectory to adjacent transforms, average their pose9
(rotation-6D plus translation) values on each covered edge, project rotations
back to SO(3), and only then compose the scan trajectory:

```bash
/data/qty/anaconda3/bin/python evaluate.py \
  --checkpoint runs/cat_flow_usf_mae_short_convergence_seed0/best.pt \
  --method cat_flow \
  --manifest data/tus-rec2024/preprocessed/fairbench_v1/val.jsonl \
  --device cuda --metric-device cpu --max-scans 12 \
  --cat-flow-stitching edge --window-stride 16 --ode-samples 4 \
  --output runs/cat_flow_usf_mae_short_convergence_seed0/eval_val_edge_s16_n4_12scan
```

`--zero-noise` is a deterministic-flow ablation.  These inference choices must
be selected on validation subjects 040--044; Internal subjects 045--049 remain
untouched until one policy has been fixed.  Older checkpoints retain the
legacy anchor policy unless `--cat-flow-stitching edge` is explicitly supplied.
CAT-Flow validation also reports `trajectory_distance_mm`, which composes and
scores all 31 non-pivot poses in a 32-frame window.  The USF-MAE configuration
uses this metric for future checkpoint selection; the legacy
`selection_distance_mm` (first edge only) remains in logs for auditability.

The eventual formal configuration must separately resolve the unavailable
ultrasound-MAE weights, 120x160-to-ViT tokenization, EMA, paper-underspecified
training duration, full-scan window fusion, and matched FairBench budget.

## Paper-scale feasibility smoke

`configs/fullscale_smoke.json` expands the implementation to a ViT-B/16-like
12-layer, 768-dimensional encoder, 16 query tokens and an 8-block/12-head DiT.
The unified 120x160 input is zero-padded to 128x160 before 16x16 patching. This
configuration still uses a randomly initialized trainable encoder because the
paper's ultrasound-MAE checkpoint is unavailable; it tests memory and execution
feasibility, not numerical reproduction.

## Runtime-optimized FairBench configuration

`configs/fairbench_v1.json` keeps the entire 182.9M-parameter model trainable
and preserves the FairBench budget of 432,000 32-frame items and 54,000 Adam
updates. It uses FP16 AMP, fused Adam, physical batch 1 with eight-step gradient
accumulation, validation batch 8, and writes resumable checkpoints every 25
epochs. The best checkpoint is linked to the already serialized last checkpoint
when the filesystem supports hard links, avoiding a second multi-gigabyte write.

On an RTX 3090 that was sharing the GPU with another process, the end-to-end
eight-step benchmark took 0.0835 s/item after CUDA warm-up, corresponding to
about 10.0 GPU hours per seed before periodic validation and checkpoint I/O.
The first step took 8.22 s and must not be extrapolated. A frozen-encoder
throughput-only benchmark reached about 3.24 hours per seed, but its encoder
checkpoint was not meaningfully pretrained and therefore is not a valid formal
accuracy configuration.

Run a complete seed through the auditable FairBench supervisor with:

```bash
/data/qty/anaconda3/bin/python -u scripts/run_fairbench_experiment.py \
  --method cat_flow --output runs/fairbench_v1_cat_flow/seed_0/cat_flow \
  --gpu 0 --seed 0
```

This is an independent FairBench adaptation, not an exact reproduction of the
paper: the paper authors' ultrasound-MAE checkpoint remains unavailable and
external pretraining is disabled to match FairBench-v1.

## Train-subject-only MAE replacement track

The no-pretraining runs are classified in
`runs/fairbench_v1_cat_flow/NEGATIVE_AUDIT.md` and must not be reported as a
paper reproduction. Their trainable random encoder produced uniform token
matches, near-zero entropy confidence and image-independent conditioning.

The replacement track uses only the FairBench training domain. Subjects 000--037
pretrain a ViT-B/16 MAE and subjects 038--039 provide self-supervised validation;
subjects 040--052 are never read. The MAE uses 224x224 frames, a 14x14 token
grid, 75% masking and the shared encoder parameterization used downstream:

```bash
CUDA_VISIBLE_DEVICES=1 /data/qty/anaconda3/bin/python -u \
  -m baselines.cat_flow.pretrain_mae \
  --config baselines/cat_flow/configs/mae_fairbench_train.json \
  --device cuda --workers 4 --output runs/cat_flow_mae_train_subjects
```

`configs/fairbench_v1_mae_frozen.json` then freezes that encoder, restores the
paper's 224x224/196-token input, uses effective batch 32 and maintains an EMA of
all trainable CAT/Q-Former/DiT parameters. This remains an independent adaptation:
the paper used a separate large-scale multi-anatomy B-mode MAE checkpoint whose
weights and pretraining corpus are unavailable.

```bash
/data/qty/anaconda3/bin/python -u scripts/run_fairbench_experiment.py \
  --method cat_flow \
  --config baselines/cat_flow/configs/fairbench_v1_mae_frozen.json \
  --output runs/fairbench_v1_cat_flow_mae_frozen/seed_0 \
  --gpu 0 --seed 0
```

## External USF-MAE compatibility track

USF-MAE is a separately published ultrasound MAE, not the checkpoint used by
the CAT-Flow authors. Keep its results out of the train-subject-only FairBench
table and label them `external_pretraining=true`.

The external path uses a standard Facebook-MAE ViT-B/16 encoder rather than the
native one-channel stand-in. It preserves RGB ImageNet normalization, the CLS
token during all attention blocks, 1e-6 LayerNorm epsilon, and returns the 196
patch tokens after the final norm. Standard `model` checkpoints are mapped
strictly; decoder tensors are ignored and any missing or shape-mismatched
encoder tensor aborts loading.

Place the upstream 100-epoch checkpoint at
`weights/external/usf_mae/USF-MAE_full_pretrain_43dataset_100epochs.pt`, then run
the correspondence audit before training:

```bash
CUDA_VISIBLE_DEVICES=0 /data/qty/anaconda3/bin/python -u \
  -m baselines.cat_flow.diagnose_encoder \
  --config baselines/cat_flow/configs/fairbench_v1_usf_mae_compat_smoke.json \
  --checkpoint weights/external/usf_mae/USF-MAE_full_pretrain_43dataset_100epochs.pt \
  --device cuda --windows 16 --temperatures 1 0.1 0.05 \
  --constant-baseline --subtract-constant-features
```

The compatibility smoke uses temperature 0.1 and subtracts the frozen encoder's
all-zero-image response. This is required by the local correspondence audit:
without subtraction, absolute-position features dominate the correspondence
argmax even though content changes the probability magnitude.

## Long-Term regression in the CAT framework

`configs/cat_longterm_usf_mae.json` selects `pose_head: longterm`. It keeps the
frozen encoder, CAT and Q-Former. Ten frames yield 45 relative tool transforms
in the native Long-Term pair order, with four-corner geometric supervision.
Full-scan inference uses the direct `(0,j)` edges and the same stride-9 anchor
stitching as Long-Term. The head predicts all transforms in one forward pass.
Checkpoints without `pose_head` use the flow head.
