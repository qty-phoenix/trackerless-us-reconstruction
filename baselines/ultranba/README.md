# UltraNBA FairBench-v1 adaptation

This module adapts **UltraNBA: Neural Bundle Adjustment for Pose Refinement in
3D Freehand Ultrasound** (ICCVW 2025) as a supplementary test-time refiner. It
is not a seventh standalone trackerless method: UltraNBA requires an initial
pose for every frame, while the TUS-REC inference interface supplies images and
calibration only. The predefined initializer is the best same-seed Long-Term
checkpoint.

## Preserved mechanism

- one patient/scan-specific BARF-style acoustic field;
- one learnable `se(3)` left correction per frame;
- attenuation, reflection and scatter-amplitude outputs with the authors'
  linear-probe acoustic renderer;
- L2 + SSIM (`alpha=0.75`), `L=16`, coarse-to-fine activation over progress
  0.1–0.5, and separate network/pose Adam schedules from `1e-4` to `1e-5`;
- a fresh field and correction table for every scan.

The first correction is fixed to identity to remove gauge freedom. Initial
Long-Term tool transforms are conjugated into image coordinates, corrected as
`exp(xi_i) @ T_i`, and conjugated back before the unchanged full-resolution
FairBench scorer is called. Optimization reads the same precomputed `120x160`
uint8 cache as the controlled baselines; its ray calibration explicitly maps
these pixels back to the official `480x640` lattice. The refiner's API accepts
only frames and an initializer; the experiment runner opens tracked poses only
after refinement.

## Public-artifact discrepancies

The paper states 500,000 iterations, 1,024 rays per iteration and LNCC/TV
weights `1e-3`/`1e-5`. The released liver config instead uses 200,000
iterations. Its executable training path selects one complete image per update,
never uses `N_rand`, does not add LNCC or TV to `compute_loss`, and constructs
`BARF` without passing the configured `c2f`. This adaptation repairs the `c2f`
connection but defaults to the executable public L2+SSIM objective. Reporting
must retain this distinction; a reduced-step pilot is not a formal reproduction.

## Run a feasibility profile

```bash
CUDA_VISIBLE_DEVICES=0 /data/qty/anaconda3/bin/python \
  scripts/run_ultranba_experiment.py \
  --checkpoint runs/fairbench_v1_formal/seed_0/longterm/longterm/training/best.pt \
  --manifest data/tus-rec2024/preprocessed/fairbench_v1/internal_test.jsonl \
  --output runs/ultranba_profile/seed_0 \
  --seed 0 --steps 100 --max-scans 1 --device cuda \
  --pose-magnitude-weight 0.0005 --pose-velocity-weight 0.05 \
  --pose-acceleration-weight 0.02 --acceptance-monitor-frames 9 \
  --minimum-relative-pose-improvement 0.01 --disable-pose-application
```

`--steps` is required deliberately. The paper/public budgets are per scan, so a
full 192-scan × 3-seed evaluation is orders of magnitude more test-time work
than the six offline baselines and must not be launched accidentally.
Each completed scan stores the initializer/refined trajectory, correction table,
optimization trace and final acoustic-field state.

## Current audit result

The original public-recipe audit completed 200,000 updates on seed-0 internal
scan `045/LH_Par_C_DtP` (399 frames). Its monitor loss decreased from 0.59142
to 0.53090, while LPE/LLE deteriorated from `0.2033/0.1482` to
`0.5419/0.5067 mm`.

The stabilized v2 adds an anchored smooth pose table, rotation/translation
parameter groups, pose magnitude/velocity/acceleration penalties, optional
low-frequency controls and trust-region projection. A cumulative 5k ablation
and three-scan check selected the temporal regularizer for UltraNBA. At the
same 200k budget it produced `GPE/GLE/LPE/LLE =
28.837634/33.639976/0.203323/0.148132 mm`, versus initializer
`28.837631/33.639954/0.203324/0.148168 mm`, in 1998.69 s. The mean pose update
was only `1.98e-5` degrees and zero translation: the catastrophic local
degradation is fixed, but this candidate is effectively the identity and is
not evidence of accuracy gain.

The later validation-only observability audit invalidated the proposed 1%
photometric gate. Across 12 synthetic-error cases, no candidate improved all
four metrics; the gate accepted four candidates and every accepted candidate
worsened LPE by more than 1%. Photometric gain and LPE recovery had Spearman
correlation `-0.727`. A 2% threshold rejected every candidate and therefore is
not a useful calibrated gate.

The deployment config now sets `pose_application_enabled=false`: optimization
and `optimized_correction` are retained for research audit, but the returned
trajectory is always the initializer. Exact 200k artifacts are in
`runs/ultranba_fixed200k_single/seed_0`; the validation audit is in
`runs/refiner_observability_validation_5k`. No 192-scan x 3-seed run is
justified.

## Provenance

- Official code: <https://github.com/MrGranddy/UltraNBA>
- Audited commit: `2039995608bbea36b10ad4ac6dc8ee2ee054e0f6` (MIT)
- Upstream license copy: [`UPSTREAM_LICENSE.txt`](UPSTREAM_LICENSE.txt)
- Paper: <https://openaccess.thecvf.com/content/ICCV2025W/APAH/html/Yesilkaynak_UltraNBA_Neural_Bundle_Adjustment_for_Pose_Refinement_in_3D_Freehand_ICCVW_2025_paper.html>
- Download/SI audit: [`../../references/ultranba/DOWNLOAD_AUDIT.md`](../../references/ultranba/DOWNLOAD_AUDIT.md)
