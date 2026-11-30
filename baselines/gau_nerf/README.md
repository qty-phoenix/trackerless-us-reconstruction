# GAU-NeRF FairBench-v1 paper adaptation

This module adapts **Geometry aware neural radiance fields for freehand
ultrasound reconstruction** (Dou, Li & Varghese, 2026) as a supplementary
test-time pose refiner. It is not a seventh standalone trackerless predictor:
the method requires an initial pose for every frame. FairBench therefore uses
the best same-seed Long-Term trajectory, and reports `Long-Term + GAU-NeRF`
separately from the six primary methods.

## Reproduction boundary

The official repository contained only a one-line README at commit
`a2b63cbe64d8477402d1fe542dc1b5fdbe79837e` when audited on 2026-11-11. The
paper says code/data become available after an embargo on 2026-12-31. This is
therefore a **paper-based independent adaptation**, not an official-code
reproduction. It must be re-audited after the embargo; current numerical
results cannot be attributed to the authors' unreleased implementation.

Preserved, directly reported mechanisms are an 8-layer/256-channel BARF field
with five tissue outputs (`alpha`, `beta`, `p_b`, `p_s`, `phi`), 200,000
updates, 16,384 sampled pixels per update, MSE, Adam (`1e-3`, betas
`[0.9,0.99]`, epsilon `1e-9`, weight decay `1e-5`), coarse-to-fine activation
from steps 20k to 100k, `q=0.4`, a learnable rank-one 3x3 PSF initialized by
Gaussian SVD, continuous-Bernoulli scatter density, and joint pose/field/PSF
optimization. The first frame is fixed to remove the free global gauge.

## Under-specified details

The paper defines `G = dy/dr` and averages `G_k` with `G_(k-1)`, but provides
no pseudocode, random-ray alignment rule, positional-encoding band count,
boundary-mask relaxation, or released implementation. This adaptation uses 10
BARF bands, a temperature-0.1 relaxed Bernoulli boundary mask and PyTorch's
reparameterized continuous-Bernoulli scatter sample. It implements the geometry
term as a hook on the realized coordinate gradient: the current gradient is
averaged with the previous gradient for the **same frame index**, only on the
path from field coordinates into poses. This avoids mixing unrelated randomly
sampled frames; direct field-parameter gradients are unchanged. The choice is
auditable and matches the intended pose-only intervention, but it is not
claimed to be the authors' exact hidden implementation.

TUS-REC scans are single sweeps, whereas the paper is designed around
overlapping multi-sweep acquisitions with small tracked-pose errors. The
initializer here is trackerless and may be much farther from the local basin.
The paper evaluates novel-view PSNR/SSIM/LPIPS and reports pose error only for a
synthetic liver; FairBench instead evaluates GPE/GLE/LPE/LLE. These are material
domain and endpoint shifts.

## Run a single-scan profile

```bash
CUDA_VISIBLE_DEVICES=0 /data/qty/anaconda3/bin/python \
  scripts/run_gau_nerf_experiment.py \
  --checkpoint runs/fairbench_v1_formal/seed_0/longterm/longterm/training/best.pt \
  --manifest data/tus-rec2024/preprocessed/fairbench_v1/internal_test.jsonl \
  --output runs/gau_nerf_profile/seed_0_steps100 \
  --seed 0 --steps 100 --max-scans 1 --device cuda \
  --pose-control-stride 0 --pose-rotation-lr-scale 0.1 \
  --pose-warmup-steps 80 --field-lr-after-warmup-scale 0 \
  --pose-magnitude-weight 0.0001 --pose-velocity-weight 0.01 \
  --pose-acceleration-weight 0.005 --max-rotation-deg 1 \
  --max-translation-mm 2 --acceptance-monitor-frames 9 \
  --minimum-relative-pose-improvement 0.01 --disable-pose-application
```

`--steps` is mandatory so the 200,000-update per-scan budget cannot be launched
accidentally over 192 scans and three seeds. Reference poses are opened only
after image-only initialization and refinement have returned.

## Current audit result

The original paper-budget adaptation completed 200,000 updates on seed-0
internal scan `045/LH_Par_C_DtP` (399 frames). Its three-frame MSE fell from
0.021342 to 0.004547, but LPE/LLE deteriorated from `0.2033/0.1482` to
`1.7087/1.6528 mm` because the pose table developed frame-wise rotation jitter.

The stabilized v2 keys gradient history by frame, anchors the first pose, uses
one low-frequency control over the scan, penalizes pose magnitude/velocity/
acceleration, fits the field for 160k steps before freezing it, and constrains
the final pose phase to `1 degree/2 mm`. At the same 200k budget the candidate
produced `GPE/GLE/LPE/LLE =
28.888883/33.694890/0.203430/0.148181 mm`, versus initializer
`28.837631/33.639954/0.203324/0.148168 mm`, in 3231.83 s. The local catastrophe
is removed, but all four candidate metrics are slightly worse.

The later validation-only observability audit invalidated the proposed 1%
photometric gate. GAU-NeRF improved all four metrics in 4/12 synthetic-error
cases and recovered a mean 5.42% LPE for low-frequency translation, but the
gate rejected all of those translation candidates. It instead accepted two
clean inputs and one harmful rotation candidate. Photometric gain and LPE
recovery had Spearman correlation `-0.287`; no fixed threshold safely accepted
any useful candidate. A 5% threshold only achieved safety by rejecting all.

The full-scan control policy is now expressed as `pose_control_stride=0`, which
resolves to `num_frames-1` rather than hard-coding the original 399-frame
scan's stride 398. Deployment sets `pose_application_enabled=false`: candidate
optimization remains auditable, but the returned trajectory is always the
initializer. Exact 200k artifacts are in `runs/gau_nerf_fixed200k_single/seed_0`
and validation results are in `runs/refiner_observability_validation_5k`.

## Provenance

- Paper DOI: <https://doi.org/10.1088/2057-1976/ae74d7>
- PubMed Central: <https://pmc.ncbi.nlm.nih.gov/articles/PMC13321781/>
- Official repository: <https://github.com/Alphafrey946/GAU_NERF>
- Download/SI audit: [`../../references/gau_nerf/DOWNLOAD_AUDIT.md`](../../references/gau_nerf/DOWNLOAD_AUDIT.md)
