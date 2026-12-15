# DCL-Net on FairBench

The model follows the authors' MIT-licensed implementation at revision `1c790c09400a49b4deb27c59355b7e8a0b617bda`. It uses the 3D ResNeXt-50 with temporal downsampling, multiplicative attention over the final feature map, and a six-parameter head for the mean motion of a five-frame segment. Adaptive average pooling handles the rectangular `120×160` FairBench cache. [MICCAI paper](https://arxiv.org/abs/2006.07694) · [Author source](https://github.com/DIAL-RPI/FreehandUSRecon/tree/1c790c09400a49b4deb27c59355b7e8a0b617bda)

Each training item samples four contiguous five-frame segments from different starts in the same scan. The loss is parameter MSE plus the per-DoF, within-scan Pearson loss in Eq. 2. The author repository also contains a training example with flattened batch correlation. The normalization uses the means and standard deviations of the 487,305 five-frame window targets from FairBench subjects 000–039. Validation samples are deterministic for each of the 16 groups per scan. Four segments per item and the optimizer budget follow the existing FairBench contextual methods, while the paper used 20 segments and TRUS data.

Inference assigns each stride-1 window mean to its four covered edges and averages overlapping estimates. DCL-Net's predictions map the previous image frame into the next one. The evaluator inverts each aggregated transform before accumulating it in the FairBench convention. The tracks enter training and post-inference scoring. Each seed produces all four FairBench reconstruction errors on the two complete test splits, with optional SCC-Net trajectory scoring on the same archives.

```bash
python -u scripts/run_fairbench_queue.py --methods dcl_net --gpus 1 --seeds 0 1 2 \
  --output runs/fairbench_v1_dc2_dcl --status-name dcl_net_status.json
```
