# MoGLo-Net

The FairBench configuration `moglo_spatial` adapts the [US3D model](https://github.com/pnu-amilab/US3D/tree/a4dfe6f82b1cd0090478b528585760a296132678) to rectangular 120×160 input. It searches 3×3 feature patches within a 15×15 displacement grid, scores spatial local patches against the global feature map, and predicts motion through the separate local and global LSTMs. The correlation and attention grids are derived from the input size.

The model trains on five consecutive cached frames with the public training entry point's absolute error, cosine correlation and triplet losses. The motion scale is the 98th percentile of the absolute adjacent-motion parameters over the 490,185 edges of FairBench training subjects 000–039. Checkpoint selection uses the first edge from the mean of both heads, as used for inference. Inference composes adjacent transforms within every window before joining consecutive windows. Full scans are evaluated with TUS-REC2024 geometry. The archived `moglo_net` configuration still loads the compact model used by the earlier checkpoints.

The model never receives tracker transforms in its forward pass. Tracker transforms enter only the training objective and post-inference scorer. Every run writes resumable checkpoints, `history.json`, per-batch `steps.jsonl`, `loss_curves.png/svg`, fixed-window validation metrics and full-scan raw artifacts.
