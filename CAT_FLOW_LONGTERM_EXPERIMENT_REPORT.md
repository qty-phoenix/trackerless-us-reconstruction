# CAT-Flow 与 Long-Term 实验配置及结果诊断

截至 2026 年 11 月 30 日，本项目在 CAT-Flow 独立适配上完成了输入与选模审计、条件输入修复、Long-Term 回归接入、正式训练配对、模块消融及逐层诊断。完整的六方法基准和神经场细化实验见 [FairBench 结果汇总](FAIRBENCH_RESULTS_SUMMARY.md)。

正式配对中，归档 Long-Term 与 CAT + Long-Term 都完成了 54,000 次优化器更新，Internal GPE 分别为 **17.06 mm 和 81.92 mm**。两者的四角点监督和整扫描拼接规则一致，差距在 10 帧窗内就已经出现。逐层实验发现，冻结 ViT 特征的位姿可读出性已经弱于 EfficientNet，而当前 CAT 检查点在 Q-Former 和位姿头之间进一步大幅衰减了扫查特异的变化。将整组条件换成另一条扫描的条件，预测几乎不变。短训和冻结特征诊断各自支持不同层级的判断，详见下文。

## 1 数据和指标

- **训练与选模。** TUS-REC2024 FairBench 的训练为受试者 `000–039` 的 960 扫描，选模为 `040–044` 的 120 扫描。16-scan 验证为从选模集预先固定的子集。整扫描对子集的评估与按窗口选模为两种测量。 [统一协议](FAIRBENCH.md) · [16-scan 清单](baselines/cat_flow/configs/val_selection_16.jsonl)
- **测试。** Internal 为 `045–049` 的 120 扫描，External 为 `050–052` 的 72 个公开验证扫描。早期 CAT-Flow 另有 12 个 Internal 扫描的诊断子集。正文中的本项目配对以 seed 0 为主，早期无预训练失败审计另含 seed 1。
- **误差。** GPE/GLE 衡量相对扫描首帧的全局像素/标志点位置误差。LPE/LLE 衡量相邻帧的局部像素/标志点误差。整扫描像素评分使用官方 `480×640` 几何，先扫描内平均再对扫描等权平均。单窗诊断采用四角点平均欧氏距离，表中均以 mm 表示。
- **论文口径。** MICCAI 2026 CAT-Flow 使用大规模多解剖 B-mode MAE 编码器，公开论文表中的 GPE/LPE 采用四角点，且训练划分有别。项目的 USF-MAE 是外部替代权重。论文的 5.31 mm GPE 和本项目的全像素 GPE 不适合直接计算性能差值。 [CAT-Flow 论文](https://papers.miccai.org/miccai-2026/paper/6350_paper.pdf) · [替代权重兼容性记录](weights/external/usf_mae/COMPATIBILITY_REPORT.md)

## 2 两种 Long-Term 的实现

| 环节 | 归档 Long-Term | CAT + Long-Term |
|---|---|---|
| 输入 | 10 帧 `120×160` 灰度图作为 EfficientNet-B1 的 10 个输入通道 | 正式分支使用相同 10 帧和缓存。帧经冻结的 USF-MAE ViT-B/16 分别编码，底部补齐至 128 像素，预训练位置编码从 14×14 插值到 8×10 |
| 图像与时间特征 | Backbone 联合处理整窗，以全局平均池化生成一个窗口描述符 | CAT 处理 9 组相邻帧，编码双向软匹配、对齐外观和二维 token 位移。两层 Q-Former 每个帧对输出 16 token，再附加共享帧对时间位置编码 |
| 回归头 | 一个线性输出层从整窗描述符直接回归 `45×6` 个参数 | 八层带交叉注意力的 Transformer 从条件 token 形成逐帧描述符，拼接帧对两端的描述符，用共享线性回归层预测 6 个参数 |
| 学习范围 | EfficientNet 和回归头随机初始化，端到端训练 | USF-MAE 冻结。CAT 关系投影、Q-Former 和回归头训练。正式配置启用时间编码，关闭置信度 value 门控 |
| 监督 | 预测 45 个按固定顺序排列的工具坐标相对变换，使用四角点坐标 MSE | 相同的帧对顺序、工具坐标和损失。正式版也按第一条边的四角点距离选模 |
| 整扫描推理 | 从 45 条预测边取窗口首帧到其余各帧的直接 `(0,j)` 边，以 stride 9 锚定和拼接 | 正式版共享该推理分支。消融另支持取 9 条相邻边，在窗口内部连乘后按同一规则拼接 |

例如 `0→9` 边在两版里都是一次回归结果。CAT 版提供的是 `0→1` 到 `8→9` 的九组图像条件，回归头仍直接输出 `0→9`。Flow 分支则预测相邻图像坐标位姿增量，原流程使用旋转 6D 加平移的 9D 表示和 50 步 ODE。两种 Long-Term 回归版均一次前向输出工具坐标变换参数。 [EfficientNet 实现](models_longterm.py) · [CAT 回归头](baselines/cat_flow/models.py) · [训练目标](baselines/cat_flow/train.py) · [整扫描推理](inference.py)

实现核对中，两套训练入口对同一真实窗口和同一组 45 个给定位姿的四角点损失、全边误差和选模误差差值均为 0。正式训练首轮的 120 个 batch 扫描 ID 和抽帧索引逐项一致。训练缓存与推理浮点缩放有约半个 8-bit 灰度级的舍入差异，两版共享这一处理口径。帧顺序、坐标系和尾窗拼接已有回归检查。 [数据加载](datasets/longterm.py) · [归档训练源](train_longterm.py) · [CAT 回归测试](tests/test_cat_flow.py)

## 3 实验配置索引

除另列者外，训练使用 Adam，学习率 `1e-4`，weight decay 为 0，梯度裁剪为 3。短训各分支按其预设验证指标选模。表中的“累计”特指窗口内相对首帧的四角点距离。

| 实验 | 输入与训练预算 | 选模配置 | 推理与评估配置 |
|---|---|---|---|
| 无预训练 CAT-Flow 适配 | 32 帧，120×160，有效 batch 8，计划 450 epoch。seed 1 完成 54,000 步，seed 0 在 340 epoch 停止 | 固定窗口的第一条边，velocity endpoint proxy | 50 步 ODE，早期首帧锚定拼接。seed 1 报告 Internal/External |
| 训练集 MAE 冻结适配 | 32 帧，早期将 120×160 上采样到 224×224。有监督训练 seed 0 完成 450 epoch，有效 batch 32，共 13,500 步，EMA 0.9999 | 早期使用第一条边及 endpoint proxy。后续 native-224 审计使用实际 ODE 选模 | 50 步 ODE。检查 best/last 与 raw/EMA，并在 12-scan Internal 子集隔离故障 |
| USF-MAE 拼接修复 | 32 帧，原始图像直接缩放到 224×224，5 epoch、150 步，有效 batch 32、AMP、EMA 0.999 与 100 步 warm-up | 16 扫描各 1 窗，每 epoch 用 50 步 ODE 评估第一条边 | 同一检查点比较 stride 31、stride 16、采样数与零噪声。先验证 16 扫描，再检查 12-scan Internal |
| 条件输入修复四分支 | 同上，共 5 epoch、150 步。时间编码和置信度门控分别开关 | 16 扫描各 1 窗，每 epoch 以 32 帧窗内 31 个累计位姿选模 | stride 16、每窗 4 个 50 步 ODE 样本，相邻边融合。16 个验证扫描 |
| CAT + Long-Term 与 EfficientNet 等预算短训 | 10 帧，224×224，5 epoch、150 步，有效 batch 32、AMP、EMA 0.999 与 100 步 warm-up | 16 扫描各 1 窗，每 epoch 以 9 个首帧相对位姿选模 | stride 9，直接 `(0,j)`，16 个验证扫描 |
| 两种 Long-Term 正式配对 | 10 帧，120×160，450 epoch、54,000 步，实际及有效 batch 8。无 AMP 和 EMA | 120 个选模扫描各 16 窗，每 25 epoch 以第一条边选模 | stride 9，直接 `(0,j)`。Internal 120，External 72 |
| 模块消融 | 10 帧，120×160，10 epoch、1,200 步，有效 batch 8，无 AMP 和 EMA | 16 扫描各 3 窗，每 2 epoch 按窗内累计误差选模 | stride 9。全帧对组直接取边，相邻边组在窗内连乘。16 个验证扫描 |
| 帧对监督与推理对照 | 同一全帧对回归头，10 帧、120×160、10 epoch、1,200 步，两组训练 batch 逐项匹配 | 16 扫描各 3 窗，每 2 epoch 按**相邻边连乘**后的累计误差选模 | 同一 stride 9 下比较相邻连乘与直接跨距边。验证 16，Internal 120 |
| 特征探针与逐层诊断 | 10 帧，120×160，冻结正式检查点。3,840 训练窗拟合 256 维 PCA 和诊断回归头。探针训练 40 epoch，batch 128，AdamW `3e-4` | 120 个选模扫描各 4 窗，以窗内首帧相对误差选模 | Internal 120 扫描各 4 窗，共 480 窗。条件替换与 RMS 诊断使用正式原头 |
| 配对解冻 ViT 尾层 | 同一正式 CAT 检查点起步，10 epoch、1,200 步，batch 8，Adam `1e-5`。两组仅最后一个 ViT block 的可训练性不同 | 120 个选模扫描各 4 窗，每 2 epoch 按首帧相对误差选模 | Internal 同一批 480 窗，分支每次前向均重新计算且 detach 零图像基线 |

上述 120×160 CAT 分支使用冻结 USF-MAE、温度 0.1 与零图像响应消除，各消融明确覆盖的配置除外。正式配对与短训的原生 EfficientNet 使用随机初始化，即使短训复用的 JSON 含有 CAT 专属字段，实际 EfficientNet 入口也只构建 EfficientNet。 [正式归档配置](runs/fairbench_v1_formal/seed_0/longterm/longterm/training/config.json) · [正式 CAT 配置](runs/cat_longterm_native_protocol_seed0/cat_flow/training/config.json) · [短训配置](baselines/cat_flow/configs/cat_longterm_usf_mae.json) · [短训 EfficientNet 入口](runs/cat_longterm_usf_mae_seed0/train_efficientnet_control.py) · [模块消融配置目录](runs/cat_module_ablation_seed0) · [帧对对照配置目录](runs/cat_pair_supervision_seed0) · [探针脚本](runs/cat_longterm_readout_audit/run_audit.py) · [解冻脚本](runs/cat_frontend_stage_audit/tune_vit_tail.py)

## 4 CAT-Flow 适配和实现诊断

| 轨道 | 关键观测 |
|---|---|
| 无预训练 | seed 1 Internal/External GPE 为 115.66/114.52 mm，LPE 为 1.761/1.765 mm。匹配峰值 0.012502 接近 80 token 的均匀概率 0.012500，跨窗条件方差约 `1.5e-14` |
| 训练集 MAE 冻结 | best-EMA 的 Internal GPE/LPE 为 164.94/7.990 mm。相同 12 个扫描上 best-EMA、best-raw、last-EMA、last-raw 的 LPE 分别为 8.064、1.604、2.552、1.215 mm。审计定位到 EMA 滞后、选模代理与实际 ODE 不一致、上采样缓存及弱条件 |
| 直接缩放到 224 的训练集 MAE | 温度降到 0.05 后，真实图像和全零图像的匹配 argmax 仍有 99.56% 相同。去掉零图像响应后，匹配对图像更敏感，12-scan GPE/LPE 仍为 169.15/8.208 mm |
| USF-MAE + 重叠推理 | 修正诊断脚本重复除以 255 后，温度 0.1 和零响应消除使真实/全零 argmax 一致率降到约 1/196。相同 12 个 Internal 扫描上，stride 16、四采样融合使 GPE/LPE 由 152.58/6.984 降为 150.50/3.317 mm。通过局部门槛 3.400 mm，未通过全局门槛 147.287 mm |

USF-MAE 的历史最优检查点保存时已完成 90 次更新，原始权重与 EMA 逐张量相同。历史选模通过 ODE 生成了整窗却只评分 `selected_estimate[:, 1]`。后续加入 31 个累计位姿的选模指标。该变动修正了评分范围，短窗选模与整扫描选模仍会选出不同表现的检查点。 [早期负结果与数据管线审计](FAIRBENCH_RESULTS_SUMMARY.md#35-cat-flow-无预训练适配负结果审计不进入正式表) · [短训记录](runs/cat_flow_usf_mae_short_convergence_seed0/RESULT_ANALYSIS.md) · [拼接策略审计](runs/cat_flow_usf_mae_short_convergence_seed0/STITCHING_REPAIR_AUDIT.md)

真实窗口诊断确认了两个结构问题。原版图像条件直接展平且无帧对位置编码，打乱 31 组条件后，三窗位姿输出最大变化小于 `1.8e-7`。原版 CAT 先乘熵权重，Q-Former 再逐 token 做 LayerNorm，把帧对内权重换成平均值后，四角点误差最大仅变约 `1.5e-5 mm`。修复分别为在展平前加入帧对时间编码，以及将置信度作用于归一化后的 attention value。两项均以独立开关保留。 [条件实现](baselines/cat_flow/models.py) · [回归测试](tests/test_cat_flow.py)

| 16-scan 验证分支 | 选中 epoch | GPE | GLE | LPE | LLE |
|---|---:|---:|---:|---:|---:|
| 当轮原版 | 2 | 409.00 | 350.22 | 5.801 | 5.198 |
| 仅时间编码 | 2 | 179.04 | 158.74 | 6.474 | 5.792 |
| 仅置信度门控 | 3 | 274.67 | 237.11 | 8.661 | 7.185 |
| 两项同时 | 3 | 160.86 | 140.88 | 8.128 | 6.390 |
| 历史 USF-MAE 权重，第一条边选模 | 3（1 起算） | 148.33 | 126.63 | 3.314 | 3.034 |

时间编码相对当轮原版降低 56.2% GPE，16/16 扫描改善，同组 LPE 在 16/16 扫描上升。双修复的 GPE 与 LPE 仍高于同验证集上的历史权重。历史记录使用零起算的 epoch 2，此处换算为第 3 个 epoch。该表支持修复改变了输出及局部/全局取舍，公开 CAT-Flow 论文的效果仍需按论文条件独立复现。 [四分支原始结果](runs/cat_flow_condition_ablation/RESULTS.md) · [历史拼接记录](runs/cat_flow_usf_mae_short_convergence_seed0/STITCHING_REPAIR_AUDIT.md)

## 5 Long-Term 接入和正式配对

224×224 短训先验证功能。在相同 16 个验证扫描上，CAT + Long-Term 的 GPE/LPE 为 **95.26/0.474 mm**，等预算的随机初始化 EfficientNet 为 **89.08/11.512 mm**。当时的归档 EfficientNet 权重在这些验证扫描上为 **18.46/0.196 mm**。更换回归方案后，CAT 的局部误差进入亚毫米范围，但短训排序不能替代正式对比。 [短训结果](runs/cat_longterm_usf_mae_seed0/RESULTS.md)

| 测试集 | 模型 | GPE | GLE | LPE | LLE |
|---|---|---:|---:|---:|---:|
| Internal 120 | 归档 Long-Term | 17.057 | 15.783 | 0.1771 | 0.1611 |
| Internal 120 | CAT + Long-Term | 81.918 | 77.699 | 0.3705 | 0.3643 |
| External 72 | 归档 Long-Term | 16.748 | 16.268 | 0.1724 | 0.1576 |
| External 72 | CAT + Long-Term | 81.827 | 82.600 | 0.3605 | 0.3571 |

原生 Long-Term 选中第 250 个 epoch，首条边选模误差为 0.2031 mm。CAT 选中第 175 个 epoch，选模误差为 0.3827 mm。Internal GPE 增加 **64.86 mm**，External 增加 **65.08 mm**。这项配对控制了采样、训练预算、监督与推理口径，模型及预训练来源仍不同。 [正式配对报告](runs/cat_longterm_native_protocol_seed0/PAIRED_RESULTS.md) · [归档选模记录](runs/fairbench_v1_formal/seed_0/longterm/longterm/training/history.json) · [CAT 选模记录](runs/cat_longterm_native_protocol_seed0/cat_flow/training/history.json)

## 6 模块消融和跨距边对照

### 6.1 八组模块消融

| 分支 | 16-scan 窗内累计误差 | 整扫描 GPE | 整扫描 LPE |
|---|---:|---:|---:|
| CAT + 全帧对回归 | 1.475 | 86.54 | 0.410 |
| CAT 软匹配换成同位置拼接 | 1.501 | 88.45 | 0.413 |
| Q-Former 换成定长平均池化 | 1.510 | 86.81 | 0.414 |
| ViT blocks 换成冻结 patch 投影 | 1.469 | 87.41 | 0.407 |
| 移除帧对时间编码 | 1.536 | 86.71 | 0.422 |
| 启用熵权重 value 门控 | 1.556 | 89.15 | 0.423 |
| 相邻边 Flow Matching | 23.103 | 144.36 | 5.757 |
| 相邻边确定性回归 | 10.324 | 148.05 | 1.775 |

前五个前端变体均以全帧对回归为底座，GPE 与其完整前端之间最多相差约 **2.61 mm**。相邻边两组固定了前端和 9D 位姿表示。由 velocity MSE 和 50 步 ODE 换成确定性 pose MSE 和一次前向，LPE 在 16/16 扫描下降，GPE 均值仍处于 144–148 mm。这里无法继续分开归因于 velocity loss 或 ODE。与全帧对组比较同时涉及预测帧对、损失、坐标表示和窗内位姿生成方式。 [八组结果与逐扫描统计](runs/cat_module_ablation_seed0/RESULTS.md)

### 6.2 训练监督与推理取边

| 120-scan Internal 分支 | GPE | GLE | LPE | LLE |
|---|---:|---:|---:|---:|
| A 只监督 9 条相邻边，推理相邻连乘 | 110.834 | 102.663 | 0.4699 | 0.4455 |
| B 监督全部 45 条边，推理相邻连乘 | 101.678 | 94.618 | 0.4326 | 0.4145 |
| C 复用 B 的权重，推理直接取 `(0,j)` | 82.707 | 78.503 | 0.3777 | 0.3714 |

B 与 A 仅改变进入四角点损失的帧对，GPE 降低 **9.16 mm**，85/120 个扫描改善。C 与 B 共用一个检查点，窗口位置、步长和尾窗规则相同，GPE 再降低 **18.97 mm**，90/120 个扫描改善。16 个验证扫描同序，GPE 为 121.79、112.62、88.56 mm。本轮验证了跨距监督与直接跨距推理的独立收益，两项均为归档 Long-Term 已有机制。 [配对报告](runs/cat_pair_supervision_seed0/RESULTS.md)

## 7 窗内质量和前端分层诊断

### 7.1 跨距误差与冻结特征交叉读出

正式检查点在同一批 480 窗上直接预测帧对，1、3、6、9 帧跨距的四角点误差，归档版分别为 **0.195 / 0.434 / 0.694 / 0.965 mm**，CAT 版分别为 **0.319 / 0.905 / 1.770 / 2.647 mm**。误差在窗内出现并随跨距扩大。整扫描轨迹的分段核对也未发现误差主要集中在窗口锚点后的第一步。 [完整跨距数据](runs/cat_longterm_readout_audit/RESULTS.md)

| 保留全部 Q-Former token 后使用的同规格探针 | EfficientNet 特征 | CAT 特征 | EfficientNet 更准的 Internal 扫描 |
|---|---:|---:|---:|
| 全局线性头 | 0.995 | 1.642 | 118/120 |
| 共享端点头 | 0.617 | 1.456 | 119/120 |

两种头在训练窗口上重新拟合，使用相同 256 维输入、几何指标和选模口径。共享端点形式在两套特征上都改善了可读出误差，CAT 的劣势在换头后继续存在。冻结特征来自分别训练的正式模型，PCA 及轻量探针是诊断接口，结论适用于这些特征的可读出性。 [两种读出结构和池化复核](runs/cat_longterm_readout_audit/RESULTS.md)

### 7.2 ViT、CAT 和 Q-Former 的分层比较

| 冻结同一 CAT 检查点后取出的表征 | 全局线性探针首帧相对误差 | 共享端点探针首帧相对误差 |
|---|---:|---:|
| ViT 的 patch 投影 | 1.815 | 1.497 |
| ViT 最终特征 | 1.787 | 1.469 |
| 同位置拼接加原 CAT 关系投影 | 1.784 | 1.429 |
| CAT 软匹配加关系投影 | 1.792 | 1.441 |
| CAT 加熵权重，Q-Former 前 | 1.849 | 1.456 |
| Q-Former 后保留全部 16 token | 1.711 | 1.460 |
| EfficientNet 特征参照 | 0.995 | 0.617 |

ViT 阶段已有可读出差距。CAT 匹配和加权对共享头的误差只改变约 0.03 mm。同位置拼接复用了在软匹配模式下训练的关系投影器，可把它视为已训练模型的输入替换诊断。Q-Former 压缩后的 token 仍有可读出的线索，共享头误差接近压缩前，全局线性头还有小幅改善。 [分层指标与配置](runs/cat_frontend_stage_audit/RESULTS.md)

从同一正式检查点开始的配对微调中，冻结 ViT 与解冻最后一个 block 均选中第 4 个微调 epoch。两组 Internal 的相邻帧、首帧相对、9 帧误差在四位小数下分别同为 **0.3184、1.4783、2.6474 mm**。解冻分支的权重确有变化，诊断 batch 向 ViT 尾层传递的参数梯度 L2 范数约 `5.94e-8`。因此，这组短程解冻没有修复闭环中的弱条件问题。 [解冻检查点与日志](runs/cat_frontend_stage_audit) · [逐层结果](runs/cat_frontend_stage_audit/RESULTS.md)

### 7.3 正式位姿头对扫描条件的敏感性

保持头权重和帧对时间索引不变，将条件替换为另一扫描或逐位置平均条件。三组四角点误差分别为 **1.4779366、1.4779367、1.4779366 mm**。另一扫描条件导致的位姿参数平均绝对变化约 `7.6e-9`，平均条件约 `5.9e-9`。这直接表明当前检查点几乎不根据扫描条件改变预测。

| 监测层 | 换扫描后的相对 RMS 变化 |
|---|---:|
| ViT 输出 | 63.49% |
| CAT 熵加权后 | 18.76% |
| Q-Former 后 | 0.04952% |
| 位姿头第一层后 | 0.00123% |

相对 RMS 为替换扫描产生的 RMS 差值除以该层信号 RMS，刻画变化幅度而非信息量。最大衰减出现在加权 CAT 到 Q-Former，位姿头继续衰减条件变化。结合换扫测试和探针结果，当前故障可以定位为**表征可读出性偏弱，并且正式位姿头几乎不利用剩余的扫描特异线索**。 [条件替换、信号路径和梯度结果](runs/cat_frontend_stage_audit/RESULTS.md)

## 8 结论与证据边界

- **已确认的实现缺陷。** 旧 Flow 配置的条件时间身份缺失、前置熵缩放被归一化抵消、原 ODE 检查点只用首条边选模。时间编码、归一化后 value 门控以及整窗选模指标均已有实现。正式 CAT + Long-Term 的时间编码已启用，置信度门控沿用关闭设置。
- **已验证的框架行为。** 全帧对监督和直接使用跨距边各自产生可重复的配对收益。换成确定性相邻边回归主要改善当前 Flow 分支的局部误差。正式 CAT + Long-Term 已去除 Flow 仍存在窗内和整扫描差距。
- **当前检查点的主要诊断。** 冻结 ViT 在进入 CAT 匹配前已落后于 EfficientNet。CAT 匹配的单项替换效应小。Q-Former 与位姿头之间的条件敏感性严重衰减，已由跨扫描条件替换证实。分层探针与单层解冻不足以证明某一个组件单独造成完整性能差距，判断单个组件的因果影响，还需要控制训练预算、模块交互和预训练来源。
- **报告范围。** 450 epoch CAT + Long-Term 为使用外部权重的 seed 0 配对。模块消融、帧对对照和尾层解冻也为单 seed，预算各为 1,200 次更新。早期 CAT-Flow 验证及 12 扫描门槛只说明对应适配轨道。正式 Long-Term 的三 seed 汇总仍以 [FairBench 主表](FAIRBENCH_RESULTS_SUMMARY.md) 为准。
