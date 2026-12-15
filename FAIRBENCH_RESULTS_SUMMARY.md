# FairBench-v1 实验结果与方法适配汇总

本文整理 `runs/fairbench_v1_formal` 中六种无定位自由手三维超声重建方法的正式结果、任务适配方式、模型输入输出、监督信号和整扫描推理过程，并记录 UltraNBA 与 GAU-NeRF 测试时位姿 refinement 的可行性实验。所有描述以实际运行配置和归档源码为准，而不是沿用各方法 README 中可能对应原始复现轨道的默认配置。

## 1. 术语与报告口径

| 规范术语 | 定义 | 本文口径 |
|---|---|---|
| GPE | Global Pixel Reconstruction Error | 所有原始分辨率像素相对首帧的三维位置误差，mm，越低越好 |
| GLE | Global Landmark Reconstruction Error | 标志点相对首帧的三维位置误差，mm，越低越好 |
| LPE | Local Pixel Reconstruction Error | 所有原始分辨率像素相对前一帧的三维位置误差，mm，越低越好 |
| LLE | Local Landmark Reconstruction Error | 标志点相对前一帧的三维位置误差，mm，越低越好 |
| Internal test | 受试者 045–049 | 120 个扫描，仅测试，不参与训练或选模 |
| External public validation | 受试者 050–052 | 72 个公开扫描；不是主办方隐藏测试集 |
| Primary result | 预先定义的主评估分支 | NR-Rec-FUS 使用 rigid；RecON 使用 30 轮在线适配 |
| Supplementary variant | 使用同一检查点的附加评估 | NR-Rec-FUS refined；RecON offline（0 轮在线适配） |

## 2. 统一实验协议

- 训练、选模、内部测试和外部公开验证分别使用受试者 `000–039`、`040–044`、`045–049` 和 `050–052`，对应 960、120、120 和 72 个扫描。
- 输入统一为由同一缓存生成的 `120×160` 灰度帧；完整扫描评分恢复到官方 `480×640` 几何和像素坐标。
- 除 RecON 外，每个方法训练 450 个 method-native epoch。RecON 分为 360 个 backbone epoch 和 90 个 discriminator epoch。
- 每个 epoch 含 960 个 method-native item、120 次优化器更新；总计 432,000 items 和 54,000 updates。有效 batch size 为 8。
- 优化器统一为 Adam，学习率 `1×10⁻⁴`，weight decay 为 0，无学习率调度，梯度裁剪阈值为 3，不使用外部预训练权重。
- 每 25 个 epoch 在选模集的每个扫描上评估 16 个固定窗口；正式运行使用 seed 0、1 和 2。
- 该协议匹配的是 item 数与 update 数，而不是输入帧数、FLOPs、显存、墙钟时间或测试时计算量。一个 item 分别包含 2、5、5、10、4 和 16 帧。
- UltraNBA 不接受图像直接输出绝对轨迹，而是为一条已有轨迹逐扫描拟合声学神经场和逐帧修正，因此不参加上述离线训练预算或六个 primary 方法排名。其预定义适配是 `same-seed Long-Term + UltraNBA`，并单独报告每扫描测试时更新数与耗时。
- GAU-NeRF 同样需要带噪初始逐帧轨迹，并针对一个场景联合优化声学场、PSF 与位姿；其预定义适配是 `same-seed Long-Term + GAU-NeRF`，角色仍为 supplementary test-time refinement。由于官方仓库在 2026-12-31 前处于 embargo，本项目只能报告基于论文的独立适配，不能称为官方源码复现。
- 每个 seed 的最终指标先在单个扫描内对帧/像素或标志点取平均，再对扫描等权平均。表中跨 seed 的 `±` 为三个预设 seed 的总体标准差（`ddof=0`）；独立训练运行是跨 seed 统计的实验单位，`n=3`。由于 `n` 很小，本文不报告显著性检验或置信区间。

## 3. 全部正式结果

**表 1｜FairBench-v1 完整汇总。** 数值为三次独立训练的 `mean ± SD`。误差单位为 mm，时间为每扫描模型推理时间（s/scan），均越低越好。粗体仅在六个预定义 primary 结果之间标出最优值；supplementary variant 不参加主排名。

| 方法与评估分支 | 角色 | Internal GPE | Internal GLE | Internal LPE | Internal LLE | Internal time | External GPE | External GLE | External LPE | External LLE | External time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-Frame CNN | Primary | 33.67 ± 1.24 | 31.89 ± 1.34 | 0.222 ± 0.002 | 0.212 ± 0.004 | 0.11 ± 0.00 | 33.06 ± 1.11 | 32.52 ± 1.04 | 0.209 ± 0.001 | 0.204 ± 0.002 | 0.12 ± 0.00 |
| DC²-Net | Primary | 37.22 ± 2.39 | 34.09 ± 2.22 | 0.212 ± 0.006 | 0.199 ± 0.007 | 2.89 ± 0.73 | 37.70 ± 2.65 | 36.57 ± 2.61 | 0.209 ± 0.006 | 0.202 ± 0.006 | 3.15 ± 0.92 |
| MoGLo-Net† | Primary | 122.52 ± 7.81 | 117.40 ± 7.29 | 0.808 ± 0.058 | 0.821 ± 0.056 | 0.77 ± 0.04 | 129.07 ± 11.67 | 131.89 ± 11.70 | 0.811 ± 0.073 | 0.823 ± 0.071 | 0.80 ± 0.05 |
| Long-Term | Primary | **18.25 ± 2.60** | **16.39 ± 2.14** | 0.191 ± 0.016 | 0.172 ± 0.013 | 0.48 ± 0.01 | **17.98 ± 2.21** | **17.36 ± 2.14** | 0.180 ± 0.009 | 0.164 ± 0.009 | 0.49 ± 0.02 |
| NR-Rec-FUS rigid | Primary | 137.47 ± 33.84 | 121.39 ± 31.59 | 2.245 ± 1.155 | 1.955 ± 0.998 | 1.29 ± 0.23 | 137.88 ± 33.39 | 129.77 ± 33.45 | 2.231 ± 1.158 | 1.975 ± 1.023 | 1.39 ± 0.23 |
| NR-Rec-FUS refined | Supplementary | 135.69 ± 33.38 | 120.42 ± 31.33 | 2.193 ± 1.120 | 1.929 ± 0.989 | 1.40 ± 0.17 | 136.11 ± 32.91 | 128.75 ± 33.11 | 2.180 ± 1.123 | 1.947 ± 1.013 | 1.29 ± 0.05 |
| RecON online-30 | Primary | 19.27 ± 0.45 | 18.38 ± 0.25 | **0.156 ± 0.007** | **0.145 ± 0.006** | 90.74 ± 31.21 | 19.68 ± 0.70 | 19.27 ± 0.46 | **0.152 ± 0.008** | **0.146 ± 0.008** | 83.92 ± 23.23 |
| RecON offline-0 | Supplementary | 30.49 ± 7.43 | 28.21 ± 7.14 | 0.199 ± 0.019 | 0.190 ± 0.018 | 2.39 ± 0.50 | 32.39 ± 8.69 | 32.26 ± 8.72 | 0.200 ± 0.018 | 0.195 ± 0.019 | 1.99 ± 0.21 |

† 本行是修复 MoGLo-Net 整扫描推理后的重评估结果：两个运动头取平均后，先用 `chain_relative` 将四个相邻图像变换累积为窗口首帧相对变换，再通过 `spatial @ T_image @ spatial⁻¹` 转到工具坐标并拼接。旧正式目录中 GPE 约 87–89 mm 的缺陷结果仅保留作审计记录；修复结果位于 `runs/fairbench_v1_moglo_fixed`。时间来自三 seed 独占 GPU 的串行推理复测，不使用六项评估并发运行时受资源竞争影响的计时。

### 3.1 UltraNBA 单扫描公开预算审计（不进入正式表）

UltraNBA 的公开配方是每个扫描独立进行 200,000 次测试时更新，论文正文则写 500,000 次；两者都无法与表 1 的离线模型直接按 54,000 次训练更新比较。为验证实现、收敛方向和真实成本，固定使用 seed 0 Long-Term 最优检查点初始化，在 internal-test 扫描 `045/LH_Par_C_DtP`（399 帧）上完成公开配置的 200,000 次更新，平均每帧约 501 次。由于只覆盖一个扫描和一个 seed，该结果是 full-budget single-scan audit，不是正式跨扫描结果。

| 分支 | GPE | GLE | LPE | LLE | 测试时成本 |
|---|---:|---:|---:|---:|---:|
| Long-Term initializer | 28.8376 | 33.6400 | 0.2033 | 0.1482 | 0.59 s/scan |
| + UltraNBA 原公开配方 200k | 29.7791 | 34.3039 | 0.5419 | 0.5067 | 1444.06 s refinement |
| + UltraNBA 稳定化候选 200k | 28.8376 | 33.6400 | 0.2033 | 0.1481 | 1998.69 s refinement |
| + 本扫描 1% post-hoc gate | 28.8376 | 33.6400 | 0.2033 | 0.1482 | 拒绝候选，回退 initializer |

原公开配方中，固定首/中/末三帧无随机散射监控损失从 0.59142 降至 0.53090，但平均/最大旋转修正达到 1.18°/2.41°，造成明显局部恶化。按累计消融顺序加入首帧锚定、旋转/平移参数分组和幅值/速度/加速度时间正则后，200k 候选的 GPE/GLE/LPE/LLE 为 `28.837634/33.639976/0.203323/0.148132 mm`；平均/最大旋转仅 `1.98e-5°/4.99e-5°`，平移为 0。修复消除了崩坏，但候选实质上是恒等修正，不能宣称精度提升。

该扫描最终固定声学场上的 candidate pose 改善约为 0%，所以此前提出的 1% post-hoc gate 在此处恰好回退 Long-Term initializer。但第 3.4 节的 validation 可观测性审计证明该阈值并不安全：它接受的 4 个扰动候选全部造成超过 1% 的 LPE 恶化。当前部署因此不是改用另一个阈值，而是显式设置 `pose_application_enabled=false`，始终返回 initializer，同时保留 `optimized_correction` 供研究审计。不启动 192×3 全量。

### 3.2 GAU-NeRF 单扫描论文预算审计（不进入正式表）

GAU-NeRF 的正文配方是每场景 200,000 次更新、每次随机采 16,384 条 ray，并在 A40 上约训练 2 小时；表 5 的 phantom 时间为 2:23。本项目固定同一个 seed 0 Long-Term 检查点和 `045/LH_Par_C_DtP` 扫描，完成 200,000 次 paper-based adaptation 更新。该扫描仍只有一个 sweep，而原论文的关键约束来自多个重叠 sweep；此外官方源码尚未越过 2026-12-31 embargo。因此这是“论文预算的独立适配审计”，不是官方源码结果或跨扫描正式结果。

| 分支 | GPE | GLE | LPE | LLE | 测试时成本 |
|---|---:|---:|---:|---:|---:|
| Long-Term initializer | 28.8376 | 33.6400 | 0.2033 | 0.1482 | 0.60 s/scan |
| + GAU-NeRF 原适配 200k | 28.1843 | 33.5426 | 1.7087 | 1.6528 | 2580.93 s refinement |
| + GAU-NeRF 稳定化候选 200k | 28.8889 | 33.6949 | 0.2034 | 0.1482 | 3231.83 s refinement* |
| + 本扫描 1% post-hoc gate | 28.8376 | 33.6400 | 0.2033 | 0.1482 | 拒绝候选，回退 initializer |

原适配把不同随机帧的“上一迭代坐标梯度”互相平均，且每帧自由位姿缺少足够的时间约束；固定首/中/末帧 MSE 虽从 0.021342 降至 0.004547，平均/最大旋转却达到 2.84°/7.73°，LPE/LLE 分别升至约 8.4 倍和 11.2 倍。修复将梯度历史按 frame key 保存，并依次加入首帧锚定、低频控制点、位姿时间正则、旋转/平移学习率分组、160k 场预热后冻结和 `1°/2 mm` trust region。200k 候选的平均/最大旋转为 `0.0251°/0.0502°`，平均/最大平移为 `0.1328/0.2655 mm`，局部崩坏消失，但四项指标仍全部轻微差于初始化。*3231.83 s 的后程受到同卡外部进程竞争，不能与旧耗时作纯算法速度比较。

在该扫描最终固定场上，9 帧确定性 pose-only 光度损失为 `0.00203438 → 0.00202475`，相对改善约 0.47%，所以此前提出的 1% post-hoc gate 恰好回退 initializer。但 validation 审计中，1% gate 错误接受 2/3 个 clean 输入和一个使 LPE 恶化 24.2% 的旋转候选，同时拒绝三个平均恢复 5.42% LPE 的低频平移候选。当前部署显式禁用候选应用；修复成功的结论只剩“约束可阻止原始局部崩坏”，不是“存在可部署增益”。不启动 192×3 全量。

### 3.3 缩减预算累计消融与三扫描检查

5k 累计消融首先验证每一项修复是否降低局部失效，再检查 internal-test manifest 前三个扫描。UltraNBA 的时间正则三扫描均值从 initializer `GPE/GLE/LPE/LLE = 19.381834/19.592114/0.179334/0.161070` 变为 `19.376429/19.591704/0.179413/0.160247 mm`：崩坏消失，但 LPE 微增约 `0.00008 mm`。GAU-NeRF 候选变为 `19.379601/19.568836/0.179282/0.160970 mm`，四项仅数值级微小改善。由于这些扫描参与了修复选择和 gate 提议，本节必须标记为 post-hoc exploratory evidence，不再称为正式验证。消融详情见 `runs/refiner_fix_ablation_5k/SUMMARY.md`。

### 3.4 Validation-only 合成扰动可观测性审计

为避免继续使用 internal-test 调参，在 subjects 040–044 中预先固定短/中/长三个扫描（358/480/606 帧），从 tracked truth 构造 clean、1°旋转漂移、2 mm 平移漂移、1°/2 mm 平滑组合漂移和 0.5°/1 mm 高频抖动。真值只用于构造与最终评分，不进入 `refine`。两方法各运行 15 个独立 5k case，并离线扫描 0%–5% 的 pose-only 光度 gate。

| 方法 | 四项均改善 | LPE 改善 | 1% gate 接受的扰动 | clean 错误接受 | 接受后 >1% LPE 恶化 | 光度增益 vs LPE 恢复 Spearman | 决策 |
|---|---:|---:|---:|---:|---:|---:|---|
| UltraNBA | 0/12 | 1/12 | 4/12 | 0/3 | 4/4 | −0.727 | 禁用自动应用 |
| GAU-NeRF | 4/12 | 6/12 | 1/12 | 2/3 | 1/1 | −0.287 | 禁用自动应用 |

UltraNBA 的 1% gate 在 606 帧扫描上接受四类扰动，低频三类分别把 LPE 恶化约 40.4、51.4 和 12.9 倍。GAU-NeRF 对三个低频平移 case 平均恢复 5.42% LPE，说明低频参数化有有限机制信号；但这些有效候选全部被 1% gate 拒绝。相反，两个 clean 候选和一个使 LPE 恶化 24.2% 的旋转候选被接受。UltraNBA 2%、GAU-NeRF 5% 是首次拒绝所有观察候选的阈值，但都接受 0/12 个有扰动 case，只是“全部拒绝”而非有效校准。完整报告见 `runs/refiner_observability_validation_5k/REPORT.md`。

### 3.5 CAT-Flow 无预训练适配负结果审计（不进入正式表）

`runs/fairbench_v1_cat_flow` 中的 seed 0 和 seed 1 统一定义为“无预训练适配的负结果审计”，不是论文复现结果，也不参加表 1 排名。seed 0 按审计决策在完成 340/450 个 epoch 后中止，最佳选模距离为 1.643622 mm（epoch 275）；seed 1 完成 450 个 epoch，最佳选模距离为 1.576040 mm（epoch 450），Internal/External GPE 分别为 115.663/114.517 mm，LPE 分别为 1.761/1.765 mm。

seed 1 最佳检查点的平均熵置信度仅 `3.0e-10`，最大匹配概率 `0.012502` 与 80 tokens 的均匀概率 `0.012500` 不可区分，跨窗口 conditioning 方差为 `1.5e-14`。因此该轨道的 CAT token 已实质塌缩，结果支持“缺少论文关键预训练与配置导致当前适配失败”，不支持“CAT-Flow 方案本身无效”。替代轨道只在 FairBench 训练受试者 B-mode 帧上进行 MAE 预训练，冻结 ViT-B 编码器，并恢复 `224×224`、`14×14=196` tokens、EMA 和有效 batch 32；它仍不等同于论文所用的大规模多解剖 B-mode 预训练。

替代轨道 seed 0 已完成 450 epoch，但预定义 best-EMA 正式结果进一步恶化：Internal/External GPE 为 `164.94/164.58 mm`，LPE 为 `7.990/7.990 mm`。故障隔离表明这不是几何口径变化：相同 12 个 Internal 扫描上，best-EMA/best-raw/last-EMA/last-raw 的 LPE 分别为 `8.064/1.604/2.552/1.215 mm`。完整后验 last-raw Internal/External LPE 为 `1.259/1.254 mm`，但 GPE 仍为 `112.90/111.73 mm`。正式崩坏的直接原因是 `EMA=0.9999` 在仅 13,500 次更新下严重滞后，以及用单次 velocity endpoint proxy 选择 50-step ODE 模型；更深层失败则来自 120×160 缓存上采样成伪 224 输入、MAE correspondence 仍近均匀、不同窗口的 velocity 方差仅 `1.8e-8–1.1e-7`。last-raw 只作 post-hoc 诊断，不能替代预定义结果；seed 1 暂不启动。

后续修复审计已改用原始 480×640 帧直接缩放的 native 224 输入、EMA 0.999 + 100-update warm-up、固定 16 扫描的 50-step ODE 选模和有效 batch 32。五轮 native-source MAE 将验证重建 loss 降至 `0.44422`，但 temperature 1.0 下 confidence/peak 仍只有 `5.20e-5/0.005343`。降温到 0.05 虽把 confidence 提高到 `0.02079`，真实 B-mode 与全零图像的匹配 argmax 却有 `99.56%` 相同，证明只是锐化绝对位置先验；其 epoch 5/10/15 ODE 距离 `11.16/8.89/7.06 mm` 均差于 matched control 的 `6.51/5.26/4.38 mm`。去除 frozen encoder 零图像响应后匹配变为图像相关，但 epoch-10 的 12-scan Internal GPE/LPE 为 `169.15/8.208 mm`，仍差于 native-224 control 的 `147.29/3.400 mm`。因此两条修复分支均按 gate 中止，seed 1 继续暂停；完整证据见 native-224 repair audit。

联网后新增的 USF-MAE 外部预训练轨道使用经 43 个公开超声数据集训练 100 epoch 的标准 MAE ViT-B/16；权重 SHA256 为 `f815c629878c17136985af9f4fdc81c2cfa02a94e4d992c026699957f75ccb66`。修复诊断脚本对 `[0,1]` 帧重复除以 255 的错误后，零图像响应消除使 temperature 0.1 的 confidence/peak 达到 `0.511/0.364`，真实/零图像 argmax agreement 降至随机基线 `1/196`。五轮短收敛的最佳单窗 ODE 距离为 epoch 2 的 `5.004 mm`，但相同 12-scan Internal 全扫描 gate 仅得 `GPE/LPE = 152.576/6.984 mm`，仍差于 native-224 control 的 `147.287/3.400 mm`。最佳 raw/EMA 在 90 次更新时逐张量完全相同，排除 EMA 滞后；剩余失败定位为单窗选模与多窗随机 ODE 拼接不一致。该轨道标记 `external_pretraining=true`，不进入公平主表，不启动 seed 1 或 120+72 全量；完整记录见外部预训练短收敛审计。

针对该不一致，现已实现 CAT-Flow 专用的重叠窗口 adjacent-edge 融合：各窗口首帧相对轨迹先转为相邻变换，同一 edge 的 rotation-6D 与平移在窗口和 ODE 样本间平均，旋转投影回 SO(3) 后再组成整扫描轨迹；支持可配置 stride、多 ODE 样本和 zero-noise 消融，旧 checkpoint 默认行为仍可复现。另修复选模只评分 `selected_estimate[:,1]` 的缺陷，新增 32 帧整窗 31 个累计位姿的 `trajectory_distance_mm`，USF-MAE 后续按此指标选模。相关 34 项测试通过，但 2026-11-24 容器 GPU 设备节点消失，validation-only 数值消融尚未执行；在 subjects 040–044 固定策略前不得再次读取 Internal 045–049。

2026-11-25 完成 validation-only 消融后固定 `edge fusion + stride 16 + 4 ODE samples`：16-scan validation 的 GPE/GLE/LPE/LLE 为 `148.330/126.627/3.314/3.034 mm`，相对 legacy 的 `151.405/124.471/6.900/5.544 mm` 在 GPE/LPE/LLE 上改善。随后解锁的相同 Internal 12-scan gate 为 `150.499/123.687/3.317/2.603 mm`；LPE 已通过 `<3.400 mm` 且12/12扫描均改善，但 GPE 仍未达到 `<147.287 mm`。epoch-4 last 在同一 validation 策略下为 `176.408/164.557/6.733/6.026 mm`，排除简单换用现有 last checkpoint。结论更新为：多样本重叠融合修复了主要局部随机抖动，剩余失败是系统性累计漂移，下一轮必须加入整窗累计轨迹训练目标；seed 1 与120+72全量继续停止。

### 3.6 Long-Term 的 SCC-Net 前臂超声指标补评

使用正式归档中 seed 0、1、2 的整扫描预测和跟踪真值。每个 seed 覆盖 120 条内部测试扫描和 72 条外部公开验证扫描。每条扫描等权，表中 `±` 为三个 seed 的扫描均值的总体标准差。

| 数据划分 | RTE ↓ (mm) | RRE ↓ (°) | ATE ↓ (mm) | F-Drift ↓ (mm) | FDR ↓ (%) |
|---|---:|---:|---:|---:|---:|
| FairBench 内部测试 | 0.180 ± 0.015 | 0.088 ± 0.007 | 20.20 ± 3.32 | 32.89 ± 6.11 | 19.23 ± 3.63 |
| FairBench 外部公开验证 | 0.170 ± 0.009 | 0.080 ± 0.004 | 19.86 ± 2.87 | 32.24 ± 5.24 | 18.85 ± 3.16 |
| SCC-Net 表 1 的 LongTerm（论文均值） | 0.203 | 0.080 | 25.84 | 38.92 | 20.61 |

补评固定首帧来对齐跟踪和预测轨迹，以标定后的原始超声图像中心为轨迹参考点。RTE 和 RRE 分别是相邻帧相对变换残差的平均平移范数和平均旋转角。ATE 是逐帧位置误差的 RMSE，F-Drift 是末帧位置误差，FDR 是 F-Drift 占真值轨迹长度的百分比。真值轨迹长度由相邻帧位移的范数逐步求和。

公开正文给出 FDR 的比值定义，轨迹参考点、ATE 的归约方式及对齐约定仍有实现选择。补评同时存储工具原点口径和逐帧位置误差的算术均值。以内部测试为例，图像中心的 ATE RMSE 为 20.20 mm，算术均值为 17.50 mm，改用跟踪工具原点时 ATE RMSE 为 29.32 mm。论文按受试者做 3∶1∶1 划分，作者反馈说明其测试使用不同起始帧采样出的时间窗。表中论文行用于核对误差量级。Fréchet 距离用于论文的手掌光声实验。[SCC-Net 正文表 1 与第 3 节](https://papers.miccai.org/miccai-2026/paper/0978_paper.pdf#page=6) · [MICCAI 作者反馈](https://papers.miccai.org/miccai-2026/1004-Paper0978.html#authorFeedback-id)

576 份扫描记录均与 FairBench 清单一致。1,740 个评分文件通过原归档 SHA-256 校验，位姿、标志点和标定对照公开数据一致。独立重算的逐标志点误差与存档最大相差 `2.0×10⁻¹² mm`，全量扫描的像素网格抽样复核中，逐扫描 GPE 和 LPE 与原评分最大分别相差 `0.0044 mm` 和 `0.000028 mm`。[逐扫描指标与汇总](ccfa-workfiles/experiments/sccnet-forearm-metrics/longterm.json) · [补评脚本](scripts/score_sccnet_archive.py)

用归档源码和原始检查点在 RTX 3090 上复跑，每个 seed 和数据划分各抽取一条原始扫描。六条扫描的逐帧变换及全分辨率 GPE、GLE、LPE、LLE 与归档结果完全一致，三个检查点也通过 SHA-256 校验。用 CPU 对同一批归档预测重算四项分数的最大差值为 `3.4×10⁻¹² mm`，在 CPU 上重新推理后再评分的最大差值为 `0.0272 mm`。[复跑记录](ccfa-workfiles/experiments/sccnet-forearm-metrics/longterm_replay.json)

```bash
/data/qty/anaconda3/bin/python -m scripts.score_sccnet_archive \
  runs/fairbench_v1_formal/seed_{0,1,2}/longterm/longterm/{internal_test,external_val} \
  --output ccfa-workfiles/experiments/sccnet-forearm-metrics/longterm.json
```

### 3.7 DC²-Net、MoGLo-Net 和 PLPPI 的 SCC-Net 指标补评

沿用 §3.6 的全分辨率图像中心、首帧对齐和 ATE RMSE。DC²-Net 与修复后 MoGLo-Net 均使用 seed 0、1、2，`±` 为跨 seed 总体标准差。PLPPI 是期刊结构的 FairBench 适配，使用已训练的 seed 0 检查点，归档配置中的 MSE 权重为 2.0，排序 margin 为 0.2。每个 seed 均覆盖 120 条内部测试和 72 条外部公开验证扫描。DCL-Net 在 SCC-Net 的论文表 1 中有结果，在当前项目没有对应归档。[SCC-Net 表 1](https://papers.miccai.org/miccai-2026/paper/0978_paper.pdf#page=6)

| 方法 | 划分 | RTE ↓ (mm) | RRE ↓ (°) | ATE ↓ (mm) | F-Drift ↓ (mm) | FDR ↓ (%) |
|---|---|---:|---:|---:|---:|---:|
| DC²-Net | 内部测试 | 0.200 ± 0.006 | 0.096 ± 0.004 | 41.14 ± 2.95 | 69.39 ± 6.30 | 40.59 ± 3.64 |
| DC²-Net | 外部公开验证 | 0.197 ± 0.007 | 0.092 ± 0.006 | 41.57 ± 3.25 | 70.56 ± 6.40 | 41.59 ± 3.78 |
| MoGLo-Net（修复后） | 内部测试 | 0.796 ± 0.060 | 0.152 ± 0.002 | 139.60 ± 9.87 | 227.50 ± 19.53 | 134.47 ± 12.22 |
| MoGLo-Net（修复后） | 外部公开验证 | 0.801 ± 0.075 | 0.142 ± 0.002 | 147.11 ± 14.40 | 231.51 ± 24.43 | 135.04 ± 13.86 |
| PLPPI（seed 0） | 内部测试 | 1.481 | 1.282 | 146.76 | 222.89 | 131.74 |
| PLPPI（seed 0） | 外部公开验证 | 1.405 | 1.210 | 143.01 | 215.33 | 127.85 |

DC²-Net 内部测试的平均 RTE 为 0.200 mm，接近 Long-Term 的 0.180 mm，FDR 为 40.59%，约为 Long-Term 的 2.11 倍。MoGLo-Net 和 PLPPI 已出现较大的相邻帧误差，两个划分的平均 FDR 均超过 100%，说明末帧误差相对真值路径长度很大。与 Long-Term 的 seed 0 在同一批 192 条扫描上逐条配对，PLPPI 的五项误差均更高。对照 SCC-Net 表 1，DC²-Net 论文行的 FDR 为 29.77%，MoGLo 和 PLPPI 的论文行分别为 18.88% 和 21.47%。作者的划分和时间窗策略与 FairBench 有别，论文数值用于核对误差量级，归档相符性以复跑为依据。[DC²-Net 与 MoGLo-Net 逐扫描结果](ccfa-workfiles/experiments/sccnet-forearm-metrics/dc2_moglo.json) · [PLPPI 逐扫描结果](ccfa-workfiles/experiments/sccnet-forearm-metrics/plppi.json)

三种方法的 1,344 份记录均通过扫描清单、原始位姿、标志点、标定和旧评分的交叉核对。DC²-Net 保存的首帧变换有约 `7.6×10⁻⁶ mm` 的标定舍入，补评先精确锚定预测首帧，原评分复核使用原始变换。RTX 3090 上每种方法抽样复跑六条扫描，18 条的逐帧变换和原分辨率 GPE、GLE、LPE、LLE 均精确匹配。DC²-Net 的 1,740 个评分文件与原归档 SHA-256 匹配，修复后 MoGLo-Net 和中断的 PLPPI 原评估目录没有对应的评分文件哈希清单。[DC²-Net 复跑](ccfa-workfiles/experiments/sccnet-forearm-metrics/dc2_replay.json) · [MoGLo-Net 复跑](ccfa-workfiles/experiments/sccnet-forearm-metrics/moglo_replay.json) · [PLPPI 复跑](ccfa-workfiles/experiments/sccnet-forearm-metrics/plppi_replay.json)

PLPPI 在新目录保留原评估的 37 条完整扫描，用原检查点和源码补齐 83 条内部测试与 72 条公开验证。接续时重跑的第 38 条与原日志中的四项 FairBench 分数和四项期刊几何分数逐项一致。全部扫描的图像中心 F-Drift 与 PLPPI 原指标 FD 的最大绝对差约为 `1.8×10⁻¹² mm`。[接续来源记录](runs/plppi_journal_fairbench_recovered/seed_0/plppi/recovery.json)

## 4. 模型输入、输出与监督信号

**表 2｜实际 FairBench 模型接口。** “模型输出”指神经网络内部预测；所有刚性方法随后由统一评估器转换为官方 GP/GL/LP/LL 位移场并计算表 1 的四项误差。

| 方法 | 单个训练 item 的模型输入 | 模型内部输出 | 跟踪监督与训练目标 | 完整扫描推理 |
|---|---|---|---|---|
| 2-Frame CNN | `[B,2,120,160]`；两张相邻灰度帧作为两个通道 | `[B,6]`；相邻图像坐标变换，平移 mm + XYZ Euler 角（degree） | 由跟踪位姿和标定计算相邻图像变换；直接对六个参数做 MSE | 预测所有相邻帧对，角度转为 rad，逐边累积为首帧相对轨迹，再转换到工具坐标 |
| DC²-Net | `[B,4,5,120,160]`；同一扫描的 4 个重叠五帧段，送入 3D ResNeXt 时展平为 `[4B,1,5,H,W]` | 每个五帧段一个 `[6]`；该段四条相邻边的平均平移/旋转 | 目标是四个相邻图像变换在 6-DoF 参数空间的均值；损失为 `5×MSE + Pearson case correlation + margin ranking` | 滑动所有五帧窗；将每窗的平均运动分配给其覆盖的四条边，对重叠预测取平均后逐边累积 |
| MoGLo-Net | `[B,5,1,120,160]`；五张连续灰度帧 | `[B,2,4,6]`；local/global 两个头分别预测四个相邻图像变换（平移 + axis-angle） | 跟踪位姿生成四个相邻图像变换并按 `motion_scale` 归一化；两个头使用 Smooth-L1（MME）+ cosine correlation，末对 embedding 使用 triplet loss | 平均两个头，在窗口内累积四个相邻图像变换，通过标定共轭转换到工具坐标，再按步长 4 拼接窗口并补齐尾窗 |
| Long-Term | `[B,10,120,160]`；十帧作为 EfficientNet-B1 的十个输入通道 | `[B,45,6]`；十帧所有无序帧对的刚性变换 | 跟踪位姿生成 45 个工具坐标相对变换；将预测/真值变换作用于四个图像角点，在工具坐标中计算三维点 MSE | 每个窗口选取 `(0,j)` 的 9 个长距离预测，按步长 9 拼接为整扫描工具轨迹；重叠帧保留已有估计并补齐尾窗 |
| NR-Rec-FUS | `[B,4,120,160]`；四帧作为 EfficientNet-B0 的四个输入通道，并据预测几何生成三维体 | 三个首帧相对 rigid 6-DoF；以及 `[B,3,32,64,64]` 毫米形变场和 refined 点位置 | rigid/refined 全像素三维位置 MSE；预测体与真值体的占据区域 volume MSE；形变场 bending energy。真值位姿只进入损失，不进入体边界预测；无非刚性位移真值 | rigid 分支按步长 3 拼接首帧相对预测；refined 分支再以整扫描预测几何生成体和一个全局形变场。主结果预先定义为 rigid，refined 为附加结果 |
| RecON | 16 帧先变为 `[B,15,6,120,160]`；每条相邻边含两帧、两张边缘图和两通道 Farnebäck 光流 | backbone 输出 `[B,15,6]` 相邻运动；3D discriminator 输出体级真假 logit | backbone：平移 L1、缩放后的 Euler 角 L1、motion correlation、feature/motion regularizer；discriminator：真实轨迹体与预测轨迹体的 BCE | 整段扫描直接预测相邻运动并累积。Primary 在每个测试扫描上从同一离线权重开始，用训练集 PSC 回放库、GAS 和 FCC 无标签在线更新 30 轮；offline-0 不更新 |
| Long-Term + UltraNBA | 整扫描 `120×160` uint8 帧、标定和 same-seed Long-Term 初始轨迹；不读取测试真值位姿 | 每扫描一个 BARF 声学场，输出 attenuation/reflection/scatter amplitude；锚定的平滑 `se(3)` 修正表 | 无标签测试时 L2+SSIM；神经场与旋转/平移分组 Adam；位姿幅值/速度/加速度正则；首帧固定 | validation 证明光度 gate 与几何恢复负相关；候选只保存审计，`pose_application_enabled=false` 时严格返回 initializer |
| Long-Term + GAU-NeRF | 整扫描 `120×160` uint8 帧、标定和 same-seed Long-Term 初始轨迹；不读取测试真值位姿 | 每扫描一个 8×256 BARF 场、空间可变 3×3 可分 PSF，以及一个全扫描低频 6-DoF 控制段 | 无标签 MSE；梯度历史按同一 frame key 重加权；位姿时间正则；先拟合场、后冻结场优化 trust-region 位姿；首帧固定 | validation 未找到可分离有效/有害候选的光度阈值；候选只保存审计，最终严格返回 initializer |

## 5. 每种方法针对本任务的适配

**表 3｜论文/公开实现到 TUS-REC2024 FairBench-v1 的调整。** “保留”描述核心方法结构，“调整”描述会影响数值可比性的实现变化。

| 方法 | 实现来源与保留内容 | FairBench-v1 的主要调整 | 复现边界 |
|---|---|---|---|
| 2-Frame CNN | 原论文未提供官方训练代码；依据 DualTrack 中的第三方 `Prevost2018ConvNet` 保留浅层四卷积、两全连接和直接 6-DoF MSE | 将固定输入扩展到 `120×160`；FairBench 关闭水平翻转、反向扫描和跳帧增强；每扫描每 epoch 采一对；统一为 450 epoch、Adam `1×10⁻⁴`、无预训练/调度 | 经典 2018 CNN 基线的任务适配，不是原论文私有 800 扫描和 IMU 实验的数值复现 |
| DC²-Net | 未找到作者源码；依据论文独立实现 3D ResNeXt-50、末级时空注意力和三项损失 | 前列腺扇形 ROI/`224×224` 改为前臂线阵全图 `120×160`；每 case 使用 4 个重叠窗而非枚举全部窗；受显存约束使用物理 batch 2 + 梯度累积到 8；取消论文学习率调度并使用统一训练预算 | 方法级独立实现，不是源码级复刻；推理采用论文式平均运动覆盖聚合 |
| MoGLo-Net | 基于公开 US3D 设计保留共享编码器、patch correlation、global-local attention、双 LSTM 运动头及 MME/correlation/triplet | Forearm_Main、`256×256`、1001 epoch 和特定 `y_scale` 改为 TUS 受试者划分、`120×160`、统一 450 epoch 与 motion scaling | 训练适配有明确来源，推理语义已修复并重评估；当前结果表明该任务适配仍有明显相邻运动误差和整扫描累积漂移，不能直接外推为原论文方法能力 |
| Long-Term | 保留十帧上下文、EfficientNet-B1、45 个全帧对预测和四角点几何监督 | 改用 TUS 标定、公开受试者划分、统一 `120×160`、无预训练和统一优化预算；训练窗口为连续十帧，推理使用 `(0,j)` 长距离边拼接 | 可用于同协议的长时依赖基线，但不能直接对照旧数据和交叉验证下的论文表格 |
| NR-Rec-FUS | 参考作者 `rec_reg` 思路，保留“刚性位姿 → 三维体 → 非刚性配准”的端到端结构 | 100 帧改为 4 帧；采用 EfficientNet-B0、紧凑 3D U-Net、自适应 `32×64×64` 网格、最大 5 mm 直接位移、首帧锚定和额外 refined 点监督；未复刻 PCA 坐标优化、1 mm 固定网格、速度场积分或元学习 | 独立任务适配且与原方法差异最大；当前跨 seed 高方差，应报告为适配失败/不稳定基线，而非原论文方法能力 |
| RecON | 依据作者公开代码保留 ResNet-18 + ConvLSTM、3D ResNet-10、PSC/GAS/FCC 和逐扫描在线学习 | FairBench 使用连续 16 帧、`120×160`、CPU Farnebäck 光流、固定 `32×64×64` 三线性体重建、无 ImageNet 预训练、无学习率调度、360+90 离线 epoch、960 项训练集 PSC bank；测试时仍保留 30 轮在线更新 | Primary 精度包含大量测试时优化，因此训练预算受控但推理计算不匹配；offline-0 是必要的效率/机制对照 |
| UltraNBA | 基于官方 commit `2039995` 保留 patient/scan-specific BARF、`se(3)` 左修正和声学物理渲染 | 以 same-seed Long-Term 替代 tracked/noisy-pose 初始化；统一缓存/缩放标定；修复 `c2f` 接线；新增锚定位姿表、时间正则、参数分组、trust region 与候选审计 | 它是已有轨迹 refiner，不是独立 trackerless 方法。稳定化可抑制旧崩坏，但 validation 证明光度目标不能安全选择候选；自动位姿应用已禁用 |
| GAU-NeRF | 官方仓库仍为 embargo 占位符；依据正文独立实现五参数 Ultra-NeRF renderer、8×256 BARF、Gaussian-SVD 可分 PSF、CB scatter、Gram-Schmidt 位姿和公式 11–13 的梯度重加权 | 以 same-seed Long-Term 替代 tracked multi-sweep 初始化；梯度历史改为同 frame key；新增全扫描低频锚定位姿、时间正则、场/位姿分阶段、trust region 与候选审计 | 这是论文级独立适配，不是源码复刻。低频平移偶有恢复，但光度分数不能区分有效/有害候选；自动应用已禁用，任何结果只能评价当前适配 |

## 6. 结果解释与证据边界

1. **全局轨迹。** 在可用于主排名的结果中，Long-Term 的 Internal/External GPE 分别为 18.25/17.98 mm，均值上最好；十帧长距离边降低了逐帧累积漂移。
2. **局部运动。** RecON online-30 的 Internal/External LPE 分别为 0.156/0.152 mm，局部指标最好且跨 seed 最稳定。其 GPE 略高于 Long-Term，说明在线适配改善相邻运动但仍存在少数长尾轨迹。
3. **测试时计算。** RecON 从 offline-0 到 online-30 的 GPE 下降约 37%–39%，但推理从约 2 s/scan 增至约 84–91 s/scan。它的精度优势不能解释为等推理计算量下的优势。
4. **NR-Rec-FUS。** refined 相比 rigid 仅改善约 1%–2%，而跨 seed SD 很大；四帧短窗口选模未能约束整扫描拼接误差。当前结果支持“该适配未稳定工作”，不支持“原论文方法本身较弱”。
5. **MoGLo-Net。** 修复推理语义后，Internal/External GPE 为 122.52/129.07 mm，LPE 为 0.808/0.811 mm；正确累积相邻变换后暴露出明显的逐边误差和长期漂移。该结果支持“当前 FairBench 适配未稳定工作”，但不能外推为公开原方法在其原始数据和训练配方下的能力。
6. **泛化边界。** Internal 与 External 的均值总体接近，未出现明显的公开外部集崩溃；但 050–052 仍是公开验证集，不是主办方隐藏测试集，不能据此声明挑战赛测试泛化。
7. **UltraNBA。** 稳定化 200k 审计把旧配方 LPE 0.5419 压回 0.2033 mm，但 validation 合成扰动中四项同时改善为 0/12，1% gate 接受的 4 个候选全部有害，光度—LPE 恢复 Spearman 为 −0.727。当前 single-sweep 路线收口为负结果，候选自动应用已禁用；这不足以否定原论文 tracked 小噪声设定。
8. **GAU-NeRF。** 稳定化消除原始抖动，且低频平移平均恢复 5.42% LPE，说明参数化存在有限信号；但 1% gate 错误接受 clean/有害候选并拒绝有效平移候选，没有非平凡安全阈值。只有引入 multi-sweep 重叠、显式对应或外部位姿先验后才值得重开，不能评价作者尚未公开的实现。

## 7. 可靠性状态与后续动作

| 优先级 | 项目 | 当前证据 | 必要动作 |
|---|---|---|---|
| 已解决 | MoGLo-Net 整扫描推理 | 已补齐窗口内 `chain_relative`、图像到工具坐标共轭转换及非单位标定回归测试；三 seed 的 120/72 扫描均已重评估 | 保留旧结果作审计记录，后续不得与修复结果混用 |
| P1 | MoGLo-Net 适配性能 | 修复后 Internal/External GPE 为 122.52/129.07 mm，跨 seed SD 为 7.81/11.67 mm | 检查逐边平移/旋转偏差、扫描长度与漂移关系及窗口边界误差，再决定是否调整损失、选模指标或重训 |
| P1 | NR-Rec-FUS 稳定性 | 三 seed 的局部与全局误差表现出不同失效模式，refined 增益很小 | 增加 rigid/refined 逐扫描诊断、窗口长度与选模指标消融；未解决前标为高方差失败基线 |
| P1 | RecON 公平性 | Primary 使用 30 轮测试时在线优化，推理时间高两个数量级 | 主表同时保留 online 与 offline，并在任何结论中显式写明测试时计算差异 |
| P2 | 统计强度 | 仅三个独立训练 seed | 保留各 seed 原始值和逐扫描结果；若要做显著性声明，应增加 seed 或采用预先定义的配对层级模型，不能把扫描数当作独立训练重复 |
| 已收口/负结果 | UltraNBA 神经场位姿修复 | validation 12 个扰动中四项改善 0/12；1% gate 接受 4/12 且全部 LPE 恶化；ρ(photo,LPE recovery)=−0.727 | 禁用自动 pose 应用，不启动 192×3；仅保留候选和 200k 审计产物 |
| 已收口/负结果 | CAT-Flow 无预训练适配 | seed 0 中止于 340/450；seed 1 完成但 correspondence 近似均匀、conditioning 方差 `1.5e-14` | 不进入正式表；转入训练受试者 MAE + 冻结编码器 + 224/196 tokens + EMA + 有效 batch 32 的替代轨道 |
| 已收口/负结果 | CAT-Flow 训练受试者 MAE 替代轨道 | EMA/ODE 选模/native-224 已修复；重建 MAE 仍由位置先验主导，降温与内容残差两分支均未通过 12-scan GPE/LPE gate | 不启动 seed 1；只有引入 train-subject-only temporal/contrastive 或显式 correspondence 预训练并通过预声明 gate 后才重开 |
| 已审计/未过全扫描 gate | CAT-Flow USF-MAE 外部预训练轨道 | correspondence 内容性与五轮短窗优化均恢复，最佳单窗 ODE 5.004 mm；12-scan GPE/LPE 仍为 152.576/6.984 mm，raw=EMA | 不进公平主表、不启动 seed 1/全量；先加入 scanwise/multi-window 选模、确定性生成或 overlap consistency，再按同一 12-scan gate 复核 |
| 已审计 | UltraNBA SI | CVF 页面只有正文 PDF/BibTeX，标准 supplemental URL 为 404；官方仓库含源码与合成示例 | 把官方仓库列为公开补充复现材料，不冒充独立 SI；若作者后续发布 SI，记录 URL、日期、字节数与 SHA-256 |
| 暂停/需新观测 | GAU-NeRF 神经场位姿修复 | validation 平移 case 平均恢复 5.42% LPE，但 gate 错误接受 2/3 clean 和一个有害旋转候选；无非平凡安全阈值 | 禁用自动 pose 应用，不启动 192×3；仅在获得重叠、对应或外部先验后重开 |
| 已审计 | GAU-NeRF 正文与 SI | 最终 PDF/JATS 已做字节数与 SHA-256 校验；PMC/JATS 无独立 SI | 保留“SI 未发现”结论；不能把 embargo 仓库占位符冒充 SI |
| 待复核 | GAU-NeRF 官方实现 | 2026-11-11 仓库 commit `a2b63cb` 仅有一行 README；论文声明 2026-12-31 后开放 | embargo 结束后重新审计 commit、license、数据和 Jacobian 重加权语义，再决定是否替换 paper-based adaptation |

## 8. 可追溯来源

- 统一协议：[`FAIRBENCH.md`](FAIRBENCH.md)
- 正式运行目录：[`runs/fairbench_v1_formal`](runs/fairbench_v1_formal)
- MoGLo-Net 修复后重评估：[`runs/fairbench_v1_moglo_fixed`](runs/fairbench_v1_moglo_fixed)；每个 seed 分别含完整的 `internal_test` 与 `external_val`
- 每个方法/seed 的聚合结果：`runs/fairbench_v1_formal/seed_<0|1|2>/<method>/comparison.json`
- 每扫描结果：对应方法目录下的 `internal_test/per_scan.jsonl` 和 `external_val/per_scan.jsonl`
- 模型输入输出和损失：`baselines/<method>/train.py`、`models.py`、`dataset.py`
- 整扫描拼接和坐标转换：[`inference.py`](inference.py)
- 原始分辨率统一评分：[`evaluate.py`](evaluate.py) 与 [`geometry.py`](geometry.py)
- UltraNBA 适配与运行说明：[`baselines/ultranba/README.md`](baselines/ultranba/README.md)；旧公开配方 200k 审计：[`runs/ultranba_public200k_single/seed_0`](runs/ultranba_public200k_single/seed_0)；稳定化 200k 审计：[`runs/ultranba_fixed200k_single/seed_0`](runs/ultranba_fixed200k_single/seed_0)
- UltraNBA 正文/SI 下载审计：[`references/ultranba/DOWNLOAD_AUDIT.md`](references/ultranba/DOWNLOAD_AUDIT.md) 与 [`manifest.json`](references/ultranba/manifest.json)
- GAU-NeRF 适配与运行说明：[`baselines/gau_nerf/README.md`](baselines/gau_nerf/README.md)；旧适配 200k 审计：[`runs/gau_nerf_paper200k_single/seed_0`](runs/gau_nerf_paper200k_single/seed_0)；稳定化 200k 审计：[`runs/gau_nerf_fixed200k_single/seed_0`](runs/gau_nerf_fixed200k_single/seed_0)
- 两种 refiner 的 5k 累计消融与三扫描验证：[`runs/refiner_fix_ablation_5k/SUMMARY.md`](runs/refiner_fix_ablation_5k/SUMMARY.md) 与 [`runs/refiner_fix_validation_5k`](runs/refiner_fix_validation_5k)
- Validation-only 合成扰动可观测性审计：[`runs/refiner_observability_validation_5k/REPORT.md`](runs/refiner_observability_validation_5k/REPORT.md)，逐 case 结果与 gate 表见同目录 `RESULTS.md`、`summary.json` 和 `gate_calibration.json`
- CAT-Flow 无预训练负结果审计：[`runs/fairbench_v1_cat_flow/NEGATIVE_AUDIT.md`](runs/fairbench_v1_cat_flow/NEGATIVE_AUDIT.md)；训练受试者 MAE 审计见 [`runs/cat_flow_mae_train_subjects/AUDIT.md`](runs/cat_flow_mae_train_subjects/AUDIT.md)；冻结编码器 seed 0 失败分析见 [`runs/fairbench_v1_cat_flow_mae_frozen/seed_0/RESULT_ANALYSIS.md`](runs/fairbench_v1_cat_flow_mae_frozen/seed_0/RESULT_ANALYSIS.md)；native-224 与 correspondence 修复审计见 [`runs/cat_flow_mae_native224_train_subjects/REPAIR_AUDIT.md`](runs/cat_flow_mae_native224_train_subjects/REPAIR_AUDIT.md)
- CAT-Flow USF-MAE 外部预训练兼容性与短收敛审计：[`weights/external/usf_mae/COMPATIBILITY_REPORT.md`](weights/external/usf_mae/COMPATIBILITY_REPORT.md) 与 [`runs/cat_flow_usf_mae_short_convergence_seed0/RESULT_ANALYSIS.md`](runs/cat_flow_usf_mae_short_convergence_seed0/RESULT_ANALYSIS.md)
- GAU-NeRF 正文/SI/embargo 审计：[`references/gau_nerf/DOWNLOAD_AUDIT.md`](references/gau_nerf/DOWNLOAD_AUDIT.md) 与 [`manifest.json`](references/gau_nerf/manifest.json)

## 9. 主张—证据映射

| 主张 | 直接证据 | 状态 |
|---|---|---|
| Long-Term 的平均全局误差最低 | 表 1 中两个测试角色的 GPE/GLE | 支持；限于当前协议和三个 seed |
| RecON 在线适配提供最佳局部精度 | 表 1 的 LPE/LLE 及 online/offline 对照 | 支持；需同时报告测试时成本 |
| NR-Rec-FUS 当前适配不稳定 | 跨 seed SD、rigid/refined 小增益 | 支持“当前适配不稳定”；不能外推到原论文方法 |
| MoGLo-Net 当前适配存在明显局部误差和长期漂移 | 修复后六项完整评估、逐扫描结果及非单位标定回归测试 | 支持“当前适配未稳定工作”；不能外推到原论文数据与配方 |
| UltraNBA 当前 single-sweep 目标不可作为位姿恢复信号 | validation 3 扫描×5 输入、12 个扰动恢复率、clean 对照、阈值扫描和负 Spearman 相关 | 支持“停止自动应用并报告负结果”；不外推到原论文 tracked 设定 |
| CAT-Flow 无预训练适配发生 conditioning 塌缩 | seed 1 最佳检查点的 entropy confidence、最大匹配概率与跨窗口 conditioning 方差；seed 0/1 训练历史 | 支持“当前适配失败并转入 MAE 冻结编码器轨道”；不支持否定论文方案 |
| CAT-Flow MAE 替代轨道同时存在 EMA/选模错误和弱 conditioning | seed 0 全量正式结果、best/last × raw/EMA 同扫描 ODE 对照、完整 last-raw 后验审计、context/velocity 方差 | 支持“停止 seed 1 并先修实现与数据管线”；last-raw 不能作为正式替代结果，也不能外推否定论文的大规模预训练方案 |
| CAT-Flow native-224 修复仍未获得可靠 correspondence | native MAE 重建轨迹、真实/全零图像匹配对照、temperature-only 与 content-residual 短收敛、12-scan 全扫描 gate | 支持“当前 reconstruction-only MAE 替代失败并停止 seed 1”；不支持否定论文的多解剖预训练或 CAT-Flow 本身 |
| CAT-Flow USF-MAE 恢复内容 correspondence 但未恢复长扫描精度 | 外部 checkpoint SHA256/严格加载、16-window 零图像对照、五轮训练历史、raw/EMA 等价审计和相同 12-scan gate | 支持“预训练是必要条件但当前单窗训练/选模与多窗 ODE 拼接仍不一致”；不支持把 5.004 mm 单窗验证当作完整扫描结果，也不支持进入公平主表 |
| GAU-NeRF 存在低频平移信号但无安全无标签选择器 | 三个平移 case、一组 rotation/combined/jitter 对照、clean 反例和 0%–5% gate 扫描 | 支持“需新增独立几何观测后再研究”；不支持当前 single-sweep 自动 refinement 或官方源码复现声明 |

