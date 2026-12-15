# PLPPI 期刊方法的 FairBench-v1 适配

实现依据为 Dou 等人的期刊论文 §III–IV、图 6 及前臂结果表。采用四帧输入、共享的两组时序特征、`21×21` 局部相关体、双线性上采样相加、无预训练 ResNeXt-50 和三条相邻刚性变换。空间卷积、32 通道时序卷积及两层相关投影按图 6 的规格构建。时序特征在相关之前用与公开代码一致的二倍池化。末端使用自适应池化读取 FairBench 的 `120×160` 缓存。 [期刊论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11875936/) · [图 6](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/b70f/11875936/a59229ef1193/nihms-2039050-f0007.jpg) · [作者示例](https://github.com/Alphafrey946/PLPPI/tree/5e9fb5882270a2f4d665e7f402bc3a51ec8808c8)

正文描述四元数，图 6 列出 `3×6` 输出，作者示例也提供六参数变换。这里采用图 6 与示例一致的 `[Rz, Ry, Rx, tx, ty, tz]`，单位为弧度和毫米。原文 §III-E 和主要实验的超参数记录也不同。FairBench 配置采用与前臂主结果数值一致的表 6、表 7 设定，参数 MSE 权重为 2，三元排序 margin 为 0.2。Pearson 沿每段的同一位姿分量计算。三元排序按 batch 内位姿和特征的平方距离比较，保留所有有效的相对排序。

## 训练和推理

- 修复后的 FairBench 配置 `plppi_journal_consecutive` 用连续四帧训练和推理，用跟踪位姿及标定计算三条真正相邻的边。每扫描仍用 16 个固定验证窗口，选模使用三条边的四角点平均距离。损失和回归头用 `52.3 mm/rad` 平衡角度与平移，该尺度由原始图像面的均方根半径取整得到，模型输出保持弧度和毫米。归档的 `plppi_journal` 继续支持原来的变间隔检查点。
- 训练保持 FairBench 受试者划分。每轮 960 个 item，batch 8，450 轮，54,000 次 Adam 更新，学习率 `1e-4`、裁剪 3。三个正式 seed 为 0、1、2。
- 推理对连续四帧以步长 1 扫窗。同一相邻边的旋转在连续 6D 表示中平均后投影到 SO(3)，平移在图像毫米坐标中平均。逐边累积后转换为首帧相对工具轨迹。窗口融合是对整扫描推理的明确适配，推理输入为图像与标定。

## 指标

| 指标 | 本项目计算口径 |
| --- | --- |
| GPE、GLE、LPE、LLE | 原样调用 FairBench 统一评分器。使用原始 `480×640` 像素几何和官方标志点。 |
| DE | 所有非首帧的全局四角点欧氏误差均值，mm。 |
| FD | 末帧切面中心的全局欧氏误差，mm。 |
| FE | 所有相邻变换的局部四角点欧氏误差均值，mm。 |
| elevational RMSE | 相邻变换在切面中心产生的法向位移误差 RMSE，mm。属于面外误差诊断。 |
| 推理时间、峰值显存 | 每扫描端到端推理耗时和 CUDA 推理的 PyTorch 峰值分配，对应论文的 AIT 和 MGU。 |

两套几何指标使用同一条预测轨迹。先按扫描计算，再对扫描等权平均。DE 和 FE 使用整个图像的四个角，FD 依照原文引用的末帧中心定义。期刊指标与论文原数据集上的数字有不同的队列、分辨率和计算环境。 [FairBench 协议](../../FAIRBENCH.md) · [FD 定义来源](https://www.zettinig.eu/down/prevost2018media.pdf)

## 运行正式评估

```bash
python -u scripts/run_fairbench_queue.py \
  --methods plppi --gpus 1 --seeds 0 1 2 \
  --output runs/fairbench_v1_repaired --status-name plppi_status.json
```

队列为每个 seed 保存源码、配置、训练日志、检查点、逐扫描归档及两套指标。内部测试使用 045–049 的 120 个扫描，公开验证使用 050–052 的 72 个扫描。中断后使用同一命令和 `--resume-incomplete` 继续。
