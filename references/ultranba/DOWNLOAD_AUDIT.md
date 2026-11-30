# UltraNBA 下载与 SI 审计

审计日期：2026-11-11。

| 材料 | 权威位置 | 状态 |
|---|---|---|
| 正文 PDF | CVF Open Access | 已下载并校验；10 页，4,804,696 bytes，SHA-256 `e7035799b908172215ba06b617bab19dc8538fef16d2f7a4d3bf2878ff8bfb88` |
| 独立 Supplementary Information | CVF 论文页及标准 `supplemental/*_supplemental.pdf` 路径 | **未公开**；论文页只有 `pdf` 与 `bibtex`，标准补充 PDF 路径返回 404 |
| 官方代码与公开示例数据 | <https://github.com/MrGranddy/UltraNBA> | 已取得；commit `2039995608bbea36b10ad4ac6dc8ee2ee054e0f6`，MIT；仓库含配置、源码和 `data/synthetic_testing` |

用户要求同时获取 SI。检索 CVF 论文页、ICCVW 2025 APAH 目录、论文标题与
作者 GitHub 后，没有发现可合法下载的独立 SI 文件。因此不能把官方代码仓库
冒充为“SI”；本项目将其单列为公开补充复现材料。若作者后续发布 SI，应新增文件
并记录 URL、获取日期、字节数和 SHA-256，而不是静默替换本审计结论。

正文来源：<https://openaccess.thecvf.com/content/ICCV2025W/APAH/papers/Yesilkaynak_UltraNBA_Neural_Bundle_Adjustment_for_Pose_Refinement_in_3D_Freehand_ICCVW_2025_paper.pdf>
