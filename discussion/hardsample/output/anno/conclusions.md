# 标注层 Top 40% 分析

标注只按真值分为 `clean anno` 和 `fault anno`。按全局 Top 40% 入选规则，共有 2,222 个 FP、7,307 个 TN、4,074 个 TP 和 6 个 FN。逐一删除 `anno_feature_name_list` 中的八个特征，每次都以全局 7,730 项为审查预算重排。下列计数均针对标注。[基线统计](baseline_counts.csv) · [单特征消融热图](03_ablation_heatmap.pdf)

- **误报主要与置信度缺口和 IoU 缺口有关。** 有重叠证据的 FP 相对 TN，全程 IoU 缺口和全程类别置信度缺口的差异最大（Cliff’s δ 分别为 +0.912 和 +0.892）。删除 `late_conf_deficit` 使 230 个原 FP 退出，同时新增 228 个。删除 `late_iou_deficit` 使 134 个原 FP 退出，同时新增 135 个。两者显著改变了哪些标注被误报，总量只小幅变化。另外 9 个 FP 由无重叠标注前置规则入选。[特征分布](02_feature_distributions.pdf) · [消融汇总](ablation_summary.csv)
- **`late_conf_deficit` 对本次标注 FN 的跨线影响最大。** 6 个原 FN 的后期置信度缺口和后期 IoU 缺口整体低于混排段的 3,839 个 TP（δ 分别为 −0.819 和 −0.773）。14 个单特征实验中，只有删除 `late_conf_deficit` 找回了原标注 FN，找回 4 个并新增 2 个，FN 从 6 降到 4。另有个例 `4478`，仅将其 `all_iou_deficit` 换为边界附近 fault anno 的 TP 中位数，名次从 8,035 提到 7,603。该个例说明全程 IoU 缺口也能影响单个漏报的排序。[消融汇总](ablation_summary.csv) · [个例图](04_case_trajectories.pdf)

标注 FN 共 6 个，结果限于本次 VOC / YOLOv7 实验。
