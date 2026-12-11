# 论文图与结果表述

两张主图分别覆盖标注的 8 个过程特征和图片的 6 个过程特征。每张主图左侧比较 FP 与 ground clean，右侧比较 FN 与 ground fault。补充图对每个特征显示原始值的经验累积分布（ECDF），便于查看集中在 0 或 1 的样本以及两组分布的重叠。实验为 VOC / YOLOv7 / 0.1 / repeat 1，FP、FN 按全局 Top 40% 审查预算定义。

| 层级 | 正文图 | 补充图 | 数据 |
| --- | --- | --- | --- |
| 标注 | [8 特征效应量](anno/feature_bias.pdf) | [8 特征原值 ECDF](anno/feature_distributions_ecdf.pdf) | [统计表](anno/feature_bias.csv) |
| 图片 | [6 特征效应量](img/feature_bias.pdf) | [6 特征原值 ECDF](img/feature_distributions_ecdf.pdf) | [统计表](img/feature_bias.csv) |

## 从过程特征解释误判

- **标注 FP 的主要特征是低类别置信度和低匹配 IoU。** 全程 IoU 缺口的 Cliff’s δ 为 +0.700（95% 区间 +0.687 至 +0.712），全程类别置信度缺口为 +0.684（+0.672 至 +0.696）。两种后期缺口也偏高。持续类别边际的差异较小（+0.097），说明类别和几何匹配不足比持续偏向同一替代类别更能描述这批正常标注为何显得可疑。
- **标注 FN 的主要特征是后期缺口小、IoU 较早达标。** 后期类别置信度缺口、后期 IoU 缺口和首次 IoU 达标轮次占比的 δ 分别为 −0.828、−0.785、−0.700。这些故障标注的过程信号更像容易匹配的标注。本次只有 6 个标注 FN，图中保留 6 个样本形成的阶梯分布，结论以描述性结果呈现。
- **图片 FP 和 FN 的主要偏差都集中在代表轨迹的出现频率、连续性和置信度证据，方向相反。** 仅比较有候选的图片时，全程出现率的中位数在 FP 与 ground clean 中为 0.46 对 0.06，在 FN 与 ground fault 中为 0.06 对 0.72。缺席轮次的置信度记为 0，因此全程置信度证据同时受到出现频率和出现时置信度的影响。两者需结合解读。位置稳定性在图片 FP 中的 δ 从全量的 +0.700 降到有候选时的 +0.350，候选存在与否会放大这一差异。

## 英文图注

**Main figure, annotation or image level.** Feature shifts associated with ranking errors in the VOC–YOLOv7 run at a global top-40% review budget. Panel A compares false positives with all ranked ground-truth clean items. Panel B compares false negatives with all ranked ground-truth faulty items. Each reference population includes the corresponding error subset. Positive Cliff’s δ indicates larger feature values among the error subset. Filled circles represent all ranked items. Open diamonds restrict both groups to items with ranking evidence (annotation overlap or an image candidate track). Bars, where shown, are 95% percentile intervals from 1,000 image-level bootstrap resamples using the same resample for the error subset and its reference population. Interval estimates are omitted for annotation FNs because only six annotations were missed.

**Supplementary figure, annotation or image level.** Empirical cumulative distributions of the original feature values for all ranked items. Solid and dashed curves of the same color show the error subset and its corresponding ground-truth reference population. At each feature value, the vertical axis gives the fraction of the group with a value at or below that point. Dot markers identify ECDF jumps in groups with fewer than ten observations.

正文可以把这些结果表述为与误判关联的过程特征。效应量基于参与当前排名的特征，同一训练轨迹衍生的多个指标可能共同变化。
