# 图片层特征偏差

实验为 `voc/yolov7/0.1_repeat/repeat_1`。按全局排名判断入选，共 19,326 项，截取前 40%（7,730 项）。

ground clean 包含全部已排名的正常项（含 FP），ground fault 包含全部已排名的故障项（含 FN）。表中 δ 越接近 +1，表示误判项的特征通常更高。越接近 −1，表示通常更低。有证据口径仅保留混排段，标注需有重叠证据，图片需有候选轨迹。

## FP vs ground clean

全体 573 个误判项对 4,526 个真值项。有证据口径为 573 对 2,090。

| 特征 | 全体 δ | 有证据 δ | 全体误判中位数 | 全体真值中位数 |
| --- | ---: | ---: | ---: | ---: |
| `all_presence_rate` | 0.866 | 0.711 | 0.460 | 0.000 |
| `all_confidence_evidence` | 0.866 | 0.710 | 0.196 | 0.000 |
| `longest_consecutive_presence_rate` | 0.860 | 0.698 | 0.160 | 0.000 |
| `late_confidence_evidence` | 0.701 | 0.570 | 0.151 | 0.000 |
| `late_presence_rate` | 0.700 | 0.569 | 0.400 | 0.000 |
| `position_stability` | 0.700 | 0.350 | 0.912 | 0.000 |

## FN vs ground fault

全体 330 个误判项对 1,191 个真值项。有证据口径为 215 对 1,076。

| 特征 | 全体 δ | 有证据 δ | 全体误判中位数 | 全体真值中位数 |
| --- | ---: | ---: | ---: | ---: |
| `all_confidence_evidence` | -0.720 | -0.795 | 0.009 | 0.323 |
| `all_presence_rate` | -0.720 | -0.795 | 0.020 | 0.640 |
| `longest_consecutive_presence_rate` | -0.713 | -0.783 | 0.020 | 0.280 |
| `late_confidence_evidence` | -0.661 | -0.726 | 0.000 | 0.237 |
| `late_presence_rate` | -0.660 | -0.725 | 0.000 | 0.500 |
| `position_stability` | -0.493 | -0.409 | 0.000 | 0.916 |

偏差反映特征与当前入选结果的关联。相关特征可能共同描述同一段训练过程。全量估计的 95% 区间用 1,000 次按图片重采样得到，误判涉及少于 10 张图片时仅报告点估计。

[偏差图](feature_bias.pdf) · [原值分布](feature_distributions_ecdf.pdf) · [完整统计，含样本数、四分位区间和 δ 区间](feature_bias.csv)
