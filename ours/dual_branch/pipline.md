# 双分支流水线：从训练过程特征到复核排序

[入口脚本 `run_pipeline.py`](run_pipeline.py) 读取待检查的 COCO 标注和逐轮保存的检测预测，最终输出同时包含**标注框条目**和**图像条目**的复核清单 `merged_rank.json`。框级路径检查已有标注的类别和几何分歧。图像级路径从与已有标注重叠较少的预测中寻找可能漏标的对象。两条路径各自提取特征、计算分数，在最终排名阶段汇合。

## 1. 输入与执行顺序

| 输入 | 内容与用途 |
| --- | --- |
| 待检查的 COCO 标注 | `annotations_no_miss.json`。两条路径共用其中的图像信息与当前可见标注。框级使用标注 ID、类别与框坐标，图像级使用同图的可见标注框。 |
| 逐轮预测 | 每轮一个 `epoch_<t>_predicted_bboxs.json`，按图像组织预测框。包含框坐标、预测 ID、预测类别、预测置信度 `conf` 和完整类别得分 `probs`。 |
| 实验配置 | 单次 `main` 对应一组数据集、模型、注入比例和重复编号。入口配置默认记录 $T=50$ 轮，将最后 $L=10$ 轮作为后期窗口。轮索引从 $0$ 到 $T-1$。 |

训练和逐轮推理负责产生上游预测文件。本脚本从已经落盘的标注和预测开始，特征与排名计算使用当前标注，不读取正确标签或注入故障类型。单次运行按下列顺序执行。

1. 收集每个已有标注的置信度与 IoU 轨迹，保存为 `process_metrics.json`。
2. 筛选图像中的漏标候选，并跨轮构建候选轨迹，保存为 `miss_process_metrics.json`。
3. 构建框级特征，分别计算类别和几何分支分数，再融合得到标注框排名。
4. 构建图像级特征，用等权 TOPSIS 得到图像排名。
5. 将两类排名对象传给合并模块，生成 `merged_rank.json`。

设置 `reuse_metrics=True` 时，前两步读取既有度量文件。后续仍会重建特征和排名。八维框级模式仍需按已匹配 ID 回查原预测中的完整类别得分，图像级复用时会核对总轮数和候选轨迹阈值。[调用顺序与参数](run_pipeline.py#L22)

## 2. Step 1 过程度量与特征构建

### 2.1 框级路径：已有标注 → 逐轮最佳重叠预测 → 类别与几何特征

#### 逐轮匹配

对每个标注框，独立遍历同一图像在该轮的预测框。只考虑 IoU 严格大于 $0$ 的框，按 **IoU 降序 → 预测框置信度降序 → 预测框 ID 升序** 选出一项。匹配无需预测类别与标注类别一致，也不在标注之间做一对一分配。同一个预测可以成为多个标注的最佳匹配。

记已有标注类别为 $y$，该轮的匹配指示为 $o_t$，IoU 为 $u_t$，匹配预测对**标注类别 $y$** 的支持分数为 $c_t=\mathrm{probs}[y]$。预测框最高置信度用于解 IoU 并列，特征轨迹中的 $c_t$ 来自指定标注类别。该轮无正重叠时，$o_t=0, c_t=u_t=0$，所选预测 ID 与预测类别为空。所有轮次都不存在正重叠的标注被标记为 `never_overlapped`。[匹配与轨迹记录](process_metrics.py#L51)

#### 八个打分特征

表中的均值以对应窗口的**总轮数**为分母，未匹配轮次按零置信度和零 IoU 进入均值、首次达标特征。均值变换为 $1-\text{mean}$，使所有输入都沿着“越大越可疑”的方向。

| 过程属性 | 类别分支 | 几何分支 |
| --- | --- | --- |
| 后期不足 | `late_conf_deficit`，$1-$ 最后 $L$ 轮的平均 $c_t$ | `late_iou_deficit`，$1-$ 最后 $L$ 轮的平均 $u_t$ |
| 全程不足 | `all_conf_deficit`，$1-$ 全部 $T$ 轮的平均 $c_t$ | `all_iou_deficit`，$1-$ 全部 $T$ 轮的平均 $u_t$ |
| 首次达标时间 | `first_conf_reach`，首次 $c_t>\tau_c$ 的轮索引除以 $T$ | `first_iou_reach`，首次 $u_t>\tau_u$ 的轮索引除以 $T$ |
| 持续分歧 | `persistent_class_margin`，平均可靠类别分歧 × 同一替代类别最长连续强支持占比 | `persistent_iou_deficit`，平均观测到的 IoU 不足量（以 $T$ 为分母）× 连续低 IoU 最长占比 |

首次达标使用**严格大于**。首轮达标取 $0$，全程未达标取 $1$。入口中 $\tau_c$ 默认 $0.25$，VisDrone 为 $0.10$，$\tau_u=0.45$。六维模式仅取前三行，即类别 $3$ 维与几何 $3$ 维。默认八维模式加入最后一行，每支 $4$ 维。实现还单独保存 `alternative_class_persistence` 作为辅助统计，因此磁盘上的八维模式特征记录有九项，进入 TOPSIS 的是八项。[基础特征](process_feature.py#L20) · [持久特征与打分输入](process_feature.py#L161)

**持续替代类别优势。** 八维模式按记录的预测 ID 回查每轮匹配框的完整类别得分 $p_{t,k}$。令 $a_t$ 为得分最高的非标注类别，$q_t=\max_k p_{t,k}$。可靠轮次要求有匹配、$u_t\ge 0.5$ 且 $q_t\ge 0.25$。可靠轮次的相对优势为

```math
m_t = \frac{\max(0,p_{t,a_t}-p_{t,y})}{\max(q_t,10^{-12})}.
```

把所有可靠轮次的 $m_t$ 相加并除以 $T$。再找到满足“可靠、$m_t\ge 0.5$、始终是同一个 $a_t$”的最长连续区间，长度记为 $\ell_c$。打分特征为 $(\sum_{t\text{ 可靠}} m_t/T)\cdot(\ell_c/T)$。替代类别改变、匹配不可靠或相对优势低于 $0.5$ 会中断当前区间。可靠但优势低于 $0.5$ 的轮次仍参与第一项强度累加。[类别回查与连续区间](process_feature.py#L71)

**持续 IoU 不足。** 对所有存在匹配的轮次累加 $1-u_t$ 并除以 $T$，再乘以最长连续低 IoU 区间占比。该区间要求每轮都有匹配且 $u_t\le\tau_u$。高于阈值但存在匹配的轮次仍计入第一项。无匹配轮次中断区间，第一项也只计零证据。[几何持续分歧](process_feature.py#L161)

### 2.2 图像级路径：逐轮独立筛选 → 跨轮轨迹 → 代表轨迹的六项特征

#### 每轮去重与筛选候选

以**图像和训练轮次**为单位，对预测框按置信度降序去重。如果当前预测与任一已保留预测的 IoU 达到 $0.97$，则去掉当前预测。去重不区分类别。保留下来的框需要同时满足以下条件，才成为潜在漏标候选。

| 条件 | 入口默认值 |
| --- | --- |
| 预测框自身置信度 `conf` 达到下限 | $\mathrm{conf}\ge 0.25$ |
| 与同图所有可见标注的最大 IoU 低于上限 | $\max_b\mathrm{IoU}(p,b)<0.20$ |
| 与同图所有可见标注的最大覆盖率低于上限 | $\max_b\mathrm{area}(p\cap b)/\mathrm{area}(p)<0.50$ |

覆盖率以**预测框面积**为分母，用来识别 IoU 较低但几乎完全落在已有标注内的小预测框。图像无可见标注时，两个最大值均取 $0$。这一路重新遍历同一批预测，使用自己的去重和筛选条件。框级“是否被选为最佳匹配”不参与这里的判断。[候选筛选](process_metrics_img.py#L43)

#### 跨轮构建轨迹

当前候选与同图已有轨迹的代表框计算 IoU。保留 IoU 至少 $0.50$ 的配对，按 IoU 从大到小贪心关联。每轮每个候选最多接入一条轨迹，每条轨迹最多接收一个候选，关联时不使用预测类别。已有轨迹接入候选后，用历史已观测框四个坐标各自的中位数更新代表框。当前轮未关联的候选各自创建新轨迹。

某轮未接入候选时，轨迹该轮标为缺失，仍可与后续轮次的候选关联。每条轨迹按 $T$ 轮记录是否出现、预测置信度、框坐标、类别、预测 ID、最大标注 IoU 和覆盖率。缺失轮的观测字段为空。[轨迹关联与代表框更新](process_metrics_img.py#L81)

#### 轨迹特征与图像聚合

令 $b_t=1$ 表示轨迹在第 $t$ 轮观测到候选，否则为 $0$。每轮置信度证据 $e_t$ 在出现时取候选置信度，在缺失时取 $0$。

| 特征 | 计算方式 |
| --- | --- |
| `all_presence_rate` | 全程出现率，$\sum_t b_t/T$ |
| `late_presence_rate` | 后期出现率，最后 $L$ 轮的 $b_t$ 之和除以 $L$ |
| `all_confidence_evidence` | 全程置信度证据，$\sum_t e_t/T$ |
| `late_confidence_evidence` | 后期置信度证据，最后 $L$ 轮的 $e_t$ 之和除以 $L$ |
| `longest_consecutive_presence_rate` | 最长连续出现区间长度除以 $T$，缺失轮中断区间 |
| `position_stability` | 所有已观测框与最终代表框的平均 IoU，只观测到一次时取 $0$ |

所有置信度证据都以窗口的总轮数为分母。例如 10 轮里出现 4 次且每次置信度均为 0.8，则全程证据为 $4\times0.8/10=0.32$。同一图像有多条轨迹时，选全程置信度证据最大的一条。并列时依次取后期证据更大、轨迹 ID 更小的一条。图像的六项特征整体来自这条代表轨迹，同时保存其 ID 和代表框。无候选轨迹的图像六项置零，`has_candidate=False`。[轨迹特征与图像聚合](process_feature_img.py#L19)

## 3. Step 2 可疑度打分与排序

### 3.1 等权 TOPSIS

输入矩阵的每行是一条待打分对象，每列是一项正向特征。按列做 L2 归一化，取每列最大值和最小值分别组成正、负理想点，计算对象到两点的欧氏距离 $d_i^+$ 和 $d_i^-$。可疑度得分为

```math
s_i=\frac{d_i^-}{\max(d_i^++d_i^-,10^{-15})}.
```

得分越高越可疑。所有特征使用等权，共同的权重因子在距离比值中抵消。代码对列范数也设置 $10^{-15}$ 下限。[TOPSIS 实现](common.py#L15)

### 3.2 框级打分：分支分别计算 → 分支百分位 → 加权最大值

1. 分别将类别、几何特征矩阵传入等权 TOPSIS，每个标注得到两个原始分数。这里两张矩阵都使用全部标注，包括全程无重叠的标注。
2. 在每个分支内部，仅对至少一轮有正重叠的 $N_{\mathrm{box}}$ 个标注做**升序平均名次**校准。若某个标注的原始分数从小到大的平均名次为 $r_\uparrow$（从 1 开始），则分支异常百分位为 $p=(r_\uparrow-0.5)/N_{\mathrm{box}}$。越大越可疑。并列分数共享平均名次。
3. 融合类别百分位 $p_c$ 和几何百分位 $p_g$，得到 $s_{\rm box}=\max(p_c,w_g p_g)$。入口默认 $w_g=1.0$，因此任一分支证据较强都能使融合分数升高。全程无重叠标注的分支百分位和融合分数均置零，并保留其证据标记。
4. 按融合分数降序生成标注排名。同分共享并列位置中的最小名次，按标注 ID 确定展示顺序。输出排名使用兼容字段 `topsis_score` 存放融合分数，两支原始分数另存到 `branch_scores.json`。

[框级打分与融合](process_feature.py#L201) · [分支百分位与同分排名](common.py#L30)

### 3.3 图像级打分：非恒定列 → 单次 TOPSIS

以全部图像的六项特征形成矩阵，其中也包含无候选图像的零向量。删除在全部图像间取值恒定的列，对剩余特征运行一次等权 TOPSIS。如果六列都恒定，所有图像得分置零。随后按得分降序生成图像排名，同分共享最小名次，按图像文件名确定展示顺序。每条排名记录保留 `has_candidate` 和代表轨迹信息。[图像打分与排名](process_feature_img.py#L97)

### 3.4 跨组排序：组内名次百分位 → 统一复核清单

合并模块先依据标记判断证据是否存在。框级的依据是至少一轮与某个预测框有正重叠，图像级的依据是至少有一条候选轨迹。两个组里的证据条目各自按原分数降序排列。框级的原分数是 $s_{\rm box}$，图像级的原分数是 TOPSIS 得分。**这里用的是降序名次的百分位，方向与框级分支异常百分位相反。**

设当前组有 $N$ 个证据条目，同分条目占据的位置为 $r_{\rm first}$ 到 $r_{\rm last}$（从 1 开始），组内名次百分位与最终合并键为

```math
q=\frac{(r_{\rm first}+r_{\rm last})/2-0.5}{N},
\qquad
k_{\rm box}=q_{\rm box},
\qquad
k_{\rm image}=\alpha q_{\rm image}.
```

例如 4 个有证据的标注中有两条并列占据第 2、3 位，两条的 $q=(2.5-0.5)/4=0.5$。图像系数 $\alpha$ 由入口按数据集设置，VOC 和 KITTI 使用 $1.0$，VisDrone 使用 $0.1$。系数越小，图像条目在跨组合并中越容易提前。

有证据条目按合并键 $k$ **升序**排列。同键共享 `merged_rank`，展示时标注先于图像，同类型内按标注 ID 或图像文件名确定顺序。写入 `all_ranking` 时按以下顺序拼接，并重新从 1 编写 `total_rank`。

1. **全程无重叠的标注框**，按标注 ID 排列。即使在框级排名中融合分数为零，合并时也单独置顶。
2. **有证据的混合条目**，按 $k$ 升序排列。
3. **无候选轨迹的图像**，按图像文件名排列。

`merged_ranking` 仅包含第 2 段，`all_ranking` 是完整复核顺序。[百分位与合并实现](merge_rank.py#L39) · [入口的图像系数](run_pipeline.py#L108)

## 4. 对应文件与框架图节点

| 阶段 | 文件 |
| --- | --- |
| 框级、图像级过程度量 | `process_metrics.json`、`miss_process_metrics.json` |
| 框级特征、排名与证据记录 | `process_features.json`、`topsis_ranking.json`、`branch_scores.json`、`never_overlapped.json` |
| 图像级特征与排名 | `miss_process_features.json`、`miss_image_ranking.json` |
| 联合复核清单 | `merged_rank.json` |

度量位于 `dual_branch/process_metrics/<实验路径>/`，其余结果在 `dual_branch/process_features/<实验路径>/`。实验路径为 `<dataset>/<model>/<fault_ratio>_repeat/repeat_<repeat_id>`。[输出路径](run_pipeline.py#L25)

沿用 [原框架图](framework.pdf) 的 Step 1–3 边界时，可以从下表选取框内文字和连线。

| 图中位置 | 节点与连线 |
| --- | --- |
| Step 1 共同输入 | `Noisy training annotations` 与 `Per-epoch predictions` 同时连接到两条过程数据路径。 |
| Step 1 框级 | `IoU match per annotation` → `Annotation trajectories` → `Class + geometry features`。 |
| Step 1 图像级 | `Candidate filtering and tracking` → `Candidate trajectories` → `Representative-track features`。 |
| Step 2 框级 | `Class + geometry features` → `Dual TOPSIS and percentile fusion` → `Box scores`。 |
| Step 2 图像级 | `Representative-track features` → `TOPSIS` → `Image scores`。 |
| Step 2 汇合 | `Box scores` 和 `Image scores` → `Percentile alignment` → `Joint review ranking`。若图上需要解释顺序，可在排名节点处标注“无重叠标注 → 有证据混排 → 无候选图像”。 |
| Step 3 后续流程 | `Joint review ranking` → `Manual Review` → `Corrected labels` → `Model retraining`。入口脚本的输出边界是送往人工复核的排名。 |

展开框级节点时，类别与几何是该路径内部的两支 TOPSIS 分支，先各自完成异常百分位校准再汇合。展开 Step 2 的跨组节点时，连接的是**框级融合分数**和**图像级 TOPSIS 分数**对应的两份排名，经组内名次百分位对齐后得到同一复核序列。
