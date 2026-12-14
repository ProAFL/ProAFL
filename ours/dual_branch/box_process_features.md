# 框级训练过程特征

对每个标注框，在每轮训练中选取同一图像内与其具有最大正 IoU 的预测框。若 IoU 相同，则优先选择预测置信度更高的框，仍相同时选择预测框 ID 更小的框。设共记录 $T$ 轮，轮次索引为 $t=0,\ldots,T-1$，训练后期窗口包含最后 $L$ 轮。记标注类别为 $y$，所选预测框在第 $t$ 轮对标注类别的得分为 $c_t$，与标注框的 IoU 为 $u_t$，匹配指示量为 $o_t$。存在匹配时 $o_t=1$。无匹配时 $o_t=0$，并令 $c_t=u_t=0$。

| 编号 | 中文名 | 英文名 |
|---|---|---|
| $F_1$ | 后期平均置信度 | Late Mean Confidence |
| $F_2$ | 全程平均置信度 | Overall Mean Confidence |
| $F_3$ | 置信度首次达标时间 | Time to Confidence Threshold |
| $F_4$ | 持续替代类别优势 | Persistent Alternative-Class Margin |
| $F_5$ | 后期平均 IoU | Late Mean IoU |
| $F_6$ | 全程平均 IoU | Overall Mean IoU |
| $F_7$ | IoU 首次达标时间 | Time to IoU Threshold |
| $F_8$ | 持续 IoU 不足 | Persistent IoU Deficit |

## 置信度过程特征

**后期平均置信度 $F_1$** 与 **全程平均置信度 $F_2$** 分别衡量模型在训练后期和整个训练过程中对标注类别的平均支持程度。

$$
F_1=\frac{1}{L}\sum_{t=T-L}^{T-1}c_t,
\qquad
F_2=\frac{1}{T}\sum_{t=0}^{T-1}c_t.
$$

**置信度首次达标时间 $F_3$** 为标注类别置信度首次严格超过阈值 $\tau_c$ 的轮次索引除以总轮数。

$$
F_3=\frac{\min\bigl(\{t:c_t>\tau_c\}\cup\{T\}\bigr)}{T}.
$$

首轮达标时取 $0$，全程未达标时取 $1$。

**持续替代类别优势 $F_4$** 衡量非标注类别相对于标注类别的得分优势，并用同一替代类别保持显著优势的最长连续比例加权。设 $p_{t,k}$ 为第 $t$ 轮匹配预测框的类别 $k$ 得分，$a_t=\arg\max_{k\ne y}p_{t,k}$ 为得分最高的非标注类别，$q_t=\max_k p_{t,k}$ 为最高类别得分。该轮的相对优势为

$$
m_t=\frac{\max(0,p_{t,a_t}-p_{t,y})}{\max(q_t,10^{-12})}.
$$

令 $\mathcal R=\{t:o_t=1,\ u_t\ge 0.5,\ q_t\ge 0.25\}$ 为参与累加的轮次集合。设 $\ell_c$ 为同时满足 $t\in\mathcal R$、$m_t\ge 0.5$，且 $a_t$ 保持相同的最长连续轮数。若没有满足条件的轮次，则 $\ell_c=0$。

$$
F_4=\left(\frac{1}{T}\sum_{t\in\mathcal R}m_t\right)\frac{\ell_c}{T}.
$$

优势阈值 $0.5$ 用于确定连续区间，所有属于 $\mathcal R$ 的轮次均参与前一因子的累加。替代类别变化、优势低于阈值或轮次不属于 $\mathcal R$ 时，当前连续区间中断。

## IoU 过程特征

**后期平均 IoU $F_5$** 与 **全程平均 IoU $F_6$** 分别衡量训练后期和整个训练过程中预测框与标注框的平均重叠程度。

$$
F_5=\frac{1}{L}\sum_{t=T-L}^{T-1}u_t,
\qquad
F_6=\frac{1}{T}\sum_{t=0}^{T-1}u_t.
$$

**IoU 首次达标时间 $F_7$** 为 IoU 首次严格超过阈值 $\tau_u$ 的轮次索引除以总轮数。

$$
F_7=\frac{\min\bigl(\{t:u_t>\tau_u\}\cup\{T\}\bigr)}{T}.
$$

首轮达标时取 $0$，全程未达标时取 $1$。

**持续 IoU 不足 $F_8$** 衡量预测框与标注框的重叠不足程度及低 IoU 的持续性。设 $\ell_u$ 为同时满足 $o_t=1$ 和 $u_t\le\tau_u$ 的最长连续轮数。若没有满足条件的轮次，则 $\ell_u=0$。

$$
F_8=\left(\frac{1}{T}\sum_{t:o_t=1}(1-u_t)\right)\frac{\ell_u}{T}.
$$

第一项在所有存在匹配的轮次上累加 IoU 不足，包括 IoU 高于阈值的轮次，并按总轮数归一化。第二项用最长连续低 IoU 区间占总轮数的比例加权。无匹配轮次在 $F_5$–$F_7$ 中以零 IoU 计入轨迹，在 $F_8$ 中中断连续区间，也不参与不足量的累加。

## 排序输入

正文用正向均值定义 $F_1,F_2,F_5,F_6$。双分支排序使用 $1-F_1,1-F_2,1-F_5,1-F_6$ 作为对应输入，其余四项直接输入。这样，较低的置信度或 IoU、较晚的达标时间以及较强的持续分歧均对应较大的输入值。替代类别持续比例 $\ell_c/T$ 另存为辅助统计，已通过 $F_4$ 纳入八维特征。

实现见 [process_metrics.py](process_metrics.py) 和 [process_feature.py](process_feature.py)。
