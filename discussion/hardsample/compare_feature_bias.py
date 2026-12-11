"""Compare FP and FN feature values with the corresponding ground-truth populations.

Run from the repository root: python -m discussion.hardsample.compare_feature_bias
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np

from discussion.hardsample.analyze_hard_samples import ROOT, key, load_truth, segment, write_csv
from discussion.hardsample.hard_sample import anno_feature_name_list, img_feature_name_list
from ours.dual_branch.common import read_json
from ours.small_utils import read_yaml


COMPARISONS = (
    ("FP vs ground clean", False, True),
    ("FN vs ground fault", True, False),
)
SCOPES = ("all_ranked", "with_evidence")
FEATURE_LABELS = {
    "late_conf_deficit": "Late confidence deficit",
    "all_conf_deficit": "Overall confidence deficit",
    "first_conf_reach": "First confidence threshold crossing",
    "persistent_class_margin": "Persistent class margin",
    "late_iou_deficit": "Late IoU deficit",
    "all_iou_deficit": "Overall IoU deficit",
    "first_iou_reach": "First IoU threshold crossing",
    "persistent_iou_deficit": "Persistent IoU deficit",
    "all_presence_rate": "Overall presence rate",
    "late_presence_rate": "Late presence rate",
    "all_confidence_evidence": "Overall confidence evidence",
    "late_confidence_evidence": "Late confidence evidence",
    "longest_consecutive_presence_rate": "Longest continuous presence",
    "position_stability": "Position stability",
}
BOOTSTRAP_REPEATS = 1000
MIN_ERROR_IMAGES = 10
COLORS = ("#156082", "#bc5315")


def bootstrap_delta(values, errors, clusters, weights):
    if weights is None or len(np.unique(clusters[errors])) < MIN_ERROR_IMAGES:
        return None, None
    order = np.argsort(values)
    values = values[order]
    ref_clusters = clusters[order]
    ordered_errors = errors[order]
    left = np.searchsorted(values, values[ordered_errors], side="left")
    right = np.searchsorted(values, values[ordered_errors], side="right")
    err_clusters = ref_clusters[ordered_errors]
    estimates = []
    for replicate in weights:
        err_weights = replicate[err_clusters]
        cumulative = np.r_[0, np.cumsum(replicate[ref_clusters])]
        if err_weights.sum() and cumulative[-1]:
            difference = cumulative[left] + cumulative[right] - cumulative[-1]
            estimates.append(np.dot(difference, err_weights) / (err_weights.sum() * cumulative[-1]))
    return tuple(np.quantile(estimates, [.025, .975])) if estimates else (None, None)


def compare(order, truth, features, names, cutoff, image_by_item):
    matrix = np.array([[features.get(item[1], {}).get(name) for name in names]
                       for item, _, _ in order], dtype=float).reshape(-1, len(names))
    fault = np.array([truth[item] for item, _, _ in order], dtype=bool)
    selected = np.array([rank <= cutoff for _, rank, _ in order], dtype=bool)
    evidence = np.array([supported for _, _, supported in order], dtype=bool)
    images, clusters = np.unique([image_by_item[item] for item, _, _ in order], return_inverse=True)
    weights = None
    if len(images):
        weights = np.random.default_rng(42).multinomial(
            len(images), np.full(len(images), 1 / len(images)), size=BOOTSTRAP_REPEATS,
        )
    rows, distributions = [], {}
    for label, ground_fault, error_selected in COMPARISONS:
        ground = fault == ground_fault
        errors = ground & (selected == error_selected)
        for scope in SCOPES:
            eligible = evidence if scope == "with_evidence" else np.ones_like(evidence)
            for column, name in enumerate(names):
                values = matrix[:, column]
                valid = np.isfinite(values)
                err = values[errors & eligible & valid]
                ref = np.sort(values[ground & eligible & valid])
                err_q = np.quantile(err, [.25, .5, .75]) if len(err) else [None] * 3
                ref_q = np.quantile(ref, [.25, .5, .75]) if len(ref) else [None] * 3
                delta = None
                if len(err) and len(ref):
                    lower = np.searchsorted(ref, err, side="left")
                    higher = len(ref) - np.searchsorted(ref, err, side="right")
                    delta = float(np.sum(lower - higher) / (len(err) * len(ref)))
                low, high = None, None
                if scope == "all_ranked":
                    distributions[name, label] = (err, ref)
                    if delta is not None:
                        ref_mask = ground & valid
                        low, high = bootstrap_delta(values[ref_mask], errors[ref_mask],
                                                    clusters[ref_mask], weights)
                rows.append({
                    "comparison": label, "scope": scope, "feature": name,
                    "error_total": int(np.count_nonzero(errors & eligible)),
                    "ground_total": int(np.count_nonzero(ground & eligible)),
                    "error_n": len(err), "ground_n": len(ref),
                    "error_q25": err_q[0], "error_median": err_q[1], "error_q75": err_q[2],
                    "ground_q25": ref_q[0], "ground_median": ref_q[1], "ground_q75": ref_q[2],
                    "median_diff": err_q[1] - ref_q[1] if delta is not None else None,
                    "cliffs_delta": delta,
                    "ci95_low": low, "ci95_high": high,
                })
    return rows, distributions


def draw(rows, names, level, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained", sharex=True, sharey=True)
    for panel, (ax, (comparison, _, _)) in enumerate(zip(axes, COMPARISONS)):
        sample = next(r for r in rows if r["comparison"] == comparison and r["scope"] == "all_ranked")
        for scope, offset, color, symbol, label in (
            ("all_ranked", -.12, COLORS[panel], "o", "All ranked"),
            ("with_evidence", .12, COLORS[panel], "D", "With evidence"),
        ):
            selection = [r for r in rows if r["comparison"] == comparison and r["scope"] == scope]
            for i, row in enumerate(selection):
                y = i + offset
                if row["ci95_low"] is not None:
                    ax.hlines(y, row["ci95_low"], row["ci95_high"], color=color, lw=1.35, zorder=2)
                    ax.vlines([row["ci95_low"], row["ci95_high"]], y - .06, y + .06,
                              color=color, lw=.9, zorder=3)
                if row["cliffs_delta"] is not None:
                    ax.scatter(row["cliffs_delta"], y, edgecolor=color, marker=symbol, s=15,
                               facecolor=color if scope == "all_ranked" else "white", zorder=3)
        ax.set(yticks=np.arange(len(names)), xlim=(-1.04, 1.04),
               ylim=(len(names) - .55, -.55), xlabel="Cliff’s δ")
        ax.set_title(f"{'AB'[panel]}  {comparison}\n"
                     f"{sample['error_total']:,} errors / {sample['ground_total']:,} reference items",
                     loc="left", fontsize=10)
        ax.axvline(0, color=".4", lw=.9)
        ax.grid(axis="x", color=".88", lw=.6)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MultipleLocator(.5))
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_yticklabels([FEATURE_LABELS[name] for name in names], fontsize=9)
    handles = [Line2D([], [], color=".25", marker="o", linestyle="-", label="All ranked (95% interval where shown)"),
               Line2D([], [], color=".25", marker="D", markerfacecolor="white", linestyle="None",
                      label="Items with ranking evidence")]
    fig.legend(handles=handles, loc="outside lower center", frameon=False, ncol=2, fontsize=8)
    fig.suptitle(f"{level}-level feature shifts", fontsize=13)
    fig.savefig(output / "feature_bias.pdf")
    plt.close(fig)


def draw_distributions(distributions, names, level, output):
    nrows = (len(names) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(8.5, 1.48 * nrows + 1.3), layout="constrained",
                             sharex=True, sharey=True)
    for index, (name, ax) in enumerate(zip(names, axes.flat)):
        for (comparison, _, _), color in zip(COMPARISONS, COLORS):
            for values, style in zip(distributions[name, comparison], ("-", "--")):
                if not len(values):
                    continue
                x, counts = np.unique(values, return_counts=True)
                y = np.cumsum(counts) / len(values)
                ax.step(np.r_[0, x, 1], np.r_[0, y, 1], where="post", color=color,
                        linestyle=style, lw=1.45)
                if len(values) < MIN_ERROR_IMAGES:
                    ax.scatter(x, y, color=color, s=11, zorder=3)
        ax.set_title(f"{'ABCDEFGH'[index]}  {FEATURE_LABELS[name]}", fontsize=9, loc="left")
        ax.set(xlim=(0, 1), ylim=(-.02, 1.03), yticks=(0, .5, 1))
        ax.grid(color=".90", lw=.6)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    handles = [
        Line2D([], [], color=color, linestyle=style, label=label)
        for color, labels in zip(COLORS, (("FP", "Ground clean"), ("FN", "Ground fault")))
        for style, label in zip(("-", "--"), labels)
    ]
    fig.legend(handles=handles, ncol=4, frameon=False, fontsize=8, loc="outside lower center")
    for ax in axes[-1]:
        ax.set_xlabel("Stored feature value", fontsize=9)
    fig.supylabel("Cumulative proportion", fontsize=10)
    fig.suptitle(f"{level}-level feature distributions", fontsize=13)
    fig.savefig(output / "feature_distributions_ecdf.pdf")
    plt.close(fig)


def write_report(rows, level, experiment, total, cutoff, cutoff_rate, output):
    lines = [
        f"# {level}特征偏差", "",
        f"实验为 `{experiment}`。按全局排名判断入选，共 {total:,} 项，"
        f"截取前 {cutoff_rate:.0%}（{cutoff:,} 项）。", "",
        "ground clean 包含全部已排名的正常项（含 FP），ground fault 包含全部已排名的故障项（含 FN）。"
        "表中 δ 越接近 +1，表示误判项的特征通常更高。越接近 −1，表示通常更低。"
        "有证据口径仅保留混排段，标注需有重叠证据，图片需有候选轨迹。", "",
    ]
    for comparison, _, _ in COMPARISONS:
        lines += [f"## {comparison}", ""]
        selected = [r for r in rows if r["comparison"] == comparison]
        counts = {r["scope"]: (r["error_total"], r["ground_total"]) for r in selected}
        error_n, ground_n = counts["all_ranked"]
        evidence_n, evidence_ground_n = counts["with_evidence"]
        lines += [f"全体 {error_n:,} 个误判项对 {ground_n:,} 个真值项。"
                  f"有证据口径为 {evidence_n:,} 对 {evidence_ground_n:,}。", "",
                  "| 特征 | 全体 δ | 有证据 δ | 全体误判中位数 | 全体真值中位数 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        by_feature = {
            r["feature"]: r for r in selected if r["scope"] == "with_evidence"
        }
        all_rows = [r for r in selected if r["scope"] == "all_ranked"]
        all_rows.sort(key=lambda r: abs(r["cliffs_delta"]) if r["cliffs_delta"] is not None else -1,
                      reverse=True)
        for r in all_rows:
            values = (r["cliffs_delta"], by_feature[r["feature"]]["cliffs_delta"],
                      r["error_median"], r["ground_median"])
            formatted = [f"{v:.3f}" if v is not None else "—" for v in values]
            lines.append(f"| `{r['feature']}` | " + " | ".join(formatted) + " |")
        lines.append("")
    lines += ["偏差反映特征与当前入选结果的关联。相关特征可能共同描述同一段训练过程。"
              "全量估计的 95% 区间用 1,000 次按图片重采样得到，误判涉及少于 10 张图片时仅报告点估计。", "",
              "[偏差图](feature_bias.pdf) · [原值分布](feature_distributions_ecdf.pdf) · "
              "[完整统计，含样本数、四分位区间和 δ 区间](feature_bias.csv)", ""]
    (output / "feature_bias.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--dataset", default="voc")
    parser.add_argument("--model", default="yolov7")
    parser.add_argument("--fault-ratio", default="0.1")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cutoff", type=float, default=.4)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("output"))
    args = parser.parse_args()
    if not 0 < args.cutoff < 1:
        parser.error("--cutoff must be in (0, 1)")
    root = args.data_root or Path(read_yaml(ROOT / "config.yaml")["exp_data_dir"])
    experiment = Path(args.dataset) / args.model / f"{args.fault_ratio}_repeat" / f"repeat_{args.repeat}"
    directory = root / "dual_branch/process_features" / experiment
    truth_path = (root / "fault_inject" / args.fault_ratio / args.dataset
                  / "coco_format/annotations_with_miss.json")
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    truth, annos, info = load_truth(truth_path)
    image_by_item = {("anno", str(anno["id"])): name for name, annotations in annos.items()
                     for anno in annotations}
    image_by_item.update({("image", name): name for name in info})
    ranked = read_json(directory / "merged_rank.json")["all_ranking"]
    cutoff = int(args.cutoff * len(ranked))
    anno_features = read_json(directory / "process_features.json")
    images = read_json(directory / "miss_process_features.json")["images"]
    image_features = {name: row["features"] for name, row in images.items()}
    for kind, folder, level, names, features in (
        ("anno", "anno", "标注层", anno_feature_name_list, anno_features),
        ("image", "img", "图片层", img_feature_name_list, image_features),
    ):
        order = [(key(row), rank, segment(row) == "mixed") for rank, row in enumerate(ranked, 1)
                 if row["item_type"] == kind]
        rows, distributions = compare(order, truth, features, names, cutoff, image_by_item)
        out = args.output / folder
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "feature_bias.csv", rows)
        title = "Annotation" if kind == "anno" else "Image"
        draw(rows, names, title, out)
        draw_distributions(distributions, names, title, out)
        write_report(rows, level, experiment, len(ranked), cutoff, args.cutoff, out)
        print(f"Wrote {len(rows)} comparisons to {out}", flush=True)


if __name__ == "__main__":
    main()
