"""Plot per-epoch confidence and IoU for annotation errors and their reference group.

Run from the repository root:
    python -m discussion.hardsample.plot_anno_fp_trajectories --comparison {fp,fn,fn-vs-clean}
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from discussion.hardsample.analyze_hard_samples import ROOT, key, load_truth
from ours.dual_branch.common import read_json
from ours.small_utils import read_yaml


METRICS = (
    ("conf_list", "Annotated-class confidence", "conf_threshold_strictly_greater_than"),
    ("iou_list", "Matched-box IoU", "iou_threshold_strictly_greater_than"),
)
COMPARISONS = {
    "fp": ("FP", "Ground clean", False, False),
    "fn": ("FN", "Ground fault", True, True),
    "fn-vs-clean": ("FN", "Ground clean", True, False),
}
GROUP_STYLES = (("#176482", "-"), ("#a84c20", "--"))


def summarize(metrics, groups, epochs):
    summary = {}
    for group, ids in groups.items():
        if not ids:
            raise ValueError(f"No annotations in {group}")
        for field, _, _ in METRICS:
            values = np.array([metrics[anno_id][field] for anno_id in ids], dtype=float)
            if values.shape != (len(ids), epochs) or not np.isfinite(values).all():
                raise ValueError(f"{group} {field} must contain {epochs} finite values per annotation")
            summary[group, field] = np.quantile(values, [.25, .5, .75], axis=0)
    return summary


def draw(summary, sizes, settings, cutoff_rate, output):
    epochs = settings["epochs"]
    late = settings["late_epochs"]
    x = np.arange(1, epochs + 1)
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 9}):
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharex=True, sharey=True,
                                 layout="constrained")
        legend = []
        for panel, (ax, (field, title, threshold_key)) in enumerate(zip(axes, METRICS)):
            ax.axvspan(epochs - late + .5, epochs + .5, color="#eeeeee", zorder=0)
            threshold = settings[threshold_key]
            ax.axhline(threshold, color=".43", lw=.85, ls=":", zorder=1)
            ax.text(.98, threshold, f"Threshold {threshold:g}", transform=ax.get_yaxis_transform(),
                    fontsize=7, ha="right", va="bottom", color=".33",
                    bbox={"facecolor": "#eeeeee", "edgecolor": "none", "pad": 1})
            for group, (color, style) in zip(sizes, GROUP_STYLES):
                q1, median, q3 = summary[group, field]
                ax.fill_between(x, q1, q3, color=color, alpha=.17, linewidth=0, zorder=2)
                (line,) = ax.plot(x, median, color=color, ls=style, lw=1.75, zorder=3,
                                  label=f"{group} (n = {sizes[group]:,})")
                if panel == 0:
                    legend.append(line)
            ax.set_title(f"{'AB'[panel]}  {title}", loc="left", fontsize=10)
            ax.set(xlim=(.5, epochs + .5), ylim=(0, 1.02),
                   xticks=sorted({1, epochs, *range(10, epochs, 10)}), xlabel="Training epoch")
            ax.grid(axis="y", color=".9", lw=.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Feature value")
        legend.append(Patch(facecolor="#eeeeee", label=f"Last {late} epochs"))
        error, reference = sizes
        fig.suptitle(f"Annotation {error} vs {reference.lower()} at the top-{cutoff_rate:.0%} cutoff",
                     fontsize=12)
        fig.legend(handles=legend, loc="outside lower center", frameon=False, ncols=3)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--dataset", default="voc")
    parser.add_argument("--model", default="yolov7")
    parser.add_argument("--fault-ratio", default="0.1")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cutoff", type=float, default=.4)
    parser.add_argument("--comparison", choices=COMPARISONS, default="fp")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 < args.cutoff < 1:
        parser.error("--cutoff must be in (0, 1)")
    error, reference, error_is_fault, reference_is_fault = COMPARISONS[args.comparison]
    reference_slug = reference.lower().replace(" ", "_")
    output = args.output or (Path(__file__).with_name("output") / "anno"
                             / f"anno_{error.lower()}_vs_{reference_slug}_trajectories.pdf")
    root = args.data_root or Path(read_yaml(ROOT / "config.yaml")["exp_data_dir"])
    experiment = Path(args.dataset) / args.model / f"{args.fault_ratio}_repeat" / f"repeat_{args.repeat}"
    feature_dir = root / "dual_branch/process_features" / experiment
    metric_dir = root / "dual_branch/process_metrics" / experiment
    truth_path = (root / "fault_inject" / args.fault_ratio / args.dataset
                  / "coco_format/annotations_with_miss.json")
    truth, _, _ = load_truth(truth_path)
    ranked = read_json(feature_dir / "merged_rank.json")["all_ranking"]
    settings = read_json(feature_dir / "topsis_ranking.json")
    cutoff = int(args.cutoff * len(ranked))
    groups = {error: [], reference: []}
    for rank, row in enumerate(ranked, start=1):
        item = key(row)
        if item[0] != "anno":
            continue
        fault = truth[item]
        if fault == reference_is_fault:
            groups[reference].append(item[1])
        if fault == error_is_fault and (rank <= cutoff) != fault:
            groups[error].append(item[1])
    metrics = read_json(metric_dir / "process_metrics.json")
    summary = summarize(metrics, groups, settings["epochs"])
    sizes = {group: len(ids) for group, ids in groups.items()}
    draw(summary, sizes, settings, args.cutoff, output)
    print(f"Top {cutoff:,}/{len(ranked):,} | {sizes} | {settings['epochs']} epochs")
    for field, title, _ in METRICS:
        error_value, reference_value = (summary[group, field][1, -1] for group in groups)
        print(f"Final epoch {title}: {error} {error_value:.3f}, {reference.lower()} {reference_value:.3f}")
    print(output)


if __name__ == "__main__":
    main()
