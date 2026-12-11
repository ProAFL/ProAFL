"""Plot the saved representative candidate tracks by image ranking outcome.

Run from the repository root: python -m discussion.hardsample.plot_image_trajectories
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from discussion.hardsample.analyze_hard_samples import ROOT, key, load_truth, write_csv
from ours.dual_branch.common import read_json
from ours.dual_branch.process_metrics import box_iou
from ours.small_utils import read_yaml


COMPARISONS = (("FP", "Ground clean"), ("FN", "Ground fault"), ("FN", "Ground clean"))
METRICS = (
    ("presence_rate", "Representative-track presence", "Fraction of images"),
    ("confidence_evidence", "Confidence evidence", "Mean confidence (zero if absent)"),
    ("position_p50", "Track position consistency", "IoU with representative box"),
)
COLORS = ("#176482", "#a84c20")


def summarize(names, ranked_images, image_metrics, epochs):
    present, confidence, position = [], [], []
    for name in names:
        track_id = ranked_images[name]["representative_track_id"]
        if track_id is None:
            continue
        track = next(t for t in image_metrics[name]["tracks"] if t["track_id"] == track_id)
        observed = track["present_list"]
        boxes = track["bbox_list"]
        scores = track["conf_list"]
        if any(len(sequence) != epochs for sequence in (observed, boxes, scores)):
            raise ValueError(f"Track {name}/{track_id} does not have {epochs} epochs")
        present.append(observed)
        confidence.append([score if appears else 0.0 for score, appears in zip(scores, observed)])
        repeated = sum(observed) >= 2
        position.append([box_iou(box, track["representative_bbox"]) if repeated and box is not None
                         else np.nan for box in boxes])
    if not present:
        raise ValueError("A group has no representative candidate tracks")
    present = np.array(present, dtype=bool)
    confidence = np.array(confidence, dtype=float)
    position = np.array(position, dtype=float)
    rows = []
    for epoch in range(epochs):
        overlap = position[:, epoch]
        overlap = overlap[np.isfinite(overlap)]
        q1, median, q3 = np.quantile(overlap, [.25, .5, .75]) if len(overlap) else (None, None, None)
        rows.append({
            "epoch": epoch + 1,
            "group_total": len(names),
            "images_with_track": len(present),
            "present_images": int(present[:, epoch].sum()),
            "presence_rate": present[:, epoch].mean(),
            "confidence_evidence": confidence[:, epoch].mean(),
            "position_n": len(overlap),
            "position_q25": q1, "position_p50": median, "position_q75": q3,
        })
    return rows


def plot(summaries, epochs, late, cutoff, output):
    x = np.arange(1, epochs + 1)
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 9}), PdfPages(output) as pdf:
        for comparison in COMPARISONS:
            fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharex=True, sharey=True,
                                     layout="constrained")
            handles = []
            for group, color, style in zip(comparison, COLORS, ("-", "--")):
                rows = summaries[group]
                counts = rows[0]
                handles.append(Line2D([], [], color=color, ls=style, lw=1.7,
                                      label=f"{group} ({counts['images_with_track']:,} of "
                                            f"{counts['group_total']:,} with a track)"))
                for ax, (field, title, ylabel) in zip(axes, METRICS):
                    y = np.array([row[field] for row in rows], dtype=float)
                    ax.plot(x, y, color=color, ls=style, lw=1.7, zorder=3)
                    if field == "position_p50":
                        low = np.array([row["position_q25"] for row in rows], dtype=float)
                        high = np.array([row["position_q75"] for row in rows], dtype=float)
                        ax.fill_between(x, low, high, alpha=.17, color=color, linewidth=0)
            for panel, (ax, (_, title, ylabel)) in enumerate(zip(axes, METRICS)):
                ax.axvspan(epochs - late + .5, epochs + .5, color="#eeeeee", zorder=0)
                ax.set_title(f"{'ABC'[panel]}  {title}", loc="left", fontsize=10)
                ax.set(xlim=(.5, epochs + .5), ylim=(0, 1.02), xlabel="Training epoch",
                       ylabel=ylabel, xticks=sorted({1, epochs, *range(10, epochs, 10)}))
                ax.tick_params(axis="y", labelleft=True)
                ax.grid(axis="y", color=".9", lw=.6)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
            handles.append(Patch(facecolor="#eeeeee", label=f"Last {late} epochs"))
            fig.suptitle(f"Image-level top-{cutoff:.0%}: {' vs '.join(comparison)}", fontsize=12)
            fig.legend(handles=handles, loc="outside lower center", frameon=False, ncols=3)
            pdf.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--dataset", default="voc")
    parser.add_argument("--model", default="yolov7")
    parser.add_argument("--fault-ratio", default="0.1")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cutoff", type=float, default=.4)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("output") / "img")
    args = parser.parse_args()
    if not 0 < args.cutoff < 1:
        parser.error("--cutoff must be in (0, 1)")
    root = args.data_root or Path(read_yaml(ROOT / "config.yaml")["exp_data_dir"])
    experiment = Path(args.dataset) / args.model / f"{args.fault_ratio}_repeat" / f"repeat_{args.repeat}"
    feature_dir = root / "dual_branch/process_features" / experiment
    metric_dir = root / "dual_branch/process_metrics" / experiment
    truth, _, _ = load_truth(root / "fault_inject" / args.fault_ratio / args.dataset
                              / "coco_format/annotations_with_miss.json")
    ranked = read_json(feature_dir / "merged_rank.json")["all_ranking"]
    features = read_json(feature_dir / "miss_process_features.json")
    metrics = read_json(metric_dir / "miss_process_metrics.json")
    epochs, late = metrics["epochs"], features["late_epochs"]
    if features["epochs"] != epochs or not 1 <= late <= epochs:
        raise ValueError("Feature and metric epoch settings disagree")
    cutoff = int(args.cutoff * len(ranked))
    groups = {"FP": [], "FN": [], "Ground clean": [], "Ground fault": []}
    ranked_images = {}
    for rank, row in enumerate(ranked, 1):
        if row["item_type"] != "image":
            continue
        item = key(row)
        name = item[1]
        ranked_images[name] = row
        if truth[item]:
            groups["Ground fault"].append(name)
            if rank > cutoff:
                groups["FN"].append(name)
        else:
            groups["Ground clean"].append(name)
            if rank <= cutoff:
                groups["FP"].append(name)
    summaries = {group: summarize(names, ranked_images, metrics["images"], epochs)
                 for group, names in groups.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    plot(summaries, epochs, late, args.cutoff, args.output / "image_candidate_trajectories.pdf")
    write_csv(args.output / "image_candidate_trajectories.csv",
              ({"group": group, **row} for group, rows in summaries.items() for row in rows))
    print(f"Saved {len(COMPARISONS)} comparisons over {epochs} epochs to {args.output}")


if __name__ == "__main__":
    main()
