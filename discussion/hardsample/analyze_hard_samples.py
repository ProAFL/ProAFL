"""Analyze binary annotation and image errors with single-feature ablations.

Run from the repository root: python -m discussion.hardsample.analyze_hard_samples
"""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import gzip
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

from discussion.hardsample.hard_sample import anno_feature_name_list, img_feature_name_list
from ours.dual_branch.common import rank_rows, read_json, suspicious_percentiles, topsis_scores
from ours.dual_branch.merge_rank import build_merged_rank
from ours.dual_branch.process_feature import fuse_branch_percentiles
from ours.dual_branch.process_metrics import box_iou
from ours.dual_branch.process_metrics_img import deduplicate_predictions, select_candidates
from ours.small_utils import read_yaml


ROOT = Path(__file__).resolve().parents[2]
LEVELS = (
    ("anno", "anno", ("anno FP", "anno FN"), anno_feature_name_list, ("class", "geometry")),
    ("image", "img", ("img FP", "miss FN"), img_feature_name_list, ("image",)),
)
SEGMENTS = ("mixed", "never_overlapped", "no_candidate")
COLORS = ("#337e9a", "#d58445", "#85639c")


@dataclass(frozen=True)
class Scenario:
    target: str
    feature: str

    @property
    def label(self):
        return f"Drop {self.feature}"


class Branch:
    def __init__(self, keys, features, names):
        self.keys = keys
        self.names = tuple(names)
        self.matrix = np.array([[features[key][name] for name in names] for key in keys],
                               dtype=np.float64)
        self.norms = np.maximum(np.linalg.norm(self.matrix, axis=0), 1e-15)
        self.normalized = self.matrix / self.norms
        self.high = self.normalized.max(axis=0)
        self.low = self.normalized.min(axis=0)
        self.baseline = (topsis_scores(self.matrix) if self.names else np.zeros(len(keys)))

    def scores(self, removed):
        if not removed:
            return self.baseline.copy()
        keep = [i for i, name in enumerate(self.names) if name != removed]
        if not keep:
            raise ValueError("An ablation must retain a ranking feature")
        return topsis_scores(self.matrix[:, keep])

    def replacement_score(self, index, column, value):
        updated = self.normalized[index].copy()
        updated[column] = value / self.norms[column]
        high = np.linalg.norm(updated - self.high)
        low = np.linalg.norm(updated - self.low)
        return float(low / max(high + low, 1e-15))


def key(row):
    if row["item_type"] == "anno":
        return "anno", str(row["anno_id"])
    return "image", row["image_name"]


def segment(row):
    if row["item_type"] == "anno" and row["never_overlapped"]:
        return "never_overlapped"
    if row["item_type"] == "image" and not row["has_candidate"]:
        return "no_candidate"
    return "mixed"


def outcome(fault, inside):
    return ("TP" if inside else "FN") if fault else ("FP" if inside else "TN")


def error_group(item, fault):
    if item[0] == "anno":
        return "anno FN" if fault else "anno FP"
    return "miss FN" if fault else "img FP"


def truth_label(item_type, fault):
    if item_type == "anno":
        return "fault anno" if fault else "clean anno"
    return "miss image" if fault else "no-miss image"


def write_csv(path, rows, fields=None):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as stream:
        rows = iter(rows)
        first = next(rows, None)
        writer = csv.DictWriter(stream, fieldnames=fields or tuple(first or ()))
        writer.writeheader()
        if first is not None:
            writer.writerow(first)
        writer.writerows(rows)


class Ranking:
    def __init__(self, feature_dir):
        self.anno = read_json(feature_dir / "topsis_ranking.json")
        self.image = read_json(feature_dir / "miss_image_ranking.json")
        self.saved = read_json(feature_dir / "merged_rank.json")
        self.anno_features = read_json(feature_dir / "process_features.json")
        image_feature_data = read_json(feature_dir / "miss_process_features.json")
        self.image_features = image_feature_data["images"]
        self.image_late_epochs = image_feature_data["late_epochs"]
        self.anno_rows = sorted(self.anno["ranking"], key=lambda row: row["anno_id"])
        self.image_rows = sorted(self.image["ranking"], key=lambda row: row["image_name"])
        self.anno_ids = [str(row["anno_id"]) for row in self.anno_rows]
        self.image_ids = [row["image_name"] for row in self.image_rows]
        self.indices = {("anno", item): i for i, item in enumerate(self.anno_ids)}
        self.indices.update({("image", item): i for i, item in enumerate(self.image_ids)})
        self.eligible = np.array([not row["never_overlapped"] for row in self.anno_rows])
        self.weight = self.anno["fusion"]["geometry_weight"]
        self.scale = self.saved["merge_rule"]["image_percentile_scale"]
        self.branches = {
            "class": Branch(self.anno_ids, self.anno_features, self.anno["class_feature_names"]),
            "geometry": Branch(self.anno_ids, self.anno_features, self.anno["geometry_feature_names"]),
            "image": Branch(self.image_ids, {i: row["features"] for i, row in self.image_features.items()},
                            self.image["used_feature_names"]),
        }
        if set(self.branches["class"].names + self.branches["geometry"].names) != set(
                self.anno["ranking_feature_names"]):
            raise ValueError("Annotation ranking feature lists disagree")
        self.base, self.base_scores = self.replay()
        saved_rows = self.saved["all_ranking"]
        if list(self.base) != [key(row) for row in saved_rows]:
            raise ValueError("Baseline replay differs from merged_rank.json")
        for row, saved in zip(self.base.values(), saved_rows):
            for field in ("total_rank", "group_percentile", "merge_percentile"):
                if row.get(field) != saved.get(field):
                    raise ValueError(f"Baseline replay differs at {key(row)}, field {field}")
            if not math.isclose(row["source_topsis_score"], saved["source_topsis_score"],
                                rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Baseline score differs at {key(row)}")
        stored = read_json(feature_dir / "branch_scores.json")
        class_raw, geometry_raw, class_pct, geom_pct, fused, _ = self.base_scores
        for field, actual in zip(
            ("class_topsis_score", "geometry_topsis_score", "class_percentile",
             "geometry_percentile", "fused_score"),
            (class_raw, geometry_raw, class_pct, geom_pct, fused),
        ):
            np.testing.assert_allclose(actual, [stored[i][field] for i in self.anno_ids],
                                       rtol=0, atol=1e-12, err_msg=field)

    def replay(self, scenario=None, *, replacement=None):
        removed = {scenario.target: scenario.feature} if scenario else {}
        raw = {name: branch.scores(removed.get(name))
               for name, branch in self.branches.items()}
        if replacement:
            branch, index, score = replacement
            raw[branch][index] = score
        class_pct = suspicious_percentiles(raw["class"], self.eligible)
        geometry_pct = suspicious_percentiles(raw["geometry"], self.eligible)
        fused = fuse_branch_percentiles(class_pct, geometry_pct, self.weight)
        fused[~self.eligible] = 0.0
        annos = rank_rows([{**r, "topsis_score": float(s)} for r, s in zip(self.anno_rows, fused)],
                          "anno_id")
        images = rank_rows([{**r, "topsis_score": float(s)}
                            for r, s in zip(self.image_rows, raw["image"])], "image_name")
        merged = build_merged_rank({"ranking": annos}, {"ranking": images},
                                   image_percentile_scale=self.scale)
        return {key(r): r for r in merged["all_ranking"]}, (
            raw["class"], raw["geometry"], class_pct, geometry_pct, fused, raw["image"],
        )

    def scenarios(self, feature_names, targets):
        active = {name: target for target in targets for name in self.branches[target].names}
        return {
            scenario.label: scenario
            for scenario in (Scenario(active[name], name) for name in feature_names if name in active
                             and len(self.branches[active[name]].names) > 1)
        }

    def source_details(self, item, scores):
        if item[0] == "image":
            return {}
        i = self.indices[item]
        c, g, pc, pg, _, _ = scores
        gap = pc[i] - self.weight * pg[i]
        dominant = ("tie" if gap == 0 else ("class" if gap > 0 else "geometry"))
        return {
            "class_topsis": c[i], "geometry_topsis": g[i], "class_percentile": pc[i],
            "geometry_percentile": pg[i], "weighted_branch_gap": gap,
            "dominant_branch": dominant if self.eligible[i] else "",
        }


def load_truth(path):
    data = read_json(path)
    info = {row["file_name"]: row for row in data["images"]}
    names = {row["id"]: name for name, row in info.items()}
    annos = defaultdict(list)
    truth = {("image", name): False for name in info}
    for row in data["annotations"]:
        name = names[row["image_id"]]
        annos[name].append(row)
        fault = int(row["fault_type"])
        if fault == 4:
            truth["image", name] = True
        else:
            truth["anno", str(row["id"])] = fault != 0
    return truth, annos, info


def count_outcomes(rows, truth, cutoff):
    return Counter((error_group(item, truth[item]), segment(row),
                    outcome(truth[item], row["total_rank"] <= cutoff)) for item, row in rows.items())


def metadata(item, row, truth, cutoff):
    return {
        "item_type": item[0], "item_id": item[1], "fault": truth_label(item[0], truth[item]),
        "error_group": error_group(item, truth[item]), "segment": segment(row),
        "outcome": outcome(truth[item], row["total_rank"] <= cutoff),
        "rank": row["total_rank"], "rank_minus_k": row["total_rank"] - cutoff,
        "source_score": row["source_topsis_score"], "group_percentile": row.get("group_percentile"),
        "merge_percentile": row.get("merge_percentile"),
    }


def ablate(engine, base, groups, scenarios, truth, cutoff, output, config):
    classes = {i: outcome(truth[i], row["total_rank"] <= cutoff) for i, row in base.items()}
    summaries, changes = [], {}
    path = output / "sample_attribution.csv.gz"
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        writer = None
        for scenario in scenarios.values():
            rows, scores = engine.replay(scenario)
            transitions = Counter()
            changed = {}
            for item, old in base.items():
                new = rows[item]
                before = classes[item]
                after = outcome(truth[item], new["total_rank"] <= cutoff)
                group = error_group(item, truth[item])
                transitions[group, before, after] += 1
                if before == after and before in ("TP", "TN"):
                    continue
                change = new["total_rank"] - old["total_rank"]
                record = {
                    **config, "scenario": scenario.label, "target": scenario.target,
                    "removed_feature": scenario.feature,
                    **metadata(item, old, truth, cutoff),
                    **engine.source_details(item, engine.base_scores),
                    "new_outcome": after, "new_rank": new["total_rank"], "delta_rank": change,
                    "new_source_score": new["source_topsis_score"],
                    "new_group_percentile": new.get("group_percentile"),
                    "new_merge_percentile": new.get("merge_percentile"),
                    **{f"new_{k}": v for k, v in engine.source_details(item, scores).items()},
                }
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=tuple(record))
                    writer.writeheader()
                writer.writerow(record)
                if before in ("FP", "FN"):
                    changed[item] = (after, new["total_rank"], new.get("group_percentile"))
            changes[scenario.label] = changed
            for group in groups:
                bad, good = ("FP", "TN") if group.endswith("FP") else ("FN", "TP")
                fixed = transitions[group, bad, good]
                added = transitions[group, good, bad]
                initial = fixed + transitions[group, bad, bad]
                summaries.append({
                    "scenario": scenario.label, "target": scenario.target,
                    "removed_feature": scenario.feature, "group": group, "original_errors": initial,
                    "corrected": fixed, "new_errors": added, "errors_after": initial - fixed + added,
                    "net_change": added - fixed, "correction_rate": fixed / initial if initial else None,
                })
    write_csv(output / "ablation_summary.csv", summaries)
    return summaries, changes


def distribution(base, groups, names, features, truth, cutoff, window, output):
    cohort = defaultdict(list)
    for item, row in base.items():
        if segment(row) != "mixed":
            continue
        group = error_group(item, truth[item])
        label = outcome(truth[item], row["total_rank"] <= cutoff)
        cohort["mixed", group, label].append(item)
        if cutoff - window < row["total_rank"] <= cutoff + window:
            cohort["boundary", group, label].append(item)
    data, summary = {}, []
    for scope in ("mixed", "boundary"):
        for group in groups:
            bad, good = ("FP", "TN") if group.endswith("FP") else ("FN", "TP")
            for name in names:
                a, b = [
                    np.array([features[item[1]][name] for item in cohort[scope, group, label]])
                    for label in (bad, good)
                ]
                b.sort()
                delta = ((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right") - len(b)).sum()
                         / (len(a) * len(b))) if len(a) and len(b) else None
                stats = {}
                for prefix, values in (("error", a), ("control", b)):
                    q = np.quantile(values, [.25, .5, .75]) if values.size else (None, None, None)
                    stats.update({f"{prefix}_n": len(values), **dict(zip(
                        (f"{prefix}_q25", f"{prefix}_median", f"{prefix}_q75"), q))})
                summary.append({"scope": scope, "group": group, "feature": name, **stats,
                                "cliffs_delta": delta})
                data[scope, group, name] = (a, b)
    write_csv(output / "feature_distributions.csv", summary)
    return summary, data, cohort


def save_figure(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_composition(counts, groups, output):
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    y = np.arange(len(groups))
    left = np.zeros(len(groups))
    for band, color in zip(SEGMENTS, COLORS):
        values = [counts[group, band, group.split()[-1]] for group in groups]
        if not any(values):
            continue
        ax.barh(y, values, left=left, label=band.replace("_", " "), color=color)
        left += values
    for k, group in enumerate(groups):
        parts = [counts[group, band, group.split()[-1]] for band in SEGMENTS]
        text = " + ".join(str(v) for v in parts if v) or "0"
        ax.text(left[k] + max(left.max(), 1) * .025, k, text, va="center")
    ax.set_yticks(y, groups)
    ax.set_xlim(0, max(left.max(), 1) * 1.25)
    ax.invert_yaxis()
    ax.set_xlabel("Items")
    if left.any():
        ax.legend(loc="lower right", frameon=False)
    fig.suptitle("Baseline errors by ranking segment")
    save_figure(fig, output / "01_error_composition.pdf")


def plot_distributions(summary, data, groups, output):
    with PdfPages(output / "02_feature_distributions.pdf") as pdf:
        for scope, title in (("mixed", "Evidence-backed items"), ("boundary", "Near the cutoff")):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
            for group, ax in zip(groups, axes.flat):
                rows = [r for r in summary if r["scope"] == scope and r["group"] == group]
                y = np.arange(len(rows))
                ax.set_yticks(y, [r["feature"] for r in rows], fontsize=8)
                ax.invert_yaxis()
                ax.set_xlim(-1.05, 1.05)
                ax.set_xlabel("Cliff’s δ")
                ax.axvline(0, color=".7", lw=1)
                for j, r in enumerate(rows):
                    if r["cliffs_delta"] is not None:
                        ax.scatter(r["cliffs_delta"], j, color=COLORS[0], s=28)
                if rows:
                    ax.set_title(f"{group} vs control ({rows[0]['error_n']} / {rows[0]['control_n']})",
                                 fontsize=10)
            fig.suptitle(title)
            pdf.savefig(fig)
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for group, ax in zip(groups, axes.flat):
            rows = [r for r in summary if r["scope"] == "mixed" and r["group"] == group
                    and r["cliffs_delta"] is not None]
            if not rows:
                ax.set_title(group)
                ax.text(.5, .5, "No comparable samples", transform=ax.transAxes, ha="center")
                ax.set_axis_off()
                continue
            name = max(rows, key=lambda r: abs(r["cliffs_delta"]))["feature"]
            values = data["mixed", group, name]
            for sample, label, color in zip(values, (group.split()[-1], "control"), COLORS):
                if len(sample) <= 8:
                    ax.scatter(np.sort(sample), np.arange(1, len(sample) + 1) / len(sample),
                               color=color, label=f"{label} (n={len(sample)})", zorder=3)
                else:
                    ax.step(np.sort(sample), np.arange(1, len(sample) + 1) / len(sample),
                            where="post", color=color, label=f"{label} (n={len(sample)})")
            ax.set_title(group)
            ax.set_xlabel(name)
            ax.set_ylabel("Empirical CDF")
            ax.legend(frameon=False)
        fig.suptitle("Original values for the largest |δ| in each group")
        pdf.savefig(fig)
        plt.close(fig)


def plot_ablation(summary, scenarios, groups, output):
    records = {(r["scenario"], r["group"]): r for r in summary}
    labels = list(scenarios)
    if not labels:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(.5, .5, "No ranking feature can be removed", ha="center", va="center")
        ax.set_axis_off()
        save_figure(fig, output / "03_ablation_heatmap.pdf")
        return
    rate = np.array([[records[s, g]["correction_rate"] if records[s, g]["original_errors"] else np.nan
                      for g in groups] for s in labels])
    net = np.array([[records[s, g]["net_change"] for g in groups] for s in labels])
    fig, axes = plt.subplots(1, 2, figsize=(10, max(4, .38 * len(labels) + 1.4)), layout="constrained")
    max_net = max(1, np.max(np.abs(net)))
    for ax, title, values, cmap, settings in (
        (axes[0], "Original errors corrected", rate, "Blues", {"vmin": 0, "vmax": 1}),
        (axes[1], "Net error count change", net, "RdBu_r",
         {"norm": TwoSlopeNorm(vmin=-max_net, vcenter=0, vmax=max_net)}),
    ):
        image = ax.imshow(values, aspect="auto", cmap=cmap, **settings)
        fig.colorbar(image, ax=ax, shrink=.85, pad=.02)
        ax.set_xticks(range(len(groups)), groups, rotation=32, ha="right")
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else [])
        ax.set_title(title)
        for i, label in enumerate(labels):
            for j, group in enumerate(groups):
                r = records[label, group]
                if ax is axes[0]:
                    text = f"{r['corrected']}/{r['original_errors']}" if r["original_errors"] else "—"
                    dark = r["correction_rate"] is not None and r["correction_rate"] > .63
                else:
                    text = f"{net[i, j]:+d}" if net[i, j] else "0"
                    dark = abs(net[i, j]) > .65 * max_net
                ax.text(j, i, text, ha="center", va="center", color="white" if dark else "black",
                        fontsize=8)
    save_figure(fig, output / "03_ablation_heatmap.pdf")


def xyxy(anno):
    x, y, w, h = anno["bbox"]
    return x, y, x + (w if w > 0 else w + 1), y + (h if h > 0 else h + 1)


def trace_misses(engine, truth, annos, metric, cutoff, min_iou):
    diagnoses = []
    for item, row in engine.base.items():
        if item[0] != "image" or not truth[item] or row["total_rank"] <= cutoff:
            continue
        name = item[1]
        chosen = row["representative_track_id"]
        tracks = metric["images"][name]["tracks"]
        for anno in (a for a in annos[name] if int(a["fault_type"]) == 4):
            target = xyxy(anno)
            best = {
                track["track_id"]: max(box_iou(box, target)
                                       for box in track["bbox_list"] if box is not None)
                for track in tracks
            }
            best_id = max(best, key=best.get) if best else None
            best_rep = best.get(chosen, 0.0)
            if not best:
                reason = "no_candidate_track"
            elif best[best_id] < min_iou:
                reason = "no_target_matching_track"
            elif best_rep < min_iou:
                reason = "matching_track_not_selected"
            else:
                reason = "representative_matches_target"
            diagnoses.append({
                "image": name, "miss_anno_id": anno["id"], "rank": row["total_rank"],
                "candidate_tracks": len(best), "reason": reason, "match_iou": min_iou,
                "best_track_id": best_id, "best_track_iou": best.get(best_id, 0.0),
                "representative_track_id": chosen, "representative_best_iou": best_rep,
            })
    return diagnoses


def audit_predictions(pred_dir, raw_misses, overlap_fp, annos, metric, min_iou):
    stages = ("no_raw_match", "removed_by_dedup", "below_confidence",
              "filtered_by_visible_annotations", "passes_candidate_filter")
    epochs = metric["epochs"]
    files = [pred_dir / f"epoch_{i}_predicted_bboxs.json" for i in range(epochs)]
    if not all(path.is_file() for path in files):
        for row in raw_misses + overlap_fp:
            row["raw_replay"] = "predictions_unavailable"
        return
    settings = metric["settings"]
    ids = {str(a["id"]): a for rows in annos.values() for a in rows}
    targets = defaultdict(list)
    for row in raw_misses:
        name = row["image"]
        targets[name].append((row["miss_anno_id"], xyxy(ids[str(row["miss_anno_id"])])))
    visible = {name: [xyxy(a) for a in annos[name] if int(a["fault_type"]) != 4]
               for name in targets}
    overlap_targets = defaultdict(list)
    for row in overlap_fp:
        overlap_targets[row["image"]].append((row["anno_id"], xyxy(ids[row["anno_id"]])))
    stages_reached, mismatches = Counter(), Counter()
    max_iou, overlap_epochs = defaultdict(float), Counter()
    for epoch, path in enumerate(files):
        predictions = read_json(path)
        for name, boxes in targets.items():
            raw = predictions.get(name, {}).get("predicted_bboxs", [])
            dedup = deduplicate_predictions(raw, name, epoch,
                                            duplicate_iou=settings["duplicate_iou_inclusive"])
            conf = [r for r in dedup if r["conf"] >= settings["min_candidate_conf"]]
            candidates = select_candidates(
                conf, visible[name], min_candidate_conf=settings["min_candidate_conf"],
                max_anno_iou=settings["max_anno_iou_exclusive"],
                max_anno_coverage=settings["max_anno_coverage_exclusive"],
            )
            if len(candidates) != metric["images"][name]["candidate_count_per_epoch"][epoch]:
                mismatches[name] += 1
            for anno_id, target in boxes:
                for stage, predictions_at_stage in enumerate((raw, dedup, conf, candidates), 1):
                    if any(box_iou(target, p["bbox"]) >= min_iou for p in predictions_at_stage):
                        stages_reached[name, anno_id] = max(stages_reached[name, anno_id], stage)
        for name, boxes in overlap_targets.items():
            raw = predictions.get(name, {}).get("predicted_bboxs", [])
            for anno_id, target in boxes:
                best = max((box_iou(target, p["bbox"]) for p in raw), default=0.0)
                max_iou[anno_id] = max(max_iou[anno_id], best)
                overlap_epochs[anno_id] += best > 0
    for row in raw_misses:
        name, anno_id = row["image"], row["miss_anno_id"]
        row["raw_replay"] = stages[stages_reached[name, anno_id]]
        row["candidate_count_mismatch_epochs"] = mismatches[name]
    for row in overlap_fp:
        anno_id = row["anno_id"]
        row["raw_replay"] = "overlaps_in_raw_predictions" if overlap_epochs[anno_id] else "no_raw_overlap"
        row["raw_overlap_epochs"] = overlap_epochs[anno_id]
        row["raw_max_iou"] = max_iou[anno_id]


def choose_cases(base, truth, cutoff, changes, diagnoses):
    pools = defaultdict(list)
    for item, row in base.items():
        label = outcome(truth[item], row["total_rank"] <= cutoff)
        if label in ("FP", "FN"):
            pools[error_group(item, truth[item])].append(item)
    options = defaultdict(list)
    for label, change_by_item in changes.items():
        for item, (after, new_rank, _) in change_by_item.items():
            old = base[item]["total_rank"]
            if (old <= cutoff) != (new_rank <= cutoff):
                options[item].append((label, new_rank))
    cases = []
    for items in pools.values():
        near = sorted(items, key=lambda i: abs(base[i]["total_rank"] - cutoff))
        for band in SEGMENTS:
            subset = [item for item in near if segment(base[item]) == band]
            for candidates in ([i for i in subset if i in options], [i for i in subset if i not in options]):
                if candidates:
                    cases.append(candidates[0])
    for reason in ("matching_track_not_selected", "representative_matches_target"):
        matches = [("image", r["image"]) for r in diagnoses if r["reason"] == reason]
        if matches:
            cases.append(min(matches, key=lambda i: abs(base[i]["total_rank"] - cutoff)))
    return list(dict.fromkeys(cases))


def local_replacements(engine, item, group, scenarios, changes, cohort, cutoff):
    baseline = engine.base[item]
    if segment(baseline) != "mixed":
        return []
    bad, good = ("FP", "TN") if group.endswith("FP") else ("FN", "TP")
    reference = cohort["boundary", group, good]
    scope = "boundary"
    if not reference:
        reference = sorted(cohort["mixed", group, good],
                           key=lambda i: abs(engine.base[i]["total_rank"] - cutoff))[:50]
        scope = "nearest_controls_outside_window"
    if not reference:
        return []
    reference_indices = [engine.indices[i] for i in reference]
    index = engine.indices[item]
    candidates = sorted(
        (s for s in scenarios.values() if (s.target == "image") == (item[0] == "image")),
        key=lambda s: (changes[s.label][item][0] == bad,
                       (1 if bad == "FN" else -1) * changes[s.label][item][1]),
    )
    local = []
    for scenario in candidates[:2]:
        branch = engine.branches[scenario.target]
        column = branch.names.index(scenario.feature)
        replacement = float(np.median(branch.matrix[reference_indices, column]))
        score = branch.replacement_score(index, column, replacement)
        rows, _ = engine.replay(replacement=(scenario.target, index, score))
        new = rows[item]
        local.append({
            "item_type": item[0], "item_id": item[1], "group": group, "target": scenario.target,
            "feature": scenario.feature, "reference_n": len(reference), "reference_scope": scope,
            "old_value": branch.matrix[index, column], "replacement_value": replacement,
            "old_branch_topsis": branch.baseline[index], "new_branch_topsis": score,
            "old_rank": baseline["total_rank"], "new_rank": new["total_rank"],
            "old_group_percentile": baseline["group_percentile"],
            "new_group_percentile": new["group_percentile"],
            "crossed_cutoff": (baseline["total_rank"] <= cutoff) != (new["total_rank"] <= cutoff),
        })
    return local


def draw_boxes(ax, name, rows, track, best_track, info, image_dirs):
    path = next((folder / name for folder in image_dirs if (folder / name).is_file()), None)
    if path:
        ax.imshow(plt.imread(path))
    else:
        extents = [xyxy(a) for a in rows]
        for candidate in (track, best_track):
            if candidate:
                extents.append(candidate["representative_bbox"])
        width = info.get("width") or max((b[2] for b in extents), default=1)
        height = info.get("height") or max((b[3] for b in extents), default=1)
        ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal")
    used = set()
    boxes = [(xyxy(a), "Missing truth" if int(a["fault_type"]) == 4 else "Visible annotation",
              "#d1495b" if int(a["fault_type"]) == 4 else "#e1a938") for a in rows]
    if track:
        boxes.append((track["representative_bbox"], "Representative track", "#3185ad"))
    if best_track and best_track != track:
        boxes.append((best_track["representative_bbox"], "Best matched track", "#4ba56a"))
    for (x, y, x2, y2), label, color in boxes:
        ax.add_patch(Rectangle((x, y), x2 - x, y2 - y, fill=False, ec=color, lw=1.6,
                               label=label if label not in used else None))
        used.add(label)
    if used:
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.02), fontsize=7, frameon=False, ncol=2)
    ax.set_title("Bounding boxes" if path else "Bounding boxes (image coordinates)")
    ax.set_axis_off()


def plot_cases(cases, engine, truth, cutoff, changes, locals_by_item, metrics, image_metrics,
               annos, info, diagnoses, image_dirs, output):
    case_rows = []
    with PdfPages(output / "04_case_trajectories.pdf") as pdf:
        for item in cases:
            row = engine.base[item]
            group = error_group(item, truth[item])
            candidates = sorted(
                [(label, changed[item][1]) for label, changed in changes.items()],
                key=lambda pair: ((pair[1] <= cutoff) == (row["total_rank"] <= cutoff),
                                  -abs(pair[1] - row["total_rank"])),
            )
            distinct = list(dict.fromkeys(rank for _, rank in candidates))
            chosen = [next(pair for pair in candidates if pair[1] == rank) for rank in distinct[:3]]
            chosen += [("Local: " + r["feature"], r["new_rank"])
                       for r in sorted(locals_by_item[item], key=lambda r: not r["crossed_cutoff"])[:2]]
            is_anno = item[0] == "anno"
            fig, axes = plt.subplots(1, 2 if is_anno else 3, figsize=(12 if is_anno else 16, 4.5),
                                     layout="constrained")
            rank_ax, trace_ax = axes[:2]
            original = row["total_rank"]
            for j, (_, updated) in enumerate(chosen):
                rank_ax.plot([original, updated], [j, j], color=".6", lw=2)
                rank_ax.scatter(original, j, facecolor="white", edgecolor=COLORS[0], zorder=3)
                rank_ax.scatter(updated, j, color=COLORS[1], zorder=3)
            rank_ax.axvline(cutoff, color="#d1495b", ls="--", label=f"K = {cutoff:,}")
            rank_ax.set_yticks(range(len(chosen)), [label for label, _ in chosen], fontsize=8)
            rank_ax.invert_yaxis()
            rank_ax.set_xlabel("Global rank (smaller is earlier)")
            rank_ax.legend(loc="best", frameon=False)
            if is_anno:
                trace = metrics[item[1]]
                trace_ax.plot(trace["conf_list"], color=COLORS[0], label="Annotated class confidence")
                trace_ax.plot(trace["iou_list"], color=COLORS[1], label="Matched box IoU")
                for name, color in (("conf", COLORS[0]), ("iou", COLORS[1])):
                    threshold = engine.anno[f"{name}_threshold_strictly_greater_than"]
                    trace_ax.axhline(threshold, color=color, ls=":", lw=1, label=f"{name} threshold")
                late = engine.anno["late_epochs"]
                epochs = len(trace["conf_list"])
            else:
                name = item[1]
                tracks = {t["track_id"]: t for t in image_metrics["images"][name]["tracks"]}
                chosen_id = row["representative_track_id"]
                track = tracks.get(chosen_id)
                target_rows = [r for r in diagnoses if r["image"] == name]
                target = max(target_rows, key=lambda r: r["best_track_iou"], default=None)
                best_track = tracks.get(target["best_track_id"]) if target else None
                if track:
                    trace_ax.step(range(len(track["present_list"])), track["present_list"], where="mid",
                                  color=COLORS[0], label="Representative presence")
                    trace_ax.plot([v if v is not None else np.nan for v in track["conf_list"]],
                                  color=COLORS[1], label="Representative confidence")
                if best_track and best_track != track:
                    trace_ax.plot([v if v is not None else np.nan for v in best_track["conf_list"]],
                                  color="#4ba56a", ls="--", label="Best matched confidence")
                if not track:
                    trace_ax.text(.5, .55, "No representative track", transform=trace_ax.transAxes,
                                  ha="center")
                trace_ax.axhline(image_metrics["settings"]["min_candidate_conf"], color=".4", ls=":",
                                 label="Candidate confidence threshold")
                draw_boxes(axes[2], name, annos[name], track, best_track, info[name], image_dirs)
                late = engine.image_late_epochs
                epochs = image_metrics["epochs"]
            trace_ax.axvspan(epochs - late - .5, epochs - .5, color=".75", alpha=.25, label="Late window")
            trace_ax.set(xlim=(-.5, epochs - .5), ylim=(-.05, 1.07), xlabel="Epoch")
            trace_ax.legend(loc="upper left", fontsize=8, frameon=False)
            fig.suptitle(f"{group}  |  {item[1]}  |  {segment(row).replace('_', ' ')}  |  rank {original:,}")
            pdf.savefig(fig)
            plt.close(fig)
            for label, new_rank in chosen:
                case_rows.append({
                    "item_type": item[0], "item_id": item[1], "group": group,
                    "segment": segment(row), "scenario": label, "old_rank": original,
                    "new_rank": new_rank, "crossed_cutoff": (original <= cutoff) != (new_rank <= cutoff),
                })
    return case_rows


def audit_summary(engine, base, groups, item_type, truth, cutoff, counts, output, config):
    rows = [
        {"group": group, "segment": band, **{label: counts[group, band, label]
                                           for label in ("FP", "TN", "TP", "FN")}}
        for group in groups for band in SEGMENTS
    ]
    write_csv(output / "baseline_counts.csv", rows)
    write_csv(output / "ranking_coverage.csv", [
        {"item_type": kind, "fault": truth_label(kind, fault), "unranked_count": total}
        for (kind, fault), total in sorted(Counter(
            (item[0], fault) for item, fault in truth.items()
            if item[0] == item_type and item not in base).items())
    ], ("item_type", "fault", "unranked_count"))
    selected = [(item, row) for item, row in base.items() if row["total_rank"] <= cutoff]
    postponed = [(item, row) for item, row in base.items() if row["total_rank"] > cutoff]
    boundary = selected[-3:] + postponed[:3]
    write_csv(output / "cutoff_neighbors.csv", [metadata(i, r, truth, cutoff) for i, r in boundary])
    last, first_out = list(engine.base.values())[cutoff - 1:cutoff + 1]
    tied = (segment(last) == segment(first_out) == "mixed"
            and last["merge_percentile"] == first_out["merge_percentile"])
    write_csv(output / "run_summary.csv", [{
        **config, "global_n": len(engine.base), "global_k": cutoff,
        "item_type": item_type, "level_n": len(base), "level_selected": len(selected),
        "cutoff_splits_merge_tie": tied,
        "image_percentile_scale": engine.scale, "geometry_weight": engine.weight,
    }])
    write_csv(output / "baseline_items.csv.gz", [
        {**metadata(i, row, truth, cutoff), **engine.source_details(i, engine.base_scores)}
        for i, row in base.items()
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--dataset", default="voc")
    parser.add_argument("--model", default="yolov7")
    parser.add_argument("--fault-ratio", default="0.1")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cutoff", type=float, default=.4)
    parser.add_argument("--match-iou", type=float, default=.5)
    parser.add_argument("--image-dir", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("output"))
    args = parser.parse_args()
    if not 0 < args.cutoff < 1 or not 0 < args.match_iou <= 1:
        parser.error("--cutoff must be in (0, 1) and --match-iou must be in (0, 1]")
    root = args.data_root or Path(read_yaml(ROOT / "config.yaml")["exp_data_dir"])
    experiment = Path(args.dataset) / args.model / f"{args.fault_ratio}_repeat" / f"repeat_{args.repeat}"
    feature_dir = root / "dual_branch/process_features" / experiment
    metric_dir = root / "dual_branch/process_metrics" / experiment
    pred_dir = (root / "collection_process_info" / args.dataset / args.model / "collected_predict_boxes"
                / f"inject_{args.fault_ratio}_repeat" / f"repeat_{args.repeat}")
    output = args.output
    for _, folder, *_ in LEVELS:
        (output / folder).mkdir(parents=True, exist_ok=True)
    config = {"dataset": args.dataset, "model": args.model, "fault_ratio": args.fault_ratio,
              "repeat": args.repeat, "cutoff": args.cutoff}
    engine = Ranking(feature_dir)
    cutoff = int(args.cutoff * len(engine.base))
    if not cutoff:
        parser.error("--cutoff yields an empty selection")
    truth_path = (root / "fault_inject" / args.fault_ratio / args.dataset
                  / "coco_format/annotations_with_miss.json")
    truth, annos, info = load_truth(truth_path)
    unknown = engine.base.keys() - truth.keys()
    if unknown:
        raise ValueError(f"{len(unknown)} ranking items have no matching ground truth")
    print(f"Replayed {len(engine.base):,} items; K={cutoff:,}", flush=True)
    metrics = read_json(metric_dir / "process_metrics.json")
    image_metrics = read_json(metric_dir / "miss_process_metrics.json")
    diagnoses = trace_misses(engine, truth, annos, image_metrics, cutoff, args.match_iou)
    names_by_anno = {str(a["id"]): name for name, rows in annos.items() for a in rows}
    overlap_fp = [{"anno_id": item[1], "image": names_by_anno[item[1]], "rank": row["total_rank"],
                   "stored_overlap_epochs": sum(metrics[item[1]]["has_overlap_list"])}
                  for item, row in engine.base.items()
                  if segment(row) == "never_overlapped" and not truth[item]
                  and row["total_rank"] <= cutoff]
    unmatched = [r for r in diagnoses if r["reason"] in ("no_candidate_track", "no_target_matching_track")]
    audit_predictions(pred_dir, unmatched, overlap_fp, annos, image_metrics, args.match_iou)
    write_csv(output / "img" / "miss_fn_diagnosis.csv", diagnoses, (
        "image", "miss_anno_id", "rank", "candidate_tracks", "reason", "match_iou", "best_track_id",
        "best_track_iou", "representative_track_id", "representative_best_iou", "raw_replay",
        "candidate_count_mismatch_epochs",
    ))
    write_csv(output / "anno" / "never_overlapped_fp_audit.csv", overlap_fp, (
        "anno_id", "image", "rank", "stored_overlap_epochs", "raw_replay", "raw_overlap_epochs", "raw_max_iou",
    ))
    image_dirs = args.image_dir + [root / "datasets" / f"{args.dataset}-coco" / split
                                   for split in ("train", "val", "test")]
    window = math.ceil(.01 * len(engine.base))
    for item_type, folder, groups, feature_names, targets in LEVELS:
        destination = output / folder
        base = {item: row for item, row in engine.base.items() if item[0] == item_type}
        is_anno = item_type == "anno"
        features = (engine.anno_features if is_anno else
                    {name: row["features"] for name, row in engine.image_features.items()})
        level_diagnoses = [] if is_anno else diagnoses
        counts = count_outcomes(base, truth, cutoff)
        audit_summary(engine, base, groups, item_type, truth, cutoff, counts, destination, config)
        plot_composition(counts, groups, destination)
        names = [name for name in feature_names if any(name in engine.branches[target].names
                                                       for target in targets)]
        feature_summary, values, cohort = distribution(base, groups, names, features, truth, cutoff,
                                                        window, destination)
        plot_distributions(feature_summary, values, groups, destination)
        scenarios = engine.scenarios(feature_names, targets)
        summary, changes = ablate(engine, base, groups, scenarios, truth, cutoff, destination, config)
        plot_ablation(summary, scenarios, groups, destination)
        cases = choose_cases(base, truth, cutoff, changes, level_diagnoses)
        locals_by_item = {i: local_replacements(engine, i, error_group(i, truth[i]), scenarios,
                                               changes, cohort, cutoff) for i in cases}
        write_csv(destination / "local_replacements.csv", [r for rows in locals_by_item.values() for r in rows])
        case_rows = plot_cases(cases, engine, truth, cutoff, changes, locals_by_item, metrics,
                               image_metrics, annos, info, level_diagnoses, image_dirs, destination)
        write_csv(destination / "illustrated_cases.csv", case_rows)
        print(f"Completed {len(scenarios)} {folder}-level ablations", flush=True)
    print(f"Wrote analysis to {output}", flush=True)


if __name__ == "__main__":
    main()
