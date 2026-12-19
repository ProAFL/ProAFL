"""绘制 VOC/YOLOv7 标注框的训练过程特征分布。"""

import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scienceplots  # 注册 science 和 ieee 样式
import seaborn as sns
import yaml


HERE = Path(__file__).resolve().parent
OUTPUT_PATH = HERE / "results/voc/yolov7/process_feature_distributions_2.pdf"


def load_features(metrics_path, annotations_path):
    with annotations_path.open(encoding="utf-8") as file:
        annotations = json.load(file)["annotations"]
    fault_types = {str(a["id"]): int(a["fault_type"]) for a in annotations}
    with metrics_path.open(encoding="utf-8") as file:
        metrics = json.load(file)

    rows = []
    for annotation_id, metric in metrics.items():
        fault_type = fault_types[annotation_id]
        if fault_type == 0:
            label = "correct"
        elif fault_type in (1, 2, 3):  # 类别错误、定位错误、冗余标注
            label = "fault"
        else:
            continue  # 排除漏标（4）及其他类型
        conf, iou = metric["conf_list"], metric["iou_list"]
        epochs = min(len(conf), len(iou))
        if epochs:
            rows.append((label, fmean(conf[:epochs]), fmean(iou[:epochs])))
    return pd.DataFrame(rows, columns=["label", "Confidence Mean", "IoU Mean"])


def plot_features(features, output_path):
    data = features.melt(id_vars="label", var_name="feature", value_name="value")
    with plt.style.context(["science", "ieee", "no-latex"]):
        plt.rcParams["pdf.fonttype"] = 42
        fig, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
        sns.boxplot(
            data=data, x="feature", y="value", hue="label",
            hue_order=["correct", "fault"],
            palette={"correct": "#2f7d32", "fault": "#c62828"},
            showfliers=False, width=0.62, linewidth=0.8, ax=ax,
        )
        ax.set(xlabel="Process feature", ylabel="Value", ylim=(-0.03, 1.03))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(
            loc="upper left", frameon=False, title=None, fontsize=8,
            handlelength=1.3, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.35,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)


def main():
    with (HERE.parents[1] / "config.yaml").open(encoding="utf-8") as file:
        data_root = Path(yaml.safe_load(file)["exp_data_dir"])
    features = load_features(
        data_root / "dual_branch/process_metrics/voc/yolov7/0.1_repeat/repeat_1/process_metrics.json",
        data_root / "fault_inject/0.1/voc/coco_format/annotations_with_miss.json",
    )
    print(features.groupby("label").agg(["count", "median"]))
    plot_features(features, OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
