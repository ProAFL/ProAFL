import matplotlib.pyplot as plt
import json
import math
from pathlib import Path
from utils.common import read_yaml,read_json


anno_feature_name_list = [
    "late_conf_deficit", "all_conf_deficit", "first_conf_reach", "persistent_class_margin",
    "late_iou_deficit", "all_iou_deficit", "first_iou_reach", "persistent_iou_deficit",
]
img_feature_name_list = [
    "all_presence_rate", "late_presence_rate", "all_confidence_evidence",
    "late_confidence_evidence", "longest_consecutive_presence_rate", "position_stability",
]


def get_missfault_imgname_set(anno_json)->set[str]:
    # 带有.后缀名
    images = anno_json["images"]
    imgId2imgname = {image["id"]:image["file_name"] for image in images}    
    annos = anno_json["annotations"]
    missfault_imgname_set = set()
    for anno in annos:
        if int(anno["fault_type"]) == 4:
            missfault_imgname_set.add(imgId2imgname[anno["image_id"]] )
    return missfault_imgname_set

def group_fault(anno_json):
    annos = anno_json["annotations"]
    fault_group = {
        "class_fault":set[int](),
        "loc_fault":set[int](),
        "redundancy_fault":set[int](),
        "miss_fault":get_missfault_imgname_set(anno_json)
    }
    for anno in annos:
        aid = int(anno["id"])
        fault_type = int(anno["fault_type"])
        if fault_type == 1: # class fault
            fault_group["class_fault"].add(aid)
        elif fault_type == 2: # loc fault
            fault_group["loc_fault"].add(aid)
        elif fault_type == 3: # redundancy fault
            fault_group["redundancy_fault"].add(aid)
    all_fault_set = set().union(fault_group["class_fault"],fault_group["loc_fault"],fault_group["redundancy_fault"],fault_group["miss_fault"])
    fault_group["all_fault"] = all_fault_set
    return fault_group


def get_rankitem():
    with open(rank_json_path, encoding="utf-8") as file:
        ranking = json.load(file)["all_ranking"]
        ranked_items = []
    for item in ranking:
        if item["item_type"] == "anno":
            ranked_items.append(item["anno_id"])
        elif item["item_type"] == "image":
            ranked_items.append(item["image_name"])
        else:
            raise ValueError(f"Unsupported item_type: {item['item_type']}")
    ranked_set = set(ranked_items)
    if len(ranked_items) != len(ranked_set):
        raise ValueError("The total ranking contains duplicate items")
    return ranked_items



def get_fp_tp(top_items,fault_set):
    fp_tp_data = {
        "fp":{"anno":[],"img":[]},
        "tp":{"anno":[],"img":[]}
    }
    for item in top_items:
        if type(item) is int:
            if item in fault_set:
                fp_tp_data["tp"]["anno"].append(item)
            else:
                fp_tp_data["fp"]["anno"].append(item)
        elif type(item) is str:
            if item in fault_set:
                fp_tp_data["tp"]["img"].append(item)
            else:
                fp_tp_data["fp"]["img"].append(item)
        else:
            raise Exception("item type 异常")
    return fp_tp_data


def draw_box_for_anno(feature_name_list,fp_anno_feature_data,tp_anno_feature_data):
    '''
    请给我用plt绘图库，绘制出8个特征，每个特征fp样本和tp样本的数据分布箱线图。
    箱线图中要体现出均值，中位值。
    pdf图输出到"discussion/anno_tpfp.pdf"
    '''

    fp_values = []
    tp_values = []
    for feature_name in feature_name_list:
        fp_feature_values = [
            anno_features[feature_name]
            for anno_features in fp_anno_feature_data.values()
            if feature_name in anno_features and anno_features[feature_name] is not None
        ]
        tp_feature_values = [
            anno_features[feature_name]
            for anno_features in tp_anno_feature_data.values()
            if feature_name in anno_features and anno_features[feature_name] is not None
        ]
        fp_values.append(fp_feature_values)
        tp_values.append(tp_feature_values)

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = []
    box_data = []
    colors = []
    for index in range(len(feature_name_list)):
        positions.extend((index * 3 + 1, index * 3 + 2))
        box_data.extend((fp_values[index], tp_values[index]))
        colors.extend(("green", "red"))

    box = ax.boxplot(
        box_data,
        positions=positions,
        widths=0.7,
        patch_artist=True,
        showmeans=True,
        meanline=True,
        meanprops={"color": "blue", "linestyle": "--", "linewidth": 1.8},
        medianprops={"color": "black", "linewidth": 1.8},
    )
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)

    centers = [index * 3 + 1.5 for index in range(len(feature_name_list))]
    ax.set_xticks(centers)
    ax.set_xticklabels([f"F{i + 1}" for i in range(len(feature_name_list))])
    ax.set_ylabel("Feature value", fontsize=15)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.plot([], [], color="green", marker="s", linestyle="None", label="FP")
    ax.plot([], [], color="red", marker="s", linestyle="None", label="TP")
    ax.plot([], [], color="blue", linestyle="--", label="Mean")
    ax.plot([], [], color="black", linestyle="-", label="Median")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4,
        fontsize=12, frameon=False,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1), pad=0.8)
    fig.savefig("discussion/anno_tpfp.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def analyze_fp_feature_effect_foranno(feature_name_list, fp_anno_feature_data,
                              tp_anno_feature_data, clean_anno_feature_data, all_anno_feature_data):
    """Compare top-40% FP features with TP and the full annotation population.

    Prints per-feature descriptive statistics and standardized mean differences.
    Positive values mean the feature is higher among FP samples; this is an
    association analysis, not causal attribution of TOPSIS distance.
    """
    report = []
    for feature_name in feature_name_list:
        def values(feature_data):
            result = []
            for row in feature_data.values():
                value = row.get(feature_name)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    result.append(float(value))
            return result

        fp = values(fp_anno_feature_data)
        tp = values(tp_anno_feature_data)
        clean = values(clean_anno_feature_data)
        population = values(all_anno_feature_data)
        if not fp or not population:
            continue
        fp_mean = sum(fp) / len(fp)
        population_mean = sum(population) / len(population)
        tp_mean = sum(tp) / len(tp) if tp else None
        clean_mean = sum(clean) / len(clean) if clean else None

        def std(data):
            mean = sum(data) / len(data)
            return math.sqrt(sum((value - mean) ** 2 for value in data) / len(data))

        pooled_std = std(population)
        clean_std = std(clean)
        report.append({
            "feature": feature_name,
            "fp_count": len(fp),
            "fp_mean": fp_mean,
            "fp_median": sorted(fp)[len(fp) // 2],
            "clean_mean":clean_mean,
            "population_count": len(population),
            "population_mean": population_mean,
            "fp_minus_population_mean": fp_mean - population_mean,
            "fp_minus_clean_mean":fp_mean-clean_mean,
            "standardized_difference_population": (
                (fp_mean - population_mean) / pooled_std if pooled_std > 0 else 0.0
            ),
            "standardized_difference_clean": (
                (fp_mean - clean_mean) / clean_std if clean_std > 0 else 0.0
            ),
            "tp_count": len(tp),
            "tp_mean": tp_mean,
            "fp_minus_tp_mean": fp_mean - tp_mean if tp_mean is not None else None,
        })

    report.sort(key=lambda row: abs(row["standardized_difference_clean"]), reverse=True)
    print("\nFP feature analysis (sorted by absolute standardized difference)")
    print(
        f"{'Feature':<34} {'FP mean':>10} {'Clean mean':>10} {'TP mean':>10} "
        f"{'FP-Clean':>10} {'Std diff clean':>10}"
    )
    for row in report:
        tp_mean = "N/A" if row["tp_mean"] is None else f"{row['tp_mean']:.4f}"
        print(
            f"{row['feature']:<34} {row['fp_mean']:>10.4f} "
            f"{row['clean_mean']:>10.4f} {tp_mean:>10} "
            f"{row['fp_minus_clean_mean']:>10.4f} "
            f"{row['standardized_difference_clean']:>10.4f}"
        )
    return report

def analyze_fp_feature_effect_forimg(feature_name_list, fp_img_feature_data,
                              tp_img_feature_data, clean_img_feature_data, all_img_feature_data):
    """Compare top-40% FP image features with TP and all images.

    Prints per-feature mean differences and standardized differences. A
    positive standardized difference means the feature is higher for FP images;
    this describes an association, not a causal TOPSIS contribution.
    """
    all_images = all_img_feature_data.get("images", all_img_feature_data)
    report = []
    for feature_name in feature_name_list:
        def values(feature_data):
            result = []
            for row in feature_data.values():
                feature_values = row.get("features", {})
                value = feature_values.get(feature_name)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    result.append(float(value))
            return result

        fp = values(fp_img_feature_data)
        tp = values(tp_img_feature_data)
        clean = values(clean_img_feature_data)
        population = values(all_images)
        if not fp or not population:
            continue

        fp_mean = sum(fp) / len(fp)
        population_mean = sum(population) / len(population)
        tp_mean = sum(tp) / len(tp) if tp else None
        clean_mean = sum(clean) / len(clean) if clean else None
        population_std = math.sqrt(
            sum((value - population_mean) ** 2 for value in population) / len(population)
        )
        clean_std = math.sqrt(
            sum((value - clean_mean) ** 2 for value in clean) / len(clean)
        )
        report.append({
            "feature": feature_name,
            "fp_count": len(fp),
            "clean_mean":clean_mean,
            "population_count": len(population),
            "population_mean": population_mean,
            "fp_mean": fp_mean,
            "fp_minus_population_mean": fp_mean - population_mean,
            "fp_minus_clean_mean": fp_mean - clean_mean,
            "standardized_difference_population": (
                (fp_mean - population_mean) / population_std
                if population_std > 0 else 0.0
            ),
            "standardized_difference_clean": (
                (fp_mean - clean_mean) / clean_std
                if clean_std > 0 else 0.0
            ),
            "tp_count": len(tp),
            "tp_mean": tp_mean,
            "fp_minus_tp_mean": fp_mean - tp_mean if tp_mean is not None else None,
        })

    report.sort(key=lambda row: abs(row["standardized_difference_clean"]), reverse=True)
    print("\nFP image feature analysis (sorted by absolute standardized difference)")
    print(
        f"{'Feature':<38} {'FP mean':>10} {'Clean mean':>10} {'TP mean':>10} "
        f"{'FP-Clean':>10} {'Std diff clean':>10}"
    )
    for row in report:
        tp_mean = "N/A" if row["tp_mean"] is None else f"{row['tp_mean']:.4f}"
        print(
            f"{row['feature']:<38} {row['fp_mean']:>10.4f} "
            f"{row['clean_mean']:>10.4f} {tp_mean:>10} "
            f"{row['fp_minus_clean_mean']:>10.4f} "
            f"{row['standardized_difference_clean']:>10.4f}"
        )
    return report


def main():
    ranked_items = get_rankitem()
    cut_off = 0.4
    top_items = ranked_items[:int(len(ranked_items)*cut_off)]
    annotation_withmiss_json = read_json(annotation_withmiss_json_path)
    fault_group = group_fault(annotation_withmiss_json)
    fault_set = fault_group["all_fault"]
    clean_set = set(ranked_items) - fault_set # 注意clean set中的imgname指的是不含有miss fault的imgname（但是还是有可能含有其他显示fault的imgname）
    fp_tp_items = get_fp_tp(top_items,fault_set)
    anno_feature_json = read_json(anno_process_features_json_path)
    img_feature_json = read_json(img_process_features_json_path)
    

    fp_anno_feature_data = {}
    for anno_id in fp_tp_items["fp"]["anno"]:
        fp_anno_feature_data[anno_id] = anno_feature_json[str(anno_id)]

    tp_anno_feature_data = {}
    for anno_id in fp_tp_items["tp"]["anno"]:
        tp_anno_feature_data[anno_id] = anno_feature_json[str(anno_id)]
    
    clean_anno_feature_data = {}
    for idd in clean_set:
        if type(idd) is int:
            anno_id = idd
            clean_anno_feature_data[anno_id] = anno_feature_json[str(anno_id)]
    
    fp_img_feature_data = {}
    for imgname in fp_tp_items["fp"]["img"]:
        fp_img_feature_data[imgname] = img_feature_json["images"][imgname]

    tp_img_feature_data = {}
    for imgname in fp_tp_items["tp"]["img"]:
        tp_img_feature_data[imgname] = img_feature_json["images"][imgname]

    clean_img_feature_data = {} # 注意clean set中的imgname指的是不含有miss fault的imgname（但是还是有可能含有其他显示fault的imgname）
    for idd in clean_set:
        if type(idd) is str:
            imgname = idd
            clean_img_feature_data[imgname] = img_feature_json["images"][str(imgname)]


    draw_box_for_anno(anno_feature_name_list,fp_anno_feature_data,clean_anno_feature_data)
    analyze_fp_feature_effect_foranno(
        anno_feature_name_list, fp_anno_feature_data, tp_anno_feature_data, clean_anno_feature_data,
        anno_feature_json,
    )
    analyze_fp_feature_effect_forimg(img_feature_name_list, fp_img_feature_data, tp_img_feature_data, clean_img_feature_data,
        img_feature_json)


if __name__ == "__main__":
    config = read_yaml("config.yaml")
    root_dir = Path(config["exp_data_dir"])

    dataset_name = "voc" # voc|kitti|visdrone
    model_name = "yolov7"
    fault_ratio = 0.1
    repeat_id = 1
    rank_json_path = root_dir/"dual_branch"/"process_features"/dataset_name/model_name/f"{fault_ratio}_repeat"/f"repeat_{repeat_id}"/"merged_rank.json"
    annotation_withmiss_json_path = root_dir/f"fault_inject/{fault_ratio}/{dataset_name}/coco_format/annotations_with_miss.json"

    anno_process_features_json_path = (
        root_dir / "dual_branch" / "process_features" / dataset_name / model_name
        / f"{fault_ratio}_repeat" / f"repeat_{repeat_id}" / "process_features.json"
    )

    img_process_features_json_path = (
        root_dir / "dual_branch" / "process_features" / dataset_name / model_name
        / f"{fault_ratio}_repeat" / f"repeat_{repeat_id}" / "miss_process_features.json"
    )
    output_dir = "discussion"
    
    main()
