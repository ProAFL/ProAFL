"""Evaluate the combined annotation/image ranking against injected faults."""

import json
import joblib
from pathlib import Path
from utils.common import read_yaml

from helper.data_organization_tools import (
    get_all_error_imgset,
    get_all_explicit_fault_annoids,
    get_all_miss_error_img_name_set,
)
from ours.rank_eval_utils import (
    calc_fpr_fnr_f1,
    calc_top1,
    compute_apfd,
    calc_exam,
    draw_rank_hot,
)



def main():
    with open(annotations_path, encoding="utf-8") as file:
        annotations = json.load(file)
    ranking = joblib.load(rank_path)

    explicit_faults = set(get_all_explicit_fault_annoids(annotations))
    miss_fault_images = get_all_miss_error_img_name_set(annotations)
    fault_items = explicit_faults | miss_fault_images
    fault_images = get_all_error_imgset(annotations)


    ranked_set = set(ranking)
    missing_faults = fault_items - ranked_set
    print(f"The total ranking omits {len(missing_faults)} fault items")

    apfd = compute_apfd(fault_items, ranking)
    fpr, fnr, f1 = calc_fpr_fnr_f1(ranking, fault_items, cut_off=cutoff)
    top1 = calc_top1(annotations, ranking, fault_items, fault_images)
    exam = calc_exam(annotations, ranking)

    print(f"Explicit fault annotations: {len(explicit_faults)}")
    print(f"Images with missing annotations: {len(miss_fault_images)}")
    print(f"Images with any fault: {len(fault_images)}")
    print(f"Ranking length: {len(ranking)}")
    print(f"APFD: {apfd}")
    print(f"FNR: {fnr}")
    print(f"FPR: {fpr}")
    # print(f"F1: {f1}")
    print(f"Top1: {top1}")
    print(f"Exam: {exam}")

    draw_rank_hot([item in fault_items for item in ranking], rank_hot_path)
    print(f"Rank heatmap saved to: {rank_hot_path}")

    indicator = {
        "APFD":apfd,
        "FNR":fnr,
        "FPR":fpr,
        "Top1":top1,
        "Exam":exam
    }
    return indicator
if __name__ == "__main__":
    config = read_yaml("config.yaml")
    data_root = Path(config["exp_data_dir"])
    cutoff = 0.4
    fault_ratio = 0.1
    method_name_list = ["objectlab","deepgini","entropy","margin","loss"]
    dataset_name_list = ["voc","kitti","visdrone"]
    model_name_list = ["yolov7","rtdetr","frcnn"]
    repeat_ids = list(range(1,11))
    indicator_dic = {}
    for method in method_name_list:
        indicator_dic[method] = {}
        for dataset_name in dataset_name_list:
            annotations_path = data_root / f"fault_inject/{fault_ratio}/{dataset_name}/coco_format/annotations_with_miss.json"
            indicator_dic[method][dataset_name] = {}
            for model_name in model_name_list:
                indicator_dic[method][dataset_name][model_name] = {}
                for repeat_id in repeat_ids:
                    rank_dir = data_root / f"rank/{method}/{dataset_name}/{model_name}/{fault_ratio}/repeat_{repeat_id}"
                    rank_path = rank_dir / "rank.joblib"
                    rank_hot_path = rank_dir / "rank_hot.png"
                    indicator = main()
                    indicator_dic[method][dataset_name][model_name][repeat_id] = indicator
                    print(f"{method}|{dataset_name}|{model_name}|{repeat_id}|完成")
    save_path = data_root / "indicator_res" / "others.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(indicator_dic, f, separators=(",", ":"))
    print(f"结果保存在:{save_path}")