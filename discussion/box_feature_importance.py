'''
讨论:特征的重要性
'''
from pathlib import Path

from sklearn.metrics import roc_auc_score

from utils.common import read_json, read_yaml

BASE_FEATURE_NAMES = (
    "late_conf_deficit", "all_conf_deficit", "first_conf_reach",
    "late_iou_deficit", "all_iou_deficit", "first_iou_reach",
)

CLASS_FEATURE_NAMES = BASE_FEATURE_NAMES[:3] + ("persistent_class_margin",)
GEOMETRY_FEATURE_NAMES = BASE_FEATURE_NAMES[3:] + ("persistent_iou_deficit",)

FEATURE_NAMES = CLASS_FEATURE_NAMES + GEOMETRY_FEATURE_NAMES # 8个特征名称

FAULT_COMPARISONS = (
    ("overall_auc", (1, 2, 3)),
    ("class_auc", (1,)),
    ("loc_auc", (2,)),
    ("redunc_auc", (3,)),
)


def anno_level_feature_importance():
    feature_json = read_json(anno_process_features_json_path)
    annotations = read_json(anno_with_miss_json_path)["annotations"]
    fault_type_by_id = {
        int(anno["id"]): int(anno["fault_type"]) for anno in annotations
    }
    annotated_features = [
        (fault_type_by_id[int(anno_id)], features)
        for anno_id, features in feature_json.items()
    ]

    comparisons = {}
    for name, fault_types in FAULT_COMPARISONS:
        rows = [
            (fault_type != 0, features)
            for fault_type, features in annotated_features
            if fault_type == 0 or fault_type in fault_types
        ]
        labels = [is_fault for is_fault, _ in rows]
        feature_rows = [features for _, features in rows]
        comparisons[name] = (labels, feature_rows, len(set(labels)) == 2)

    for feature_name in FEATURE_NAMES:
        output = [f"feature_name:{feature_name}"]
        for name, (labels, feature_rows, has_both_classes) in comparisons.items():
            auc = float("nan")
            if has_both_classes:
                values = [features[feature_name] for features in feature_rows]
                auc = roc_auc_score(labels, values)
            output.append(f"{name}:{auc:.3f}")
        print("|".join(output))


def main():
    anno_level_feature_importance()

if __name__ == "__main__":

    config = read_yaml("config.yaml")
    root_dir = Path(config["exp_data_dir"])

    dataset_name = "voc" # voc|kitti|visdrone
    model_name = "yolov7" # yolov7|rtdetr|frcnn
    fault_ratio = 0.1
    repeat_id = 1



    anno_process_features_json_path = (
        root_dir / "dual_branch" / "process_features" / dataset_name / model_name
        / f"{fault_ratio}_repeat" / f"repeat_{repeat_id}" / "process_features.json"
    )

    anno_with_miss_json_path = root_dir/"fault_inject"/str(fault_ratio)/dataset_name/"coco_format"/"annotations_with_miss.json"
    main()
