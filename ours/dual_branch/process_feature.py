"""支持原版 3+3 六维和扩展 4+4 八维排序，默认使用对称八维。

复用 process_metrics.json 的框匹配结果，回查原预测文件的完整类别得分。
输出字段和返回结构兼容原有合并与修复模块。
运行本模块会写入 __main__ 中设置的输出目录。
"""

from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from ours.dual_branch.common import (
    rank_rows, read_json, save_json, suspicious_percentiles, topsis_scores,
)
from ours.small_utils import read_yaml


BASE_FEATURE_NAMES = (
    "late_conf_deficit", "all_conf_deficit", "first_conf_reach",
    "late_iou_deficit", "all_iou_deficit", "first_iou_reach",
)
CLASS_TRAJECTORY_FEATURE_NAMES = ("relative_class_margin", "alternative_class_persistence")
CLASS_MATCH_IOU = 0.5
MIN_PREDICTION_CONF = 0.25
STRONG_CLASS_MARGIN = 0.5
DEFAULT_GEOMETRY_WEIGHT = 1.0 # float:（0,1]
DEFAULT_FEATURE_DIMENSIONS = 8
CLASS_PROCESS_FEATURE_NAMES = ("persistent_class_margin", "alternative_class_persistence")
FEATURE_NAMES = BASE_FEATURE_NAMES + CLASS_PROCESS_FEATURE_NAMES + ("persistent_iou_deficit",)
CLASS_FEATURE_NAMES = BASE_FEATURE_NAMES[:3] + ("persistent_class_margin",)
GEOMETRY_FEATURE_NAMES = BASE_FEATURE_NAMES[3:] + ("persistent_iou_deficit",)


def get_branch_feature_names(feature_dimensions):
    if type(feature_dimensions) is not int or feature_dimensions not in (6, 8):
        raise ValueError("feature_dimensions 只能为 6 或 8")
    if feature_dimensions == 6:
        return BASE_FEATURE_NAMES[:3], BASE_FEATURE_NAMES[3:]
    return CLASS_FEATURE_NAMES, GEOMETRY_FEATURE_NAMES


def first_reach_fraction(values, threshold):
    """首次严格超过阈值的轮次 / 总轮数，始终未达到则为 1。"""
    return next((epoch for epoch, value in enumerate(values) if value > threshold), len(values)) / len(values)


def extract_base_features(metric, *, epochs, late_epochs, conf_threshold, iou_threshold):
    conf = np.asarray(metric["conf_list"], dtype=np.float64)
    iou = np.asarray(metric["iou_list"], dtype=np.float64)
    overlap = metric["has_overlap_list"]
    if conf.shape != (epochs,) or iou.shape != (epochs,) or len(overlap) != epochs:
        raise ValueError(f"每个标注必须包含 {epochs} 轮轨迹")
    if not 1 <= late_epochs <= epochs or not all(type(v) is bool for v in overlap):
        raise ValueError("后期窗口或重叠标记不合法")
    if not 0 <= conf_threshold <= 1 or not 0 <= iou_threshold <= 1:
        raise ValueError("首次达到阈值必须位于 [0,1]")
    if any(not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)) for values in (conf, iou)):
        raise ValueError("置信度和 IoU 必须是 [0,1] 内的有限值")
    return {
        "late_conf_deficit": 1.0 - float(conf[-late_epochs:].mean()),
        "all_conf_deficit": 1.0 - float(conf.mean()),
        "first_conf_reach": first_reach_fraction(conf, conf_threshold),
        "late_iou_deficit": 1.0 - float(iou[-late_epochs:].mean()),
        "all_iou_deficit": 1.0 - float(iou.mean()),
        "first_iou_reach": first_reach_fraction(iou, iou_threshold),
    }, not any(overlap)


def relative_class_margin(probs, category_id):
    """相对差抵消共同 objectness；不是 softmax 概率或错误概率。"""
    if (not isinstance(probs, list) or len(probs) < 2
            or type(category_id) is not int or not 0 <= category_id < len(probs)
            or any(not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1
                   for p in probs)):
        raise ValueError("完整类别得分或标注类别不合法")
    alternative = max((i for i in range(len(probs)) if i != category_id), key=probs.__getitem__)
    confidence = max(probs)
    margin = max(0.0, probs[alternative] - probs[category_id]) / max(confidence, 1e-12)
    return margin, alternative, confidence


def advance_run(current, previous, alternative, iou, margin, confidence):
    reliable = iou >= CLASS_MATCH_IOU and confidence >= MIN_PREDICTION_CONF
    if reliable and margin >= STRONG_CLASS_MARGIN:
        return (current + 1 if alternative == previous else 1), alternative
    return 0, -1


def collect_class_features(annotations, metrics, predictions_dir, epochs):
    """按现存预测 ID 回查，不重复执行 IoU 两两匹配；逐轮释放预测数据。"""
    predictions_dir = Path(predictions_dir)
    for epoch in range(epochs):
        path = predictions_dir / f"epoch_{epoch}_predicted_bboxs.json"
        if not path.is_file():
            raise FileNotFoundError(f"缺少完整类别预测文件：{path}")
    names = {image["id"]: image["file_name"] for image in annotations["images"]}
    ids = sorted(metrics, key=int)
    index = {aid: i for i, aid in enumerate(ids)}
    total_margin = np.zeros(len(ids))
    longest = np.zeros(len(ids), dtype=np.int32)
    current = np.zeros(len(ids), dtype=np.int32)
    previous = np.full(len(ids), -1, dtype=np.int32)
    by_image = defaultdict(list)
    for anno in annotations["annotations"]:
        aid, category = str(anno["id"]), anno["category_id"]
        if type(category) is not int or category < 0:
            raise ValueError(f"标注类别不合法：{aid}")
        row = metrics[aid]
        for key in ("selected_predicted_box_id_list", "iou_list", "conf_list", "has_overlap_list"):
            if len(row[key]) != epochs:
                raise ValueError(f"{aid} 的 {key} 必须包含 {epochs} 轮")
        by_image[names[anno["image_id"]]].append((index[aid], aid, category, row))
    for epoch in range(epochs):
        print(f"补充类别得分轨迹：epoch {epoch + 1}/{epochs}", flush=True)
        images = read_json(predictions_dir / f"epoch_{epoch}_predicted_bboxs.json")
        for name, rows in by_image.items():
            predictions = images.get(name, {}).get("predicted_bboxs", [])
            selected = {p["predicted_box_id"]: p for p in predictions}
            if len(selected) != len(predictions):
                raise ValueError(f"预测框 ID 重复：epoch {epoch}, {name}")
            for i, aid, category, row in rows:
                prediction_id = row["selected_predicted_box_id_list"][epoch]
                overlap, iou = row["has_overlap_list"][epoch], row["iou_list"][epoch]
                if (type(overlap) is not bool or overlap != (prediction_id is not None)
                        or not math.isfinite(iou) or not 0 <= iou <= 1):
                    raise ValueError(f"匹配轨迹不合法：{aid}, epoch {epoch}")
                if prediction_id is None:
                    # 当前这个aid在这个epoch下没有与任何一个预测框产生overlap
                    current[i], previous[i] = 0, -1
                    continue
                prediction = selected.get(prediction_id)
                if prediction is None:
                    raise ValueError(f"预测目录与轨迹不匹配：{aid}, epoch {epoch}, ID {prediction_id}")
                probs = prediction.get("probs")
                margin, alternative, confidence = relative_class_margin(probs, category)
                # 检查实验来源，避免静默混用其他实验的相同预测 ID。
                if abs(probs[category] - row["conf_list"][epoch]) > 1e-6:
                    raise ValueError(f"预测类别得分与轨迹不一致：{aid}, epoch {epoch}")
                if iou >= CLASS_MATCH_IOU and confidence >= MIN_PREDICTION_CONF:
                    total_margin[i] += margin
                current[i], previous[i] = advance_run(
                    current[i], previous[i], alternative, iou, margin, confidence,
                )
                longest[i] = max(longest[i], current[i])
        del images
    return {aid: dict(zip(CLASS_TRAJECTORY_FEATURE_NAMES, (
        float(total_margin[i] / epochs), float(longest[i] / epochs),
    ))) for i, aid in enumerate(ids)}



def fuse_branch_percentiles(class_percentiles, geometry_percentiles,
                            geometry_weight=DEFAULT_GEOMETRY_WEIGHT):
    """保留分支内特征结构，通过分支优先级控制同预算下的修复取舍。"""
    # validate_geometry_weight(geometry_weight)
    return np.maximum(class_percentiles, geometry_weight * np.asarray(geometry_percentiles))


def persistent_iou_deficit(metric, *, epochs, iou_threshold):
    """平均可观测几何分歧 × 最长连续显著几何分歧占比。

    调用前由原六特征提取器检查轨迹；无匹配是证据缺失，不计作持续冲突。
    """
    total_deficit = 0.0
    longest = current = 0
    for iou, observed in zip(metric["iou_list"], metric["has_overlap_list"]):
        if observed:
            total_deficit += 1.0 - iou
        if observed and iou <= iou_threshold:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return (total_deficit / epochs) * (longest / epochs)


def extract_features(metric, category_id, class_features, *, epochs, late_epochs, conf_threshold, iou_threshold):
    """保留原六特征，补充类别/几何持续冲突及类别连续支持辅助统计。"""
    features, never_overlapped = extract_base_features(
        metric, epochs=epochs, late_epochs=late_epochs, conf_threshold=conf_threshold, iou_threshold=iou_threshold,
    )
    if type(category_id) is not int or category_id < 0:
        raise ValueError("标注类别必须是非负整数")
    for name in CLASS_TRAJECTORY_FEATURE_NAMES:
        value = class_features[name]
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"类别过程特征必须位于 [0,1]：{name}")
        if never_overlapped and value != 0:
            raise ValueError("无匹配标注不能具有类别冲突证据")
    # 单纯的相对 margin 也会放大困难干净目标的类别混淆。
    # 需要同一个替代类别的连续强支持，才形成强的持续类别冲突证据。
    persistence = float(class_features["alternative_class_persistence"])
    features["persistent_class_margin"] = float(class_features["relative_class_margin"]) * persistence
    features["alternative_class_persistence"] = persistence
    features["persistent_iou_deficit"] = persistent_iou_deficit(metric, epochs=epochs, iou_threshold=iou_threshold)
    return features, never_overlapped


def build_results(annotations_path, metrics_path, predictions_dir=None, class_features=None,
                  geometry_weight=DEFAULT_GEOMETRY_WEIGHT,
                  feature_dimensions=DEFAULT_FEATURE_DIMENSIONS, *, epochs, late_epochs,
                  conf_threshold, iou_threshold):
    """只使用当前标注类别和预测轨迹，不使用 fault_type 或正确标签。"""
    # ("late_conf_deficit", "all_conf_deficit", "first_conf_reach", "persistent_class_margin")
    # ("late_iou_deficit", "all_iou_deficit", "first_iou_reach","persistent_iou_deficit")
    class_names, geometry_names = get_branch_feature_names(feature_dimensions) 
    annotation_data = read_json(annotations_path) # fault no miss coco anno
    annotations = annotation_data["annotations"]
    by_id = {annotation["id"]: annotation for annotation in annotations}
    ids = sorted(by_id)
    if not ids or len(ids) != len(annotations):
        raise ValueError("标注 ID 必须非空且唯一")
    metrics = read_json(metrics_path)
    if set(metrics) != {str(i) for i in ids}:
        raise ValueError("标注 ID 与过程度量 ID 不一致")
    if feature_dimensions == 8:
        if class_features is None:
            if predictions_dir is None:
                raise ValueError("八维模式需要提供 predictions_dir 或已计算的 class_features")
            class_features = collect_class_features(annotation_data, metrics, predictions_dir, epochs)
        if set(class_features) != set(metrics):
            raise ValueError("类别过程特征 ID 与过程度量 ID 不一致")
    features, missing_flags = {}, []
    for annotation_id in ids:
        if feature_dimensions == 6:
            # 原六维只使用既有 conf/IoU 轨迹，不读取额外类别预测文件。
            row, missing = extract_base_features(
                metrics[str(annotation_id)], epochs=epochs, late_epochs=late_epochs,
                conf_threshold=conf_threshold, iou_threshold=iou_threshold,
            )
        else:
            row, missing = extract_features(
                metrics[str(annotation_id)], by_id[annotation_id]["category_id"],
                class_features[str(annotation_id)], epochs=epochs, late_epochs=late_epochs,
                conf_threshold=conf_threshold, iou_threshold=iou_threshold,
            )
        features[str(annotation_id)] = row
        missing_flags.append(missing)
    no_overlap = np.asarray(missing_flags, dtype=bool)
    evidence = ~no_overlap
    class_scores = topsis_scores(np.asarray([
        [features[str(i)][name] for name in class_names] for i in ids
    ]))
    geometry_scores = topsis_scores(np.asarray([
        [features[str(i)][name] for name in geometry_names] for i in ids
    ]))
    class_percentiles = suspicious_percentiles(class_scores, evidence)
    geometry_percentiles = suspicious_percentiles(geometry_scores, evidence)
    scores = fuse_branch_percentiles(class_percentiles, geometry_percentiles, geometry_weight)
    scores[no_overlap] = 0.0
    ranking = rank_rows([
        {"anno_id": annotation_id, "topsis_score": float(scores[index]),
         "never_overlapped": bool(no_overlap[index])}
        for index, annotation_id in enumerate(ids)
    ], "anno_id")
    branches = {str(annotation_id): {
        "class_topsis_score": float(class_scores[index]),
        "geometry_topsis_score": float(geometry_scores[index]),
        "class_percentile": float(class_percentiles[index]),
        "geometry_percentile": float(geometry_percentiles[index]),
        "weighted_geometry_percentile": float(geometry_weight * geometry_percentiles[index]),
        "fused_score": float(scores[index]),
    } for index, annotation_id in enumerate(ids)}
    missing_ids = [i for i, missing in zip(ids, missing_flags) if missing]
    no_overlap_report = {
        "definition": "has_overlap_list is false in every epoch",
        "count": len(missing_ids), 
        "annotation_ids": missing_ids,
        "topsis_scores": {str(i): 0.0 for i in missing_ids},
        "note": "无重叠标注不参与百分位校准；合并时按原规则放在最前。",
    }
    return features, ranking, branches, no_overlap_report


def save_results(features, ranking, branches, no_overlap,
                 geometry_weight=DEFAULT_GEOMETRY_WEIGHT, feature_dimensions=DEFAULT_FEATURE_DIMENSIONS, *,
                 output_dir, epochs, late_epochs, conf_threshold, iou_threshold):
    """输出兼容 merge_rank、repair 以及流水线的内存对象传递。"""
    class_names, geometry_names = get_branch_feature_names(feature_dimensions)
    feature_names = BASE_FEATURE_NAMES if feature_dimensions == 6 else FEATURE_NAMES
    if any(set(row) != set(feature_names) for row in features.values()):
        raise ValueError("保存时的 feature_dimensions 与特征不一致，请与 build_results 使用相同维数")
    output_dir = Path(output_dir)
    # validate_geometry_weight(geometry_weight)
    for row in branches.values():
        expected = max(row["class_percentile"], geometry_weight * row["geometry_percentile"])
        if abs(row["fused_score"] - expected) > 1e-12:
            raise ValueError("保存时的 geometry_weight 与排名不一致，请与 build_results 使用同一权重")
    source = {
        "feature_names": feature_names,
        "feature_dimensions": feature_dimensions,
        "feature_set": "six" if feature_dimensions == 6 else "symmetric",
        "ranking_feature_names": class_names + geometry_names,
        "auxiliary_feature_names": [name for name in feature_names
                                    if name not in class_names + geometry_names],
        "class_feature_names": class_names,
        "geometry_feature_names": geometry_names,
        "branch_weights": {"class": [1 / len(class_names)] * len(class_names),
                           "geometry": [1 / len(geometry_names)] * len(geometry_names)},
        "method": f"dual_head_{'max' if geometry_weight == 1 else 'weighted_max'}_{len(class_names) + len(geometry_names)}features",
        "fusion": {
            "formula": "max(class_percentile, geometry_weight * geometry_percentile)",
            "class_weight": 1.0, "geometry_weight": geometry_weight,
        },
        "score_direction": "higher_is_more_suspicious",
        "score_range": [0.0, 1.0],
        "epochs": epochs, "late_epochs": late_epochs,
        "conf_threshold_strictly_greater_than": conf_threshold,
        "iou_threshold_strictly_greater_than": iou_threshold,
        "class_process_features": {
            "minimum_match_iou": CLASS_MATCH_IOU,
            "minimum_prediction_confidence": MIN_PREDICTION_CONF,
            "strong_relative_margin": STRONG_CLASS_MARGIN,
            "margin_formula": "mean(reliable * max(0, max_other_score - label_score) / max_score)",
            "persistence_formula": "longest consecutive reliable strong-margin run for the same alternative / epochs",
            "persistent_class_margin_formula": "mean_relative_margin * alternative_class_persistence",
            "fusion": "max(class_percentile, geometry_weight * geometry_percentile)",
        },
        "geometry_process_features": {
            "conflict_iou_at_most": iou_threshold,
            "persistent_iou_deficit_formula": "mean(observed * (1 - iou)) * longest_consecutive_observed_low_iou_run / epochs",
            "missing_observation_policy": "zero evidence and interrupt the conflict run",
        },
        "ranking": ranking,
    }
    if feature_dimensions == 6:
        source.pop("class_process_features")
        source.pop("geometry_process_features")
    for filename, value in (
        ("process_features.json", features), ("topsis_ranking.json", source),
        ("branch_scores.json", branches), ("never_overlapped.json", no_overlap),
    ):
        save_json(output_dir / filename, value)
    print(f"已保存 {len(ranking)} 个标注的 {feature_dimensions} 维双分支排名：{output_dir}")
    return source


if __name__ == "__main__":
    data_root = Path(read_yaml("config.yaml")["exp_data_dir"])
    dataset_name = "voc"
    model_name = "yolov7"
    fault_ratio = 0.1
    repeat_id = 1
    epochs = 50
    late_epochs = 10
    conf_threshold = 0.1 if dataset_name == "visdrone" else 0.25 # 首次到达使用
    iou_threshold = 0.45 # 首次到达使用
    geometry_weight = 1.0
    feature_dimensions = 8

    annotations_path = data_root / f"fault_inject/{fault_ratio}/{dataset_name}/coco_format/annotations_no_miss.json"
    predictions_dir = data_root / (
        f"collection_process_info/{dataset_name}/{model_name}/collected_predict_boxes/"
        f"inject_{fault_ratio}_repeat/repeat_{repeat_id}"
    )
    experiment_path = f"{dataset_name}/{model_name}/{fault_ratio}_repeat/repeat_{repeat_id}"
    metrics_path = data_root / "dual_branch/process_metrics" / experiment_path / "process_metrics.json"
    output_dir = data_root / "dual_branch/process_features" / experiment_path

    feature_settings = {
        "epochs": epochs,
        "late_epochs": late_epochs,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "geometry_weight": geometry_weight,
        "feature_dimensions": feature_dimensions,
    }
    results = build_results(annotations_path, metrics_path, predictions_dir=predictions_dir, **feature_settings)
    save_results(*results, output_dir=output_dir, **feature_settings)
