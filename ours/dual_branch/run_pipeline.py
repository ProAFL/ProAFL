"""统一流水线：可选原六维或对称八维，直接复用各模块底层函数。"""

import gc
import time
import sys
from pathlib import Path

from ours.dual_branch import (
    process_metrics, process_metrics_img,
    process_feature, process_feature_img, merge_rank,
)
from ours.dual_branch.common import read_json, save_json
from ours.small_utils import read_yaml


def get_cost_time(cost_timetamp)->str:
    hours = int(cost_timetamp // 3600)                   
    minutes = int((cost_timetamp % 3600) // 60)                     
    seconds = cost_timetamp % 60                               
    return f"{hours:02d}h:{minutes:02d}m:{seconds:02.0f}s"

def main(dataset_name, model_name, repeat_id, fault_ratio):
    process_feature.get_branch_feature_names(feature_dimensions)

    annotations_path = data_root / f"fault_inject/{fault_ratio}/{dataset_name}/coco_format/annotations_no_miss.json"
    predictions_dir = data_root / (
        f"collection_process_info/{dataset_name}/{model_name}/collected_predict_boxes/"
        f"inject_{fault_ratio}_repeat/repeat_{repeat_id}"
    )
    experiment_path = f"{dataset_name}/{model_name}/{fault_ratio}_repeat/repeat_{repeat_id}"
    metrics_dir = data_root / "dual_branch/process_metrics" / experiment_path
    features_dir = data_root / "dual_branch/process_features" / experiment_path
    anno_metrics_path = metrics_dir / "process_metrics.json"
    image_metrics_path = metrics_dir / "miss_process_metrics.json"
    merged_rank_path = features_dir / "merged_rank.json"
    feature_settings = {
        "epochs": epochs,
        "late_epochs": late_epochs,
        "conf_threshold": conf_thresholds.get(dataset_name, default_conf_threshold),
        "iou_threshold": iou_threshold,
        "geometry_weight": geometry_weight,
        "feature_dimensions": feature_dimensions,
    }

    print(f"\n实验：{experiment_path}", flush=True)
    if reuse_metrics:
        for path in (anno_metrics_path, image_metrics_path):
            if not path.is_file():
                raise FileNotFoundError(f"无法复用过程度量，文件不存在：{path}")
        print("\n[1/5, 2/5] 复用已有标注和图片过程度量", flush=True)
    else:
        # 保存后释放大对象，避免两种轨迹同时驻留内存。
        print("\n[1/5] 收集标注过程度量", flush=True)
        metrics = process_metrics.collect_process_metrics(annotations_path, predictions_dir, epochs)
        save_json(anno_metrics_path, metrics)
        del metrics
        gc.collect()

        print("\n[2/5] 收集图片过程度量", flush=True)
        metrics = process_metrics_img.collect_metrics(annotations_path, predictions_dir, epochs, settings=image_metric_settings)
        save_json(image_metrics_path, metrics)
        del metrics
        gc.collect()

    # 3. 根据配置选择原六维或扩展八维；保存函数返回合并需要的数据。
    print(f"\n[3/5] 标注 {feature_dimensions} 维特征与双分支排序", flush=True)
    features, ranking, branches, no_overlap = process_feature.build_results(
        annotations_path, anno_metrics_path, predictions_dir=predictions_dir, **feature_settings,
    )
    anno_source = process_feature.save_results(
        features, ranking, branches, no_overlap, output_dir=features_dir, **feature_settings,
    )
    del features, ranking, branches, no_overlap
    gc.collect()

    # 4. 从图片轨迹提取六项特征，使用原图片 TOPSIS 规则排序。
    print("\n[4/5] 图片特征提取与排序", flush=True)
    metrics = read_json(image_metrics_path)
    if reuse_metrics and (metrics.get("epochs") != epochs or metrics.get("settings") != image_metric_settings):
        raise ValueError(f"图片过程度量的轮数或阈值与当前配置不一致，请重新收集：{image_metrics_path}")
    features, _ = process_feature_img.build_image_features(metrics, late_epochs)
    del metrics
    ranking, used_names = process_feature_img.build_ranking(features)
    image_source = process_feature_img.save_results(
        features, epochs, ranking, used_names, output_dir=features_dir, late_epochs=late_epochs,
    )
    del features, ranking, used_names
    gc.collect()

    # 5. 两个排名直接通过 Python 对象传给合并函数，无需再读取排名 JSON。
    print("\n[5/5] 合并标注与图片排名", flush=True)
    image_percentile_scale = image_percentile_scales.get(dataset_name, default_image_percentile_scale)
    result = merge_rank.build_merged_rank(
        anno_source, image_source, image_percentile_scale=image_percentile_scale,
    )
    save_json(merged_rank_path, result)
    print(f"流程完成，共 {result['counts']['total_items']} 个条目：{merged_rank_path}", flush=True)


if __name__ == "__main__":
    data_root = Path(read_yaml("config.yaml")["exp_data_dir"])
    feature_dimensions = 8  # 6：原版类别 3 维 + 几何 3 维；8：扩展类别 4 维 + 几何 4 维
    geometry_weight = 1.0  # 两分支等优先级；可填 [0,1]，减小后优先检查类别异常
    reuse_metrics = False  # 首次切换预测目录必须重新收集；同一来源采集完成后可改 True 复用
    epochs = 50
    late_epochs = 10

    default_conf_threshold = 0.25
    conf_thresholds = {"visdrone": 0.1}
    iou_threshold = 0.45
    default_image_percentile_scale = 1.0
    image_percentile_scales = {"visdrone": 0.1}
    image_metric_settings = {
        "min_candidate_conf": 0.25,
        "max_anno_iou_exclusive": 0.2,
        "max_anno_coverage_exclusive": 0.5,
        "duplicate_iou_inclusive": 0.97,
        "track_iou_inclusive": 0.5,
    }

    dataset_names = ["voc", "kitti", "visdrone"]
    model_names = ["yolov7", "rtdetr"] # ["yolov7", "rtdetr", "frcnn"]
    fault_ratio = 0.1
    repeat_ids = list(range(2, 11))

    completed = failed = 0
    for dataset_name in dataset_names:
        for model_name in model_names:
            model_start_time = time.time()
            for repeat_id in repeat_ids:
                try:
                    main(dataset_name=dataset_name, model_name=model_name, repeat_id=repeat_id,
                         fault_ratio=fault_ratio)
                except FileNotFoundError as excep:
                    print(f"{dataset_name}/{model_name}/repeat_{repeat_id} 缺少文件：{excep}", file=sys.stderr, flush=True)
                    failed += 1
                else:
                    completed += 1
            model_end_time = time.time()
            avg_cost_time = get_cost_time((model_end_time - model_start_time)/len(repeat_ids)) 
            print(f"{dataset_name}|{model_name}|重复次数{len(repeat_ids)}平均时间{avg_cost_time}")
    print(f"\n批量运行结束：成功 {completed} 组，缺少文件 {failed} 组", flush=True)
    if failed:
        raise SystemExit(1)
