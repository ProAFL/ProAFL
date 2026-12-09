"""ObjectLab 标注排序；从仓库根目录运行 python -m baselines_new.objectLab。

使用 epoch 49 的预测框。
公式参考 objectlab.pdf 第 3–4 页算法 1–4；适配说明见 objectLab.md。
anno 使用定位、类别质量的几何平均；image 使用漏标质量，混合升序排列。
打分使用全部有效预测框，最终仅保存 anno ID 和图片名组成的列表。
"""

import math
import time
from pathlib import Path

import joblib
import numpy as np

from ours.dual_branch.common import read_json
from ours.dual_branch.process_metrics import load_annotations
from ours.small_utils import read_yaml


default_low_conf_threshold = 0.25

def box_matrices(annos, predictions, image_size, *, sim_alpha=0.1, sim_sigma=0.1):
    """返回 anno × prediction 的 IoU 和论文相似度矩阵；输入为像素 xyxy。"""
    width, height = image_size
    if not all(math.isfinite(value) and value > 0 for value in image_size):
        raise ValueError(f"图片宽高不合法：{image_size}")
    labels = np.asarray([box for _, _, box in annos], dtype=float).reshape(-1, 4)
    boxes = np.asarray([pred["bbox"] for pred in predictions], dtype=float).reshape(-1, 4)
    if not np.all(np.isfinite(labels)) or not np.all(np.isfinite(boxes)):
        raise ValueError("框坐标必须为有限数值")
    if np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError("预测框宽高必须大于 0")
    overlap = np.maximum(0.0, np.minimum(labels[:, None, 2:], boxes[None, :, 2:])
                         - np.maximum(labels[:, None, :2], boxes[None, :, :2]))
    intersection = np.prod(overlap, axis=2)
    label_area = np.prod(labels[:, 2:] - labels[:, :2], axis=1)
    pred_area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    union = label_area[:, None] + pred_area[None, :] - intersection
    ious = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    scale = np.asarray([width, height, width, height], dtype=float)
    distance = np.linalg.norm((labels[:, None, :] - boxes[None, :, :]) / scale, axis=2)
    similarities = sim_alpha * np.exp(-distance / sim_sigma) + (1.0 - sim_alpha) * ious
    return ious, np.clip(similarities, 0.0, 1.0)


def objectlab_score(category, predictions, ious, similarities, *, high_conf_threshold=0.5):
    """论文算法 2、3；anno 几何平均是本任务适配，越小越可疑。"""
    same_class = np.asarray([pred["predicted_cls"] == category for pred in predictions], dtype=bool)
    high_conf = np.asarray([pred["conf"] > high_conf_threshold for pred in predictions], dtype=bool)
    location_candidates = similarities[same_class & (ious > 0)]
    swap_candidates = similarities[~same_class & high_conf]
    badloc_score = float(location_candidates.max()) if location_candidates.size else 1.0
    # 0.95 是预测置信度阈值，不是 IoU 阈值。
    badcls_score = 1.0 - float(swap_candidates.max()) if swap_candidates.size else 1.0
    return math.sqrt(badloc_score * badcls_score)


def softmin(scores):
    """论文第 3 页：<q, softmax(1-q)>；无证据时质量为 1。"""
    scores = np.asarray(scores, dtype=float)
    if not scores.size:
        return 1.0
    logits = 1.0 - scores
    exp_logits = np.exp(logits - logits.max())
    weights = exp_logits / exp_logits.sum()
    return float(np.sum(weights * scores))


def image_miss_score(annos, predictions, ious, similarities, min_similarity, *, high_conf_threshold=0.5):
    """算法 4 加作者实现的重叠保护：仅检查与任意标注均不重叠的预测。

    有同类标注时取最大同类 sim；否则取 sim* * (1-conf)。
    零 IoU 仍有距离核相似度，不再导致分数恒为零。
    """
    categories = np.asarray([category for _, category, _ in annos])
    scores = []
    for index, prediction in enumerate(predictions):
        if prediction["conf"] <= high_conf_threshold or np.any(ious[:, index] > 0):
            continue
        same_class = similarities[categories == prediction["predicted_cls"], index]
        quality = (float(same_class.max()) if same_class.size
                   else min_similarity * (1.0 - prediction["conf"]))
        scores.append(quality)
    return softmin(scores)


def build_ranking(annotation_path, prediction_path, *, low_conf_threshold=default_low_conf_threshold, high_conf_threshold=0.5,
                  sim_alpha=0.1, sim_sigma=0.1):
    """按质量分混合升序排序，直接返回 anno ID 和图片名列表。"""
    if not 0 <= low_conf_threshold <= high_conf_threshold <= 1:
        raise ValueError("阈值须满足 0 <= low <= high <= 1")
    if not 0 <= sim_alpha <= 1 or not math.isfinite(sim_sigma) or sim_sigma <= 0:
        raise ValueError("相似度参数须满足 0 <= alpha <= 1、sigma > 0")
    annotations = read_json(annotation_path)
    by_image, _ = load_annotations(annotation_path)
    # load_annotations 内部使用字符串 ID；输出恢复 COCO 原始 ID 类型。
    original_ids = {str(anno["id"]): anno["id"] for anno in annotations["annotations"]}
    raw_predictions = read_json(prediction_path)
    image_info = {image["file_name"]: image for image in annotations["images"]}
    # 旧版依次插入每张图的标注、图片；稳定排序保持同分条目的插入顺序。
    # 额外覆盖 COCO images 中没有剩余标注的图片，避免遗漏漏标检查条目。
    image_names = list(by_image) + [
        image["file_name"] for image in annotations["images"]
        if image["file_name"] not in by_image
    ]
    predictions_by_image = {}
    for name in image_names:
        predictions = raw_predictions.get(name, {}).get("predicted_bboxs", [])
        if not isinstance(predictions, list):
            raise ValueError(f"预测框列表不合法：{name}")
        for prediction in predictions:
            conf = prediction["conf"]
            if (isinstance(conf, bool) or not isinstance(conf, (int, float))
                    or not math.isfinite(conf) or not 0 <= conf <= 1):
                raise ValueError(f"预测置信度不合法：{name}")
        predictions_by_image[name] = [pred for pred in predictions if pred["conf"] > low_conf_threshold]

    # 论文 sim*：整个数据集中同图 anno/prediction 配对的最小相似度。
    # 两遍计算，避免在内存中保留全部配对矩阵。
    min_similarity = 1.0
    for name in image_names:
        info = image_info[name]
        _, similarities = box_matrices(by_image.get(name, []), predictions_by_image[name],
                                       (info["width"], info["height"]), sim_alpha=sim_alpha, sim_sigma=sim_sigma)
        if similarities.size:
            min_similarity = min(min_similarity, float(similarities.min()))
    min_similarity = max(min_similarity, np.finfo(float).tiny)

    rows = []
    for name in image_names:
        annos = by_image.get(name, [])
        predictions = predictions_by_image[name]
        info = image_info[name]
        ious, similarities = box_matrices(
            annos, predictions, (info["width"], info["height"]), sim_alpha=sim_alpha, sim_sigma=sim_sigma,
        )
        for index, (annotation_id, category, _) in enumerate(annos):
            score = objectlab_score(
                category, predictions, ious[index], similarities[index], high_conf_threshold=high_conf_threshold,
            )
            rows.append((original_ids[annotation_id], score))
        score = image_miss_score(
            annos, predictions, ious, similarities, min_similarity, high_conf_threshold=high_conf_threshold,
        )
        rows.append((name, score))

    # 仅按分数排序，同分保持原插入顺序。
    return [item for item, _ in sorted(rows, key=lambda row: row[1])]


def get_cost_time(cost_timetamp)->str:
    hours = int(cost_timetamp // 3600)                   
    minutes = int((cost_timetamp % 3600) // 60)                     
    seconds = cost_timetamp % 60                               
    return f"{hours:02d}:{minutes:02d}:{seconds:02.0f}"


def main():
    rank = build_ranking(
        annotations_path, predictions_path, low_conf_threshold=low_conf_threshold,
        high_conf_threshold=high_conf_threshold, sim_alpha=sim_alpha, sim_sigma=sim_sigma,
    )
    # output_path.parent.mkdir(parents=True, exist_ok=True)
    # joblib.dump(rank, output_path)
    # print(f"预测文件：{predictions_path}")
    # print(f"已保存 {len(rank)} 个排名条目：{output_path}")



if __name__ == "__main__":
    # 切换实验时修改这里；路径随这些配置自动生成，也可以直接修改下方路径。
    data_root = Path(read_yaml("config.yaml")["exp_data_dir"])
    fault_ratio = 0.1
    epoch = 49
    low_conf_threshold = default_low_conf_threshold  # 有效预测须 conf > 0.25
    high_conf_threshold = 0.5  # 类别、漏标证据须 conf > 0.5
    sim_alpha = 0.1  # sim = alpha * kernel + (1-alpha) * IoU
    sim_sigma = 0.1  # kernel = exp(-归一化 xyxy 欧氏距离 / sigma)
    dataset_name_list = ["voc","kitti", "visdrone"]
    model_name_list = ["yolov7","rtdetr","frcnn"]
    repeat_ids = list(range(2,11))
    for dataset_name in dataset_name_list:
        annotations_path = data_root / (
                    f"fault_inject/{fault_ratio}/{dataset_name}/coco_format/annotations_no_miss.json"
                )
        for model_name in model_name_list:
            model_start_time =  time.time()
            for repeat_id in repeat_ids:
                predictions_dir = data_root / (
                    f"collection_process_info/{dataset_name}/{model_name}/collected_predict_boxes/"
                    f"inject_{fault_ratio}_repeat/repeat_{repeat_id}"
                )
                predictions_path = predictions_dir / f"epoch_{epoch}_predicted_bboxs.json"
                output_path = data_root / (
                    f"rank/objectlab/{dataset_name}/{model_name}/"
                    f"{fault_ratio}/repeat_{repeat_id}/rank.joblib"
                )
                main()
                print(f"{dataset_name}|{model_name}|{repeat_id}|完成")
            avg_cost_time = get_cost_time((time.time() - model_start_time)/len(repeat_ids))
            print(f"{dataset_name}|{model_name}|{len(repeat_ids)}次重复实验，每次平均耗时{avg_cost_time}")
