'''
讨论下ours,在3个数据集上不同模型上的overlap情况
'''
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from utils.common import read_json,read_yaml

def get_miss_anno():
    annotation_withmiss_json = read_json(annotation_withmiss_json_path)
    images = annotation_withmiss_json["images"]
    imgId2imgname = {image["id"]:image["file_name"] for image in images}    
    annos = annotation_withmiss_json["annotations"]
    missannoid2info = {}
    for anno in annos:
        if int(anno["fault_type"]) != 4:
            continue
        imgname = imgId2imgname[anno["image_id"]]
        annoid = int(anno["id"])
        missannoid2info[annoid] = {
            "imgname":imgname,
            "anno":anno
        }
    return missannoid2info
        

def box_iou(box_a, box_b):
    """输入均为 xyxy；无交集或退化框返回 0。"""
    width = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    height = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    intersection = width * height
    if not intersection:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return intersection / (area_a + area_b - intersection)

def main(*, per_image=False):
    miss_process_metric_json = read_json(miss_process_metric_json_path)
    missannoid2info = get_miss_anno()
    missed_boxes_by_image = {}
    for info in missannoid2info.values():
        x, y, width, height = info["anno"]["bbox"]
        missed_boxes_by_image.setdefault(info["imgname"], []).append([x, y, x + width, y + height])

    matched_anno_count = 0
    for imgname, missed_boxes in missed_boxes_by_image.items():
        recent_boxes = [
            bbox
            for track in miss_process_metric_json["images"][imgname]["tracks"]
            for bbox in track["bbox_list"][-5:]
            if bbox is not None
        ]
        image_matched_count = sum(
            any(box_iou(missed_box, bbox) >= iou_threshold for bbox in recent_boxes)
            for missed_box in missed_boxes
        )
        matched_anno_count += image_matched_count
        if per_image:
            image_recall = image_matched_count / len(missed_boxes)
            print(f"image:{imgname},iou_threshold:{iou_threshold},"
                  f"recalled_missfaults:{image_matched_count}/{len(missed_boxes)},"
                  f"recall:{image_recall:.3f}")

    recall = round(matched_anno_count / len(missannoid2info), 3) if missannoid2info else 0.0
    print(f"iou_threshold:{iou_threshold},recall:{recall}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-image", action="store_true", help="输出每张含漏标图片的召回率")
    args = parser.parse_args()

    config = read_yaml("config.yaml")
    root_dir = Path(config["exp_data_dir"])

    dataset_name = "visdrone" # voc|kitti|visdrone
    model_name = "yolov7"
    fault_ratio = 0.1
    repeat_id = 1
    
    annotation_withmiss_json_path = root_dir/f"fault_inject/{fault_ratio}/{dataset_name}/coco_format/annotations_with_miss.json"
    miss_process_metric_json_path = root_dir/"dual_branch"/"process_metrics"/dataset_name/model_name/f"{fault_ratio}_repeat"/f"repeat_{repeat_id}"/"miss_process_metrics.json"

    print(f"数据集:{dataset_name}")
    for iou_threshold in [0.5,0.6,0.7,0.8,0.9]:
        main(per_image=args.per_image)
