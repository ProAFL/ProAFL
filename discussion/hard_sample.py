import matplotlib.pyplot as plt
import json
from pathlib import Path
from utils.common import read_yaml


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



def main():
    ranked_items = get_rankitem()
    cut_off = 0.4
    top_items = ranked_items[:len(ranked_items)*cut_off]
    fault_group = group_fault(annotation_withmiss_json_path)
    fault_set = fault_group["all_fault"]

    {
        "fp":{"anno":[],"img":[]},
        "tp":{"anno":[],"img":[]}
    }



    
    


if __name__ == "__main__":
    config = read_yaml("config.yaml")
    root_dir = Path(config["exp_data_dir"])

    dataset_name = "voc" # voc|kitti|visdrone
    model_name = "yolov7"
    fault_ratio = 0.1
    repeat_id = 1
    rank_json_path = root_dir/"dual_branch"/"process_features"/dataset_name/model_name/f"{fault_ratio}_repeat"/f"repeat_{repeat_id}"/"merged_rank.json"
    annotation_withmiss_json_path = root_dir/f"fault_inject/{fault_ratio}/{dataset_name}/coco_format/annotations_with_miss.json"
    main()