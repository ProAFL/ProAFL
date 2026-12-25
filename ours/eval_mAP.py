from utils.common import read_yaml
from pathlib import Path
from ours.small_utils import read_json
from wtl import calcu_wtl
import numpy as np

def compare_wtl(map_data):
    for baseline_name in baseline_name_list:
        print(f"ours vs {baseline_name}")
        for dataset_name in dataset_name_list:
            ours_list = []
            for repeat_id in repeat_ids:
                ours_list.append(map_data[dataset_name]["ours"][str(repeat_id)])
            ours_mean = round(np.mean(ours_list),3)
            baseline_list = []
            for repeat_id in repeat_ids:
                baseline_list.append(map_data[dataset_name][baseline_name][str(repeat_id)])
            baseline_mean = round(np.mean(baseline_list),3)
            wtl = calcu_wtl(ours_list, baseline_list,1)
            print(f"{dataset_name}|ours_mean:{ours_mean}|{baseline_name}_mean:{baseline_mean}|wtl:{wtl}")
        
if __name__ == "__main__":
    config = read_yaml("config.yaml")
    data_root = Path(config["exp_data_dir"])
    dataset_name_list = ["voc","kitti","visdrone"]
    baseline_name_list = ["datactive","objectlab","deepgini","entropy","margin","loss"]
    repeat_ids = list(range(1,11))
    
    # map_data = read_json("yolov7_mAP.json")
    # map_data = read_json("frcnn_mAP.json")
    map_data = read_json("rtdetr_mAP.json")
    compare_wtl(map_data)