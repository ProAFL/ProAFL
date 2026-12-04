
from utils.common import read_yaml
from pathlib import Path
from ours.small_utils import read_json
from wtl import calcu_wtl


def main():
    indicator_name_list = ["APFD","FNR","FPR","Top1","Exam"]
    indicator_sign = {
        "APFD":1, # 正向指标
        "FNR":-1, # 负向指标
        "FPR":-1,
        "Top1":1,
        "Exam":-1
    }
    ours_indicator_dict = read_json(ours_indicator_json_path)
    datacive_indicator_dict = read_json(datacive_indicator_json_path)
    datactive_data = {}
    for dataset_name in dataset_name_list:
        datactive_data[dataset_name] = {}
        for indicator_name in indicator_name_list:
            datactive_data[dataset_name][indicator_name] = []
            for repeat_id in repeat_ids:
                value = datacive_indicator_dict[dataset_name][str(repeat_id)][indicator_name]
                datactive_data[dataset_name][indicator_name].append(value)
    ours_data = {}
    for dataset_name in dataset_name_list:
        ours_data[dataset_name] = {}
        for model_name in model_name_list:
            ours_data[dataset_name][model_name] = {}
            for indicator_name in indicator_name_list:
                ours_data[dataset_name][model_name][indicator_name] = []
                for repeat_id in repeat_ids:
                    value = ours_indicator_dict[dataset_name][model_name][str(repeat_id)][indicator_name]
                    ours_data[dataset_name][model_name][indicator_name].append(value)
    
    for dataset_name in dataset_name_list:
        for model_name in model_name_list:
            for indicator_name in indicator_name_list:
                ours_values = ours_data[dataset_name][model_name][indicator_name]
                datactive_values = datactive_data[dataset_name][indicator_name]
                sign = indicator_sign[indicator_name]
                wtl_res = calcu_wtl(ours_values, datactive_values,sign)
                print(f"{dataset_name}|{model_name}|{indicator_name}|{wtl_res}")

    pass

if __name__ == "__main__":
    config = read_yaml("config.yaml")
    data_root = Path(config["exp_data_dir"])
    dataset_name_list = ["voc","kitti","visdrone"]
    model_name_list = ["yolov7","rtdetr","frcnn"]
    repeat_ids = list(range(1,11))
    ours_indicator_json_path =  data_root / "indicator_res" / "ours.json"
    datacive_indicator_json_path =  data_root / "indicator_res" / "datactive.json"
    main()