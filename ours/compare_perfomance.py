
from utils.common import read_yaml
from pathlib import Path
from ours.small_utils import read_json
from wtl import calcu_wtl





def main():
    def get_modelrelated_data(_dict:dict):
        _data = {}
        for dataset_name in dataset_name_list:
            _data[dataset_name] = {}
            for model_name in model_name_list:
                _data[dataset_name][model_name] = {}
                for indicator_name in indicator_name_list:
                    _data[dataset_name][model_name][indicator_name] = []
                    for repeat_id in repeat_ids:
                        value = _dict[dataset_name][model_name][str(repeat_id)][indicator_name]
                        _data[dataset_name][model_name][indicator_name].append(value)
        return _data

    def get_modelunrelated_data(_dict:dict):
        _data = {}
        for dataset_name in dataset_name_list:
            _data[dataset_name] = {}
            for indicator_name in indicator_name_list:
                _data[dataset_name][indicator_name] = []
                for repeat_id in repeat_ids:
                    value = _dict[dataset_name][str(repeat_id)][indicator_name]
                    _data[dataset_name][indicator_name].append(value)
        return _data
    
    def ours_vs_datactive(ours_data,datactive_data):
        for dataset_name in dataset_name_list:
            for model_name in model_name_list:
                for indicator_name in indicator_name_list:
                    ours_values = ours_data[dataset_name][model_name][indicator_name]
                    datactive_values = datactive_data[dataset_name][indicator_name]
                    sign = indicator_sign[indicator_name]
                    wtl_res = calcu_wtl(ours_values, datactive_values,sign)
                    print(f"{dataset_name}|{model_name}|{indicator_name}|{wtl_res}")

    def ours_vs_others(ours_data,other_data):
        for dataset_name in dataset_name_list:
            for model_name in model_name_list:
                for indicator_name in indicator_name_list:
                    ours_values = ours_data[dataset_name][model_name][indicator_name]
                    other_values = other_data[dataset_name][model_name][indicator_name]
                    sign = indicator_sign[indicator_name]
                    wtl_res = calcu_wtl(ours_values, other_values,sign)
                    print(f"{dataset_name}|{model_name}|{indicator_name}|{wtl_res}")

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
    others_indicator_dict = read_json(others_indicator_json_path)

    
    datactive_data = get_modelunrelated_data(datacive_indicator_dict)
    ours_data = get_modelrelated_data(ours_indicator_dict)
    objectlab_data = get_modelrelated_data(others_indicator_dict["objectlab"])
    deepgini_data = get_modelrelated_data(others_indicator_dict["deepgini"])
    entropy_data = get_modelrelated_data(others_indicator_dict["entropy"])
    margin_data = get_modelrelated_data(others_indicator_dict["margin"])
    loss_data = get_modelrelated_data(others_indicator_dict["loss"])

    print("===Ours vs datactive===")
    ours_vs_datactive(ours_data,datactive_data)

    print("===Ours vs objectlab===")
    ours_vs_others(ours_data,objectlab_data)

    print("===Ours vs deepgini===")
    ours_vs_others(ours_data,deepgini_data)

    print("===Ours vs entropy===")
    ours_vs_others(ours_data,entropy_data)

    print("===Ours vs margin===")
    ours_vs_others(ours_data,margin_data)
    
    print("===Ours vs loss===")
    ours_vs_others(ours_data,loss_data)

    
if __name__ == "__main__":
    config = read_yaml("config.yaml")
    data_root = Path(config["exp_data_dir"])
    dataset_name_list = ["voc","kitti","visdrone"]
    model_name_list = ["yolov7","rtdetr","frcnn"]
    repeat_ids = list(range(1,11))
    ours_indicator_json_path =  data_root / "indicator_res" / "ours.json"
    datacive_indicator_json_path =  data_root / "indicator_res" / "datactive.json"
    others_indicator_json_path = data_root / "indicator_res" / "others.json"
    main()