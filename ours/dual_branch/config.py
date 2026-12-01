"""统一实验配置：切换实验时修改这里，五个流程脚本共用。"""

from pathlib import Path

from ours.small_utils import read_yaml

DATA_ROOT = Path(read_yaml("config.yaml")["exp_data_dir"])
DATASETNAME = "voc"    # voc | kitti | visdrone
MODEL_NAME = "yolov7"  # yolov7 | rtdetr | frcnn | fcos
FAULT_RATIO = 0.1
REPEAT_ID = 1

EPOCHS = 50
LATE_EPOCHS = 10

if DATASETNAME == "visdrone":
    CONF_THRESHOLD = 0.1
else:
    CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

# 图片分支保持原有规则，不增加类别冲突特征。
MIN_CANDIDATE_CONF = 0.25
MAX_ANNO_IOU = 0.2 # 这个预测框与GTbox的IOU阈值不能超过0.2
MAX_ANNO_COVERAGE = 0.5
DUPLICATE_IOU = 0.97
TRACK_IOU = 0.5
# IMAGE_PERCENTILE_SCALE = 0.1 if (DATASETNAME, MODEL_NAME) == ("visdrone", "yolov7") else 1.0
if DATASETNAME == "visdrone":
    IMAGE_PERCENTILE_SCALE = 0.1
else:
    IMAGE_PERCENTILE_SCALE = 1.0

ANNOTATIONS_PATH = DATA_ROOT / f"fault_inject/{FAULT_RATIO}/{DATASETNAME}/coco_format/annotations_no_miss.json"


# 统一使用不带实验编号的 repeat 目录。
PREDICTIONS_DIR = DATA_ROOT / (
    f"collection_process_info/{DATASETNAME}/{MODEL_NAME}/collected_predict_boxes/"
    f"inject_{FAULT_RATIO}_repeat/repeat_{REPEAT_ID}"
)

# 所有新结果放入独立目录，避免覆盖原流程数据。
# EXPERIMENT_PATH = f"{DATASETNAME}/{MODEL_NAME}/{FAULT_RATIO}_repeat/repeat_{REPEAT_ID}_{EXPID}"
EXPERIMENT_PATH = f"{DATASETNAME}/{MODEL_NAME}/{FAULT_RATIO}_repeat/repeat_{REPEAT_ID}"
METRICS_DIR = DATA_ROOT / "dual_branch/process_metrics" / EXPERIMENT_PATH
FEATURES_DIR = DATA_ROOT / "dual_branch/process_features" / EXPERIMENT_PATH
