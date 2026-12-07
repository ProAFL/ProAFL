import os
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import ToTensor

from datasets import CocoDetectionDataset
from engine import evaluate, train_one_epoch
from small_utils import timestamp_to_hms
from cutom_module.small_utils import read_yaml




def get_transform(train=False):
    t = [ToTensor()]
    if train:
        t.insert(0, transforms.ColorJitter(
            brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1
        ))
    return transforms.Compose(t)


def get_train_and_val_dataset():
    train_dataset = CocoDetectionDataset(
        image_dir=str(train_imgs_dir),
        annotation_path=str(trainset_anno_json_path),
        transforms=get_transform(train=True)
    )
    val_dataset = CocoDetectionDataset(
        image_dir=str(val_imgs_dir),
        annotation_path=str(valset_anno_json_path),
        transforms=get_transform(train=False)
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("Training and validation datasets must both contain annotated images.")
    train_categories = train_dataset.coco.getCatIds()
    if set(train_categories) != set(val_dataset.coco.getCatIds()):
        raise ValueError("Training and validation category IDs must match.")
    # CocoDetectionDataset 使用 category_id + 1，checkpoint 也沿用该映射。
    if sorted(train_categories) != list(range(len(train_categories))):
        raise ValueError("Expected contiguous category IDs starting at 0.")
    return train_dataset, val_dataset


def build_model(nc):
    # 所有权重均从起点 checkpoint 加载，无需下载预训练权重。
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, nc)
    return model


def model_load_weight(model, model_weight_path):
    state_dict = torch.load(model_weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    return model


def worker_init_fn(worker_id, seed):
    worker_seed = (seed + worker_id) % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def collate_fn(batch):
    '''
    batch = [
        (image1, target1),
        (image2, target2),
    ]

    整理后得到：

    images = (image1, image2)
    targets = (target1, target2)

    这样就保留了每张图片各自的标注，不要求它们具有相同数量的边界框。

    '''
    return tuple(zip(*batch))

def train():
    start_time = time.time() # 启动时间
    # 设置SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device(f"cuda:{gpu_id}")

    train_dataset, val_dataset = get_train_and_val_dataset()
    num_classes = len(train_dataset.coco.getCatIds()) + 1 # 0号被预留给了bgclass,所以对于frcnn模型来说模型分类数量就是实际业务分类数量+1
    # 构建模型与加载checkpoint
    model = model_load_weight(build_model(num_classes), weight_path)
    # 模型放到gpu上
    model.to(device)
    
    print(f"Retrain checkpoint: {weight_path}")
    print(f"Device: {device}, epochs: {epochs}, batch size: {batch_size}")

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True, # 将读取的数据放入锁页内存，通常有利于 CPU 到 GPU 的数据传输
        collate_fn=collate_fn, # 指定如何把多个样本整理成一个 batch。目标检测中，不同图片的框数量不同，需要专门的batch整理函数。
        worker_init_fn=partial(worker_init_fn, seed=seed)
    )
    generator = torch.Generator().manual_seed(seed) # torch随机数生成器用于打乱训练集的
    # 训练集加载器（随机打乱）
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=generator, **loader_kwargs
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    # 参数优化器
    optimizer = torch.optim.SGD(
        model.parameters(), lr=init_lr, momentum=0.9, weight_decay=0.0005
    )
    # 学习率调节器
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(epochs * 0.6), int(epochs * 0.8)], gamma=0.1
    )

    best_map50 = float("-inf")
    best_epoch = None
    for epoch in range(epochs):
        print(f"\nRetrain epoch {epoch + 1}/{epochs}")
        train_one_epoch(model, optimizer, train_loader, device, epoch, print_freq=25) # 不开启混合精度(没有传入 scaler),print_freq=25表示每过25个batch就会打印。
        lr_scheduler.step()
        # evaluate 会把数据集 target 转成 COCO 格式，保留 category_id + 1 的映射。
        coco_evaluator = evaluate(model, val_loader, device=device)
        map50 = float(coco_evaluator.coco_eval["bbox"].stats[1])
        if not np.isfinite(map50) or map50 < 0:
            raise RuntimeError(f"Invalid validation mAP@0.5: {map50}")
        print(f"Validation mAP@0.5: {map50:.6f}")
        if map50 > best_map50:
            # 使用固定文件名覆盖，仅保留本次实验验证集上最好的权重。
            torch.save(model.state_dict(), best_weight_path)
            best_map50 = map50
            best_epoch = epoch + 1
            print(f"Best model saved to: {best_weight_path}")

    print(f"Best epoch: {best_epoch}, mAP@0.5: {best_map50:.6f}")
    print(f"Best model: {best_weight_path}")
    print(f"Elapsed time: {timestamp_to_hms(time.time() - start_time)}")

def  get_repair_dir():
    if method_name in ["ours", "objectlab", "deepgini", "entropy", "margin", "loss"]:
                    repair_dir = (
            root_dir / "repair" / method_name / dataset_name / "frcnn"
            / f"{fault_ratio}_repeat" / f"repeat_{repeat_id}"
        )
    elif method_name == "datactive":
        # 按 prompt.txt 的要求，datactive 使用 repair/datactive 下不含 frcnn 的目录。
        repair_dir = (
            root_dir / "repair" / method_name / dataset_name
            / f"{fault_ratio}_repeat" / f"repeat_{repeat_id}"
        )
    else:
        raise ValueError(f"Unsupported method: {method_name}")
    return repair_dir

if __name__ == "__main__":
    print("PID:", os.getpid())
    config = read_yaml("config.yaml")
    root_dir = Path(config["exp_data_dir"])
    gpu_id = 1
    fault_ratio = 0.1
    epoch_id = 49
    epochs = 25
    init_lr = 5e-3
    batch_size = 16 # 4@210
    num_workers = 4 # 2@210
    seed = 42

    dataset_name_list = ["voc","kitti","visdrone"]
    method_name_list = ["ours","datactive","objectlab","deepgini","entropy","margin","loss"]
    repeat_ids = list(range(2,11))
    
    for dataset_name in dataset_name_list:
        train_imgs_dir = root_dir / "datasets" / f"{dataset_name}-coco" / "train"
        val_imgs_dir = train_imgs_dir # train和val的图像文件其实在一个目录里面
        for method_name in method_name_list:
            output_dir = root_dir / "retrained_models" / method_name / dataset_name / "frcnn"
            output_dir.mkdir(parents=True, exist_ok=True) # `parents=True` ：递归创建路径中所有不存在的中间目录
            for repeat_id in repeat_ids:
                weight_path = (
                    root_dir / "models" / dataset_name / "frcnn" / "fault_train"
                    / str(fault_ratio) / f"repeat_{repeat_id}" / f"epoch_{epoch_id}.pth"
                )
                repair_dir = get_repair_dir()
                trainset_anno_json_path = repair_dir / "annotations_train.json"
                valset_anno_json_path = repair_dir / "annotations_val.json"
                # 不同故障率和重复实验分别保留一个最佳权重，避免互相覆盖。
                best_weight_path = output_dir / f"best_{fault_ratio}_repeat_{repeat_id}.pth"
                train()
