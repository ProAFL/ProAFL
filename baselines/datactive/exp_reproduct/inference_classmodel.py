import os
import json
import time
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from inference_disassemble_dataset import Inference_classificationDataSet
from custom_module.small_utils import read_yaml,get_cost_time


def build_dataset(mask_type):
    data_transform = transforms.Compose(
        [transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        ]
    )
    dataset = Inference_classificationDataSet(
        img_root, 
        annotation_path,
        mask_type = mask_type,
        transforms=data_transform)
    return dataset

def build_model():
                
    modelState = torch.load(trained_model_path, map_location="cpu")
    model = torchvision.models.resnet50()
    model.fc = torch.nn.Linear(2048, class_num)
    model.load_state_dict(modelState["model"])
    return model

def infer():
    dataset = build_dataset(mask_type)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)
    model = build_model()
    model.eval()
    device = torch.device(f"cuda:{gpu_id}")
    model.to(device)
    loss_func = torch.nn.CrossEntropyLoss(reduction="none")
    results = []
    with torch.no_grad():
        for i, data in enumerate(dataloader):
            images, targets = data
            logits = model(images.to(device))
                             
            labels = targets['category_id'].to(device)
            losses = loss_func(logits, labels)
            outputs = torch.nn.functional.softmax(logits, dim=1)
                                 
            _, predicted = torch.max(outputs.data, 1)                     
                          
            print("\rInference: {}/{}".format(i + 1, len(dataloader)), end="")
                                                               
            for j in range(len(predicted)):
                content_dic = {
                    "image_name": targets["image_name"][j],
                    "anno_id":targets["anno_id"][j].item(),
                    "full_scores": outputs[j].cpu().numpy().tolist(),                       
                    "pred_category_id":predicted[j].item(),
                    "gt_category_id": int(targets["category_id"][j]),
                    "bbox": targets["boxes"][j].numpy().tolist(),
                    "loss": losses[j].item(),
                    "fault_type":targets["fault_type"][j].item()
                }
                results.append(content_dic)
    json_str = json.dumps(results, indent=4)
    with open(results_save_path,'w') as json_file:
        json_file.write(json_str)
    print(f"\nResult saved at:{results_save_path}") #\r是回到本行开头，\n是换行

def get_class_num_with_bg(dataset_name):
    if dataset_name == "voc":
        class_num = 21               
    elif dataset_name == "visdrone":
        class_num = 11               
    elif dataset_name == "kitti":
        class_num = 9
    return class_num

if __name__ == "__main__":
    config = read_yaml("config.yaml")
    exp_data_root = config["exp_data_dir"]
    inject_ratio = 0.01
    gpu_id = 2
    dataset_name_list = ["voc","kitti","visdrone"]
    repeat_ids = list(range(2,11))
    for dataset_name in dataset_name_list:
        dataset_start_time = time.time()
        class_num = get_class_num_with_bg(dataset_name)
        img_root = f"{exp_data_root}/datasets/{dataset_name}-coco/train"    
        annotation_path = annotation_path = f"{exp_data_root}/fault_inject/{str(inject_ratio)}/{dataset_name}/coco_format/annotations_no_miss.json"
        for repeat_id in repeat_ids:
            repeat_start_time = time.time()
            for mask_type in ["crop","other_objects"]:
                trained_model_path = os.path.join(exp_data_root,"datactive_models",dataset_name,str(inject_ratio),
                                                f"repeat_{repeat_id}",mask_type,"epoch_9.pt")
                result_save_dir = os.path.join(exp_data_root,"datactive_infer_res",dataset_name,str(inject_ratio),f"repeat_{repeat_id}")
                os.makedirs(result_save_dir,exist_ok=True)
                results_save_path = os.path.join(result_save_dir,f"{mask_type}.json")
                infer()
            print(f"datasetname:{dataset_name}|repeat:{repeat_id}|costTime:{get_cost_time(time.time()-repeat_start_time)}")
        avg_timestamp = (time.time()-dataset_start_time)/len(repeat_ids)
        print(f"datasetname:{dataset_name}|重复实验{len(repeat_ids)}次平均耗时:{get_cost_time(avg_timestamp)}")

'''
train_model(mask_type='crop', class_num=class_num, img_root=img_root,
            trainlabel_root=train_label_path,
            testlabel_root=test_label_path,
            model_save_path="./models/crop_model_epoch_{}.pt")
train_model(mask_type='other objects', class_num=class_num, img_root=img_root,
            trainlabel_root=train_label_path,
            testlabel_root=test_label_path,
            model_save_path="./models/mask_others_model_epoch_{}.pt")
inf_model(root_path=img_root, mask_type='crop',
              dirty_path=test_label_path,
              modelpath='./models/crop_model_epoch_13.pt',
              results_save_path='./crop_test_inf.json')
inf_model(root_path=img_root, mask_type='mask others',
              dirty_path=test_label_path,
              modelpath='./models/mask_others_model_epoch_13.pt',
              results_save_path='./mask_others_test_inf.json')
detective(crop_path='./crop_test_inf.json',
              mask_others_path='./mask_others_test_inf.json',
              dirty_path='./dataset/COCO/casestudy_test.json')
'''