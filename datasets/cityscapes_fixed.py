"""
Cityscapes 数据集 - 正确的标签映射版本
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class CityscapesFixedDataset(Dataset):
    """
    Cityscapes 数据集 - 正确的标签映射
    """
    
    # Cityscapes 原始标签 ID 到训练 ID 的映射
    ORIG_TO_TRAIN = {
        0: 255, 1: 255, 2: 255, 3: 255, 4: 255, 5: 255, 6: 255,  # 忽略
        7: 0,    # road
        8: 1,    # sidewalk
        9: 255,  # parking - 忽略
        10: 255, # rail track - 忽略
        11: 2,   # building
        12: 3,   # wall
        13: 4,   # fence
        14: 255, # guard rail - 忽略
        15: 255, # bridge - 忽略
        16: 255, # tunnel - 忽略
        17: 5,   # pole
        18: 255, # polegroup - 忽略
        19: 6,   # traffic light
        20: 7,   # traffic sign
        21: 8,   # vegetation
        22: 9,   # terrain
        23: 10,  # sky
        24: 11,  # person
        25: 12,  # rider
        26: 13,  # car
        27: 14,  # truck
        28: 15,  # bus
        29: 255, # caravan - 忽略
        30: 255, # trailer - 忽略
        31: 16,  # train
        32: 17,  # motorcycle
        33: 18,  # bicycle
        34: 255, # license plate - 忽略
    }
    
    NUM_CLASSES = 19
    IGNORE_INDEX = 255
    
    def __init__(self, data_dir, split='train', transform=None, target_size=(256, 512)):
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        self.target_size = target_size
        
        self.images_dir = os.path.join(data_dir, 'leftImg8bit', split)
        self.labels_dir = os.path.join(data_dir, 'gtFine', split)
        
        self.image_paths = []
        self.label_paths = []
        
        if not os.path.exists(self.images_dir):
            raise FileNotFoundError(f"图像目录不存在: {self.images_dir}")
        if not os.path.exists(self.labels_dir):
            raise FileNotFoundError(f"标签目录不存在: {self.labels_dir}")
        
        for city in os.listdir(self.images_dir):
            city_img_dir = os.path.join(self.images_dir, city)
            city_label_dir = os.path.join(self.labels_dir, city)
            
            if not os.path.exists(city_label_dir):
                continue
                
            for img_file in os.listdir(city_img_dir):
                if img_file.endswith('_leftImg8bit.png'):
                    label_file = img_file.replace('_leftImg8bit.png', '_gtFine_labelIds.png')
                    label_path = os.path.join(city_label_dir, label_file)
                    
                    if os.path.exists(label_path):
                        self.image_paths.append(os.path.join(city_img_dir, img_file))
                        self.label_paths.append(label_path)
        
        print(f"Loaded {len(self.image_paths)} {split} images")
    
    def __len__(self):
        return len(self.image_paths)
    
    def convert_label(self, label_array):
        """将原始标签转换为训练标签"""
        output = np.full(label_array.shape, self.IGNORE_INDEX, dtype=np.int64)
        
        for orig_id, train_id in self.ORIG_TO_TRAIN.items():
            mask = (label_array == orig_id)
            output[mask] = train_id
        
        return output
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = Image.open(self.label_paths[idx])
        
        image = image.resize((self.target_size[1], self.target_size[0]), Image.BILINEAR)
        label = label.resize((self.target_size[1], self.target_size[0]), Image.NEAREST)
        
        image_np = np.array(image, dtype=np.float32) / 255.0
        label_np = np.array(label, dtype=np.int64)
        
        label_np = self.convert_label(label_np)
        
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float()
        label_tensor = torch.from_numpy(label_np).long()
        
        if self.transform:
            image_tensor, label_tensor = self.transform(image_tensor, label_tensor)
        
        return image_tensor, label_tensor


class SimpleNormalize:
    """简单的标准化"""
    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
    
    def __call__(self, image, target):
        image = (image - self.mean) / self.std
        return image, target


if __name__ == "__main__":
    # 测试代码放在这里，不会导致循环导入
    dataset = CityscapesFixedDataset(
        data_dir="./data/cityscapes",
        split='val',
        target_size=(256, 512)
    )
    
    print(f"数据集大小: {len(dataset)}")
    image, label = dataset[0]
    print(f"图像形状: {image.shape}")
    print(f"标签形状: {label.shape}")
    print(f"标签唯一值: {torch.unique(label)}")
    
    valid_labels = label[(label != 255)]
    if len(valid_labels) > 0:
        print(f"有效标签最大值: {valid_labels.max().item()}")
        if valid_labels.max().item() < 19:
            print("✓ 标签映射正确!")
        else:
            print("✗ 标签超出范围!")