"""
数据增强工具
"""

import torch
import random
import numpy as np
import torch.nn.functional as F


class Compose:
    """组合多个变换"""
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class RandomHorizontalFlip:
    """随机水平翻转"""
    def __init__(self, prob=0.5):
        self.prob = prob
    
    def __call__(self, image, target):
        if random.random() < self.prob:
            image = torch.flip(image, dims=[2])
            target = torch.flip(target, dims=[1])
        return image, target


class RandomRotation:
    """随机旋转"""
    def __init__(self, degrees=10):
        self.degrees = degrees
    
    def __call__(self, image, target):
        if random.random() < 0.5:
            angle = random.uniform(-self.degrees, self.degrees)
            
            # 旋转图像
            image = F.rotate(image.unsqueeze(0), angle).squeeze(0)
            # 旋转标签 (使用最近邻插值)
            target = F.rotate(target.float().unsqueeze(0).unsqueeze(0), angle, 
                             mode='nearest').squeeze(0).squeeze(0).long()
        
        return image, target


class ColorJitter:
    """颜色抖动"""
    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
    
    def __call__(self, image, target):
        if random.random() < 0.5:
            # 亮度调整            image = image * (1 + random.uniform(-self.brightness, self.brightness))
            # 对比度调整
            mean = image.mean()
            image = (image - mean) * (1 + random.uniform(-self.contrast, self.contrast)) + mean
            # 饱和度调整
            gray = image.mean(dim=0, keepdim=True)
            image = image * (1 + random.uniform(-self.saturation, self.saturation)) + \
                    gray * random.uniform(-self.saturation, self.saturation)
            image = torch.clamp(image, 0, 1)
        
        return image, target


class Normalize:
    """标准化"""
    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
    
    def __call__(self, image, target):
        image = (image - self.mean) / self.std
        return image, target


def get_train_transforms(size=(256, 512)):
    """获取训练数据增强"""
    return Compose([
        RandomHorizontalFlip(prob=0.5),
        RandomRotation(degrees=10),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        Normalize(),
    ])


def get_val_transforms():
    """获取验证数据增强 (仅标准化)"""
    return Compose([
        Normalize(),
    ])