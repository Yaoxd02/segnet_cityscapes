"""
语义分割评估指标
- IoU (Intersection over Union)
- Pixel Accuracy
"""

import torch
import numpy as np


class SegmentationMetrics:
    """语义分割评估指标计算器"""
    
    def __init__(self, num_classes=19, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()
    
    def reset(self):
        """重置累积值"""
        self.confusion_matrix = torch.zeros(self.num_classes, self.num_classes)
    
    def update(self, pred, target):
        """
        更新混淆矩阵
        
        参数:
            pred: 预测结果 (B, H, W) 或 (H, W)
            target: 真实标签 (B, H, W) 或 (H, W)
        """
        if pred.dim() == 3:
            pred = pred.reshape(-1)
            target = target.reshape(-1)
        else:
            pred = pred.flatten()
            target = target.flatten()
        
        # 忽略 ignore_index 的像素
        mask = (target != self.ignore_index)
        pred = pred[mask]
        target = target[mask]
        
        # 更新混淆矩阵
        indices = target * self.num_classes + pred
        counts = torch.bincount(indices, minlength=self.num_classes ** 2)
        confusion = counts.reshape(self.num_classes, self.num_classes)
        self.confusion_matrix += confusion
    
    def compute_iou(self):
        """计算每个类别的 IoU 和 mIoU"""
        iou = torch.zeros(self.num_classes)
        
        for cls in range(self.num_classes):
            # TP = 混淆矩阵[cls, cls]
            # FP = 混淆矩阵[其他, cls] 的和
            # FN = 混淆矩阵[cls, 其他] 的和
            tp = self.confusion_matrix[cls, cls]
            fp = self.confusion_matrix[:, cls].sum() - tp
            fn = self.confusion_matrix[cls, :].sum() - tp
            
            denominator = tp + fp + fn
            if denominator > 0:
                iou[cls] = tp / denominator
        
        return iou
    
    def compute_pixel_accuracy(self):
        """计算像素准确率"""
        correct = self.confusion_matrix.diag().sum()
        total = self.confusion_matrix.sum()
        return correct / total if total > 0 else 0
    
    def compute_class_accuracy(self):
        """计算每个类别的准确率"""
        class_acc = torch.zeros(self.num_classes)
        
        for cls in range(self.num_classes):
            tp = self.confusion_matrix[cls, cls]
            total = self.confusion_matrix[cls, :].sum()
            class_acc[cls] = tp / total if total > 0 else 0
        
        return class_acc
    
    def get_results(self):
        """获取所有评估指标"""
        iou = self.compute_iou()
        
        return {
            'mIoU': iou.mean().item(),
            'pixel_acc': self.compute_pixel_accuracy().item(),
            'class_iou': iou.tolist(),
        }
    
    def print_results(self):
        """打印评估结果"""
        results = self.get_results()
        print(f"\n=== 评估结果 ===")
        print(f"mIoU: {results['mIoU']:.4f}")
        print(f"Pixel Accuracy: {results['pixel_acc']:.4f}")
        
        # 显示前几个类别的 IoU
        class_names = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
                       'traffic_light', 'traffic_sign', 'vegetation', 'terrain',
                       'sky', 'person', 'rider', 'car', 'truck', 'bus', 
                       'train', 'motorcycle', 'bicycle']
        
        print("\n各类别 IoU:")
        for i, (name, iou_val) in enumerate(zip(class_names, results['class_iou'])):
            print(f"  {name:15s}: {iou_val:.4f}")


# Focal Loss 处理类别不平衡
class FocalLoss(torch.nn.Module):
    """
    Focal Loss for semantic segmentation
    论文: https://arxiv.org/abs/1708.02002
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, ignore_index=255):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
    
    def forward(self, pred, target):
        # pred: (B, C, H, W), target: (B, H, W)
        ce_loss = torch.nn.functional.cross_entropy(
            pred, target, ignore_index=self.ignore_index, reduction='none'
        )
        
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        return focal_loss.mean()


class DiceLoss(torch.nn.Module):
    """Dice Loss for semantic segmentation"""
    
    def __init__(self, smooth=1e-6, ignore_index=255):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index
    
    def forward(self, pred, target):
        # pred: (B, C, H, W), target: (B, H, W)
        pred_softmax = torch.nn.functional.softmax(pred, dim=1)
        
        # 将 target 转为 one-hot
        target_one_hot = torch.nn.functional.one_hot(target, num_classes=pred.shape[1])
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()
        
        # 忽略 ignore_index
        mask = (target != self.ignore_index).unsqueeze(1)
        target_one_hot = target_one_hot * mask
        
        # 计算 Dice
        intersection = (pred_softmax * target_one_hot).sum(dim=(2, 3))
        union = pred_softmax.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1 - dice.mean()


class CombinedLoss(torch.nn.Module):
    """交叉熵 + Dice Loss 组合"""
    
    def __init__(self, ce_weight=1.0, dice_weight=0.5, ignore_index=255):
        super(CombinedLoss, self).__init__()
        self.ce_loss = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice_loss = DiceLoss(ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
    
    def forward(self, pred, target):
        return self.ce_weight * self.ce_loss(pred, target) + \
               self.dice_weight * self.dice_loss(pred, target)