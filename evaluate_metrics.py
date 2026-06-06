"""
独立的评估脚本 - 支持完整版 SegNet
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse

from train_simple_fixed import SegNet  # 导入完整版 SegNet
from datasets.cityscapes_fixed import CityscapesFixedDataset, SimpleNormalize


def compute_all_metrics(model, dataloader, device, num_classes=19):
    """计算所有评估指标"""
    model.eval()
    
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    class_intersection = [0] * num_classes
    class_union = [0] * num_classes
    total_pixels = 0
    correct_pixels = 0
    
    class_names = [
        'road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
        'traffic_light', 'traffic_sign', 'vegetation', 'terrain',
        'sky', 'person', 'rider', 'car', 'truck', 'bus',
        'train', 'motorcycle', 'bicycle'
    ]
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            
            mask = (labels != 255)
            valid_preds = preds[mask]
            valid_labels = labels[mask]
            
            correct_pixels += (valid_preds == valid_labels).sum().item()
            total_pixels += valid_labels.numel()
            
            for c in range(num_classes):
                class_mask = (valid_labels == c)
                if class_mask.sum() > 0:
                    class_correct[c] += (valid_preds[class_mask] == c).sum().item()
                    class_total[c] += class_mask.sum().item()
                
                pred_c = (valid_preds == c)
                true_c = (valid_labels == c)
                intersection = (pred_c & true_c).sum().item()
                union = (pred_c | true_c).sum().item()
                if union > 0:
                    class_intersection[c] += intersection
                    class_union[c] += union
    
    global_acc = correct_pixels / total_pixels if total_pixels > 0 else 0
    
    per_class_acc = []
    for c in range(num_classes):
        if class_total[c] > 0:
            acc = class_correct[c] / class_total[c]
            per_class_acc.append(acc)
        else:
            per_class_acc.append(0.0)
    
    mean_class_acc = np.mean([acc for acc in per_class_acc if acc > 0])
    
    per_class_iou = []
    for c in range(num_classes):
        if class_union[c] > 0:
            iou = class_intersection[c] / class_union[c]
            per_class_iou.append(iou)
        else:
            per_class_iou.append(0.0)
    
    miou = np.mean([iou for iou in per_class_iou if iou > 0])
    
    return {
        'global_accuracy': global_acc,
        'mean_class_accuracy': mean_class_acc,
        'miou': miou,
        'per_class_accuracy': per_class_acc,
        'per_class_iou': per_class_iou,
        'class_names': class_names
    }


def print_detailed_results(metrics):
    """打印详细的评估结果"""
    print("\n" + "="*70)
    print("📊 SEGNET (FULL VERSION) EVALUATION RESULTS")
    print("="*70)
    
    print(f"\n🎯 PRIMARY METRICS:")
    print(f"   • Mean IoU (mIoU)              : {metrics['miou']:.4f} ({metrics['miou']*100:.2f}%)")
    print(f"   • Global Accuracy              : {metrics['global_accuracy']:.4f} ({metrics['global_accuracy']*100:.2f}%)")
    print(f"   • Mean Class Accuracy          : {metrics['mean_class_accuracy']:.4f} ({metrics['mean_class_accuracy']*100:.2f}%)")
    
    print(f"\n📈 PER-CLASS IoU:")
    print(f"   {'Class':<20} {'IoU':<10} {'Status'}")
    print(f"   {'-'*20} {'-'*10} {'-'*10}")
    
    for i, (name, iou) in enumerate(zip(metrics['class_names'], metrics['per_class_iou'])):
        if iou > 0.5:
            status = "✓ Good"
        elif iou > 0.3:
            status = "○ Medium"
        else:
            status = "✗ Poor"
        print(f"   {name:<20} {iou:.4f}     {status}")
    
    print("\n" + "="*70)
    print(f"\n📚 COMPARISON WITH ORIGINAL SEGNET PAPER:")
    print(f"   Original SegNet mIoU: 57.0%")
    print(f"   Your Model mIoU       : {metrics['miou']*100:.2f}%")
    
    diff = metrics['miou']*100 - 57.0
    if diff > 0:
        print(f"   ✓ Better than paper by {diff:.1f}%!")
    elif diff > -10:
        print(f"   ○ Close to paper baseline (difference: {diff:.1f}%)")
    else:
        print(f"   ✗ Needs more training")
    print("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='./best_model_full.pth', help='Path to model checkpoint')
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载模型
    model = SegNet(num_classes=19).to(device)
    checkpoint = torch.load(args.model, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        if 'history' in checkpoint:
            print(f"\n📈 Training History:")
            print(f"   Best mIoU: {max(checkpoint['history']['miou'])*100:.2f}%")
    else:
        model.load_state_dict(checkpoint)
    
    # 创建数据集
    val_dataset = CityscapesFixedDataset(
        data_dir="./data/cityscapes",
        split='val',
        transform=SimpleNormalize(),
        target_size=(256, 512)
    )
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)
    
    print("\n计算评估指标...")
    metrics = compute_all_metrics(model, val_loader, device)
    print_detailed_results(metrics)