"""
可视化脚本 - 支持完整版 SegNet
显示原图、真实标签、预测结果的对比
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import os

from train_simple_fixed import SegNet  # 完整版 SegNet
from datasets.cityscapes_fixed import CityscapesFixedDataset, SimpleNormalize


# Cityscapes 19个类别的颜色映射 (RGB)
CLASS_COLORS = [
    (128, 64, 128),    # 0: road
    (244, 35, 232),    # 1: sidewalk
    (70, 70, 70),      # 2: building
    (102, 102, 156),   # 3: wall
    (190, 153, 153),   # 4: fence
    (153, 153, 153),   # 5: pole
    (250, 170, 30),    # 6: traffic light
    (220, 220, 0),     # 7: traffic sign
    (107, 142, 35),    # 8: vegetation
    (152, 251, 152),   # 9: terrain
    (70, 130, 180),    # 10: sky
    (220, 20, 60),     # 11: person
    (255, 0, 0),       # 12: rider
    (0, 0, 142),       # 13: car
    (0, 0, 70),        # 14: truck
    (0, 60, 100),      # 15: bus
    (0, 80, 100),      # 16: train
    (0, 0, 230),       # 17: motorcycle
    (119, 11, 32),     # 18: bicycle
]

# 类别名称
CLASS_NAMES = [
    'road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
    'traffic_light', 'traffic_sign', 'vegetation', 'terrain',
    'sky', 'person', 'rider', 'car', 'truck', 'bus',
    'train', 'motorcycle', 'bicycle'
]


def denormalize(image_tensor):
    """反标准化，将归一化的图像还原到 [0, 1] 范围"""
    mean = np.array([0.485, 0.456, 0.406])[:, None, None]
    std = np.array([0.229, 0.224, 0.225])[:, None, None]
    
    # 转换为 numpy 并反标准化
    img = image_tensor.cpu().numpy()
    img = img * std + mean
    img = np.clip(img, 0, 1)
    
    return img.transpose(1, 2, 0)  # CHW -> HWC


def label_to_color(label_tensor):
    """将标签张量转换为彩色图像"""
    label = label_tensor.cpu().numpy()
    h, w = label.shape
    color_image = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id, color in enumerate(CLASS_COLORS):
        mask = (label == class_id)
        color_image[mask] = color
    
    return color_image


def visualize_single(image, label, prediction, save_path=None, show=True):
    """可视化单张图像"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 原图
    img = denormalize(image)
    axes[0].imshow(img)
    axes[0].set_title('Input Image', fontsize=14)
    axes[0].axis('off')
    
    # 真实标签
    gt_color = label_to_color(label)
    axes[1].imshow(gt_color)
    axes[1].set_title('Ground Truth', fontsize=14)
    axes[1].axis('off')
    
    # 预测结果
    pred_color = label_to_color(prediction)
    axes[2].imshow(pred_color)
    axes[2].set_title('SegNet Prediction', fontsize=14)
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 可视化已保存: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def visualize_comparison(image, label, prediction, save_path=None):
    """增强版可视化，包含更多细节对比"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 原图
    img = denormalize(image)
    axes[0, 0].imshow(img)
    axes[0, 0].set_title('Input Image', fontsize=12)
    axes[0, 0].axis('off')
    
    # 真实标签
    gt_color = label_to_color(label)
    axes[0, 1].imshow(gt_color)
    axes[0, 1].set_title('Ground Truth', fontsize=12)
    axes[0, 1].axis('off')
    
    # 预测结果
    pred_color = label_to_color(prediction)
    axes[1, 0].imshow(pred_color)
    axes[1, 0].set_title('SegNet Prediction', fontsize=12)
    axes[1, 0].axis('off')
    
    # 错误区域（红色表示预测错误）
    label_np = label.cpu().numpy()
    pred_np = prediction.cpu().numpy()
    error_mask = (label_np != pred_np) & (label_np != 255)
    
    error_overlay = pred_color.copy()
    error_overlay[error_mask] = [255, 0, 0]  # 错误区域标红
    
    axes[1, 1].imshow(error_overlay)
    axes[1, 1].set_title('Error Map (Red = Wrong)', fontsize=12)
    axes[1, 1].axis('off')
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label='Correct'),
        Patch(facecolor='red', alpha=0.7, label='Wrong'),
        Patch(facecolor='gray', alpha=0.7, label='Ignore')
    ]
    axes[1, 1].legend(handles=legend_elements, loc='lower left', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 对比图已保存: {save_path}")
    
    plt.close()


def visualize_batch(model, dataloader, device, num_samples=5, save_dir='./visualizations'):
    """可视化多个样本"""
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(dataloader):
            if i >= num_samples:
                break
            
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            
            # 可视化批次中的第一张
            img = images[0]
            label = labels[0]
            pred = predictions[0]
            
            save_path = os.path.join(save_dir, f'sample_{i+1}.png')
            visualize_single(img, label, pred, save_path=save_path, show=False)
    
    print(f"\n✓ 已保存 {num_samples} 张可视化结果到 {save_dir}/")


def calculate_iou_per_sample(model, dataloader, device, num_samples=10):
    """计算每个样本的 IoU，找出表现最好和最差的样本"""
    model.eval()
    
    results = []
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(dataloader):
            if i >= num_samples:
                break
            
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            
            # 计算这个样本的 mIoU
            mask = (labels != 255)
            valid_preds = predictions[mask]
            valid_labels = labels[mask]
            
            ious = []
            for c in range(19):
                pred_c = (valid_preds == c)
                true_c = (valid_labels == c)
                intersection = (pred_c & true_c).sum().item()
                union = (pred_c | true_c).sum().item()
                if union > 0:
                    ious.append(intersection / union)
            
            miou = np.mean(ious) if ious else 0
            
            results.append({
                'index': i,
                'miou': miou,
                'image': images[0],
                'label': labels[0],
                'prediction': predictions[0]
            })
            
            print(f"样本 {i+1}: mIoU = {miou:.4f}")
    
    # 找出最佳和最差
    best = max(results, key=lambda x: x['miou'])
    worst = min(results, key=lambda x: x['miou'])
    
    print(f"\n最佳样本 (Index {best['index']}): mIoU = {best['miou']:.4f}")
    print(f"最差样本 (Index {worst['index']}): mIoU = {worst['miou']:.4f}")
    
    return best, worst


def main():
    # 配置
    MODEL_PATH = './best_model_full.pth'  # 最佳模型路径
    NUM_VISUALIZE = 10  # 可视化数量
    SAVE_DIR = './visualizations'
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("="*60)
    print("SegNet 可视化工具")
    print("="*60)
    print(f"Device: {device}")
    
    # 检查模型是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ 模型不存在: {MODEL_PATH}")
        print("请先运行训练脚本: python train_simple_fixed.py")
        return
    
    # 加载模型
    print(f"\n加载模型: {MODEL_PATH}")
    model = SegNet(num_classes=19).to(device)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        if 'history' in checkpoint:
            best_miou = max(checkpoint['history']['miou']) if checkpoint['history']['miou'] else 0
            print(f"模型信息: Epoch {checkpoint['epoch']+1}, Best mIoU = {best_miou:.4f}")
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    # 加载验证集
    print("\n加载验证集...")
    val_dataset = CityscapesFixedDataset(
        data_dir="./data/cityscapes",
        split='val',
        transform=SimpleNormalize(),
        target_size=(256, 512)
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=True, num_workers=0)
    
    print(f"验证集大小: {len(val_dataset)} 张图像")
    
    # 可视化
    print(f"\n开始可视化 (共 {NUM_VISUALIZE} 张)...")
    visualize_batch(model, val_loader, device, num_samples=NUM_VISUALIZE, save_dir=SAVE_DIR)
    
    # 可选：计算每个样本的 IoU（需要重新创建 dataloader）
    print("\n" + "="*60)
    calc_iou = input("是否计算每个样本的 IoU？(y/n): ").lower()
    if calc_iou == 'y':
        val_loader_iou = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
        best, worst = calculate_iou_per_sample(model, val_loader_iou, device, num_samples=20)
        
        # 保存最佳和最差样本的可视化
        os.makedirs(f'{SAVE_DIR}/best_worst', exist_ok=True)
        visualize_single(best['image'], best['label'], best['prediction'], 
                        save_path=f'{SAVE_DIR}/best_worst/best_sample_miou_{best["miou"]:.3f}.png', show=False)
        visualize_single(worst['image'], worst['label'], worst['prediction'],
                        save_path=f'{SAVE_DIR}/best_worst/worst_sample_miou_{worst["miou"]:.3f}.png', show=False)
        
        # 增强版对比
        visualize_comparison(best['image'], best['label'], best['prediction'],
                            save_path=f'{SAVE_DIR}/best_worst/best_comparison.png')
    
    print("\n" + "="*60)
    print(f"✅ 可视化完成！结果保存在 {SAVE_DIR}/")
    print("="*60)


if __name__ == "__main__":
    main()
