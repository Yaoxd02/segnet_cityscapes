"""
SegNet 训练脚本 - 完整版 SegNet，大 batch size
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import numpy as np

# 禁用 cuDNN 调试（解决兼容性问题）
torch.backends.cudnn.enabled = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from datasets.cityscapes_fixed import CityscapesFixedDataset, SimpleNormalize


class SegNet(nn.Module):
    """
    完整版 SegNet - 与论文架构一致
    编码器使用 VGG16 的前13层结构
    """
    
    def __init__(self, num_classes=19, input_channels=3):
        super(SegNet, self).__init__()
        
        self.num_classes = num_classes
        
        # ==================== 编码器 (Encoder) ====================
        # Encoder Block 1: 输出尺寸 1/2
        self.enc1_conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.enc1_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.enc1_bn1 = nn.BatchNorm2d(64)
        self.enc1_bn2 = nn.BatchNorm2d(64)
        
        # Encoder Block 2: 输出尺寸 1/4
        self.enc2_conv1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.enc2_conv2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.enc2_bn1 = nn.BatchNorm2d(128)
        self.enc2_bn2 = nn.BatchNorm2d(128)
        
        # Encoder Block 3: 输出尺寸 1/8
        self.enc3_conv1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.enc3_conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.enc3_conv3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.enc3_bn1 = nn.BatchNorm2d(256)
        self.enc3_bn2 = nn.BatchNorm2d(256)
        self.enc3_bn3 = nn.BatchNorm2d(256)
        
        # Encoder Block 4: 输出尺寸 1/16
        self.enc4_conv1 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.enc4_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.enc4_conv3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.enc4_bn1 = nn.BatchNorm2d(512)
        self.enc4_bn2 = nn.BatchNorm2d(512)
        self.enc4_bn3 = nn.BatchNorm2d(512)
        
        # Encoder Block 5: 输出尺寸 1/32
        self.enc5_conv1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.enc5_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.enc5_conv3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.enc5_bn1 = nn.BatchNorm2d(512)
        self.enc5_bn2 = nn.BatchNorm2d(512)
        self.enc5_bn3 = nn.BatchNorm2d(512)
        
        # ==================== 解码器 (Decoder) ====================
        # Decoder Block 5: 输入 512, 输出 512
        self.dec5_conv1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.dec5_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.dec5_conv3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.dec5_bn1 = nn.BatchNorm2d(512)
        self.dec5_bn2 = nn.BatchNorm2d(512)
        self.dec5_bn3 = nn.BatchNorm2d(512)
        
        # Decoder Block 4: 输入 512, 输出 256
        self.dec4_conv1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.dec4_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.dec4_conv3 = nn.Conv2d(512, 256, kernel_size=3, padding=1)
        self.dec4_bn1 = nn.BatchNorm2d(512)
        self.dec4_bn2 = nn.BatchNorm2d(512)
        self.dec4_bn3 = nn.BatchNorm2d(256)
        
        # Decoder Block 3: 输入 256, 输出 128
        self.dec3_conv1 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.dec3_conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.dec3_conv3 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.dec3_bn1 = nn.BatchNorm2d(256)
        self.dec3_bn2 = nn.BatchNorm2d(256)
        self.dec3_bn3 = nn.BatchNorm2d(128)
        
        # Decoder Block 2: 输入 128, 输出 64
        self.dec2_conv1 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.dec2_conv2 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.dec2_bn1 = nn.BatchNorm2d(128)
        self.dec2_bn2 = nn.BatchNorm2d(64)
        
        # Decoder Block 1: 输入 64, 输出 num_classes
        self.dec1_conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.dec1_conv2 = nn.Conv2d(64, num_classes, kernel_size=3, padding=1)
        self.dec1_bn1 = nn.BatchNorm2d(64)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # 存储池化索引和尺寸
        pool_indices = []
        sizes = []
        
        # ==================== 编码器 ====================
        # Encoder Block 1
        x = F.relu(self.enc1_bn1(self.enc1_conv1(x)))
        x = F.relu(self.enc1_bn2(self.enc1_conv2(x)))
        sizes.append(x.size())
        x, idx = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
        pool_indices.append(idx)
        
        # Encoder Block 2
        x = F.relu(self.enc2_bn1(self.enc2_conv1(x)))
        x = F.relu(self.enc2_bn2(self.enc2_conv2(x)))
        sizes.append(x.size())
        x, idx = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
        pool_indices.append(idx)
        
        # Encoder Block 3
        x = F.relu(self.enc3_bn1(self.enc3_conv1(x)))
        x = F.relu(self.enc3_bn2(self.enc3_conv2(x)))
        x = F.relu(self.enc3_bn3(self.enc3_conv3(x)))
        sizes.append(x.size())
        x, idx = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
        pool_indices.append(idx)
        
        # Encoder Block 4
        x = F.relu(self.enc4_bn1(self.enc4_conv1(x)))
        x = F.relu(self.enc4_bn2(self.enc4_conv2(x)))
        x = F.relu(self.enc4_bn3(self.enc4_conv3(x)))
        sizes.append(x.size())
        x, idx = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
        pool_indices.append(idx)
        
        # Encoder Block 5
        x = F.relu(self.enc5_bn1(self.enc5_conv1(x)))
        x = F.relu(self.enc5_bn2(self.enc5_conv2(x)))
        x = F.relu(self.enc5_bn3(self.enc5_conv3(x)))
        sizes.append(x.size())
        x, idx = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
        pool_indices.append(idx)
        
        # ==================== 解码器 ====================
        # Decoder Block 5
        x = F.max_unpool2d(x, pool_indices[4], kernel_size=2, stride=2, output_size=sizes[4])
        x = F.relu(self.dec5_bn1(self.dec5_conv1(x)))
        x = F.relu(self.dec5_bn2(self.dec5_conv2(x)))
        x = F.relu(self.dec5_bn3(self.dec5_conv3(x)))
        
        # Decoder Block 4
        x = F.max_unpool2d(x, pool_indices[3], kernel_size=2, stride=2, output_size=sizes[3])
        x = F.relu(self.dec4_bn1(self.dec4_conv1(x)))
        x = F.relu(self.dec4_bn2(self.dec4_conv2(x)))
        x = F.relu(self.dec4_bn3(self.dec4_conv3(x)))
        
        # Decoder Block 3
        x = F.max_unpool2d(x, pool_indices[2], kernel_size=2, stride=2, output_size=sizes[2])
        x = F.relu(self.dec3_bn1(self.dec3_conv1(x)))
        x = F.relu(self.dec3_bn2(self.dec3_conv2(x)))
        x = F.relu(self.dec3_bn3(self.dec3_conv3(x)))
        
        # Decoder Block 2
        x = F.max_unpool2d(x, pool_indices[1], kernel_size=2, stride=2, output_size=sizes[1])
        x = F.relu(self.dec2_bn1(self.dec2_conv1(x)))
        x = F.relu(self.dec2_bn2(self.dec2_conv2(x)))
        
        # Decoder Block 1
        x = F.max_unpool2d(x, pool_indices[0], kernel_size=2, stride=2, output_size=sizes[0])
        x = F.relu(self.dec1_bn1(self.dec1_conv1(x)))
        x = self.dec1_conv2(x)
        
        return x


def validate(model, val_loader, criterion, device):
    """完整的验证函数，计算所有论文指标"""
    model.eval()
    val_loss = 0
    num_classes = 19
    
    # 初始化指标累加器
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    class_intersection = [0] * num_classes
    class_union = [0] * num_classes
    total_pixels = 0
    correct_pixels = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            preds = outputs.argmax(dim=1)
            mask = (labels != 255)
            valid_preds = preds[mask]
            valid_labels = labels[mask]
            
            # 全局准确率
            correct_pixels += (valid_preds == valid_labels).sum().item()
            total_pixels += valid_labels.numel()
            
            # 每个类别的指标
            for c in range(num_classes):
                # 类别准确率
                class_mask = (valid_labels == c)
                if class_mask.sum() > 0:
                    class_correct[c] += (valid_preds[class_mask] == c).sum().item()
                    class_total[c] += class_mask.sum().item()
                
                # IoU
                pred_c = (valid_preds == c)
                true_c = (valid_labels == c)
                intersection = (pred_c & true_c).sum().item()
                union = (pred_c | true_c).sum().item()
                if union > 0:
                    class_intersection[c] += intersection
                    class_union[c] += union
    
    # 计算最终指标
    avg_val_loss = val_loss / len(val_loader)
    global_acc = correct_pixels / total_pixels if total_pixels > 0 else 0
    
    class_acc_list = [class_correct[i]/class_total[i] for i in range(num_classes) if class_total[i] > 0]
    mean_class_acc = sum(class_acc_list) / len(class_acc_list) if class_acc_list else 0
    
    iou_list = [class_intersection[i]/class_union[i] for i in range(num_classes) if class_union[i] > 0]
    miou = sum(iou_list) / len(iou_list) if iou_list else 0
    
    return {
        'loss': avg_val_loss,
        'global_acc': global_acc,
        'mean_class_acc': mean_class_acc,
        'miou': miou
    }


def train():
    # ==================== 可调整的配置参数 ====================
    BATCH_SIZE = 8          # 24G 显存可以跑 batch_size=8，如果OOM降到6
    NUM_EPOCHS = 20         # 完整版建议训练更多 epoch
    LEARNING_RATE = 1e-4    # 学习率
    WEIGHT_DECAY = 1e-4     # 权重衰减
    INPUT_SIZE = (256, 512) # 输入尺寸 (height, width)
    # ========================================================
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("="*60)
    print("SegNet (Full Version) Training")
    print("="*60)
    print(f"Device: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Input size: {INPUT_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
        
        # 估算显存使用
        estimated_memory = BATCH_SIZE * 3 * INPUT_SIZE[0] * INPUT_SIZE[1] * 4 / 1024**3
        print(f"Estimated input memory: ~{estimated_memory:.1f}GB")
    
    # 数据加载
    print("\n加载数据集...")
    train_dataset = CityscapesFixedDataset(
        data_dir="./data/cityscapes",
        split='train',
        transform=SimpleNormalize(),
        target_size=INPUT_SIZE
    )
    
    val_dataset = CityscapesFixedDataset(
        data_dir="./data/cityscapes",
        split='val',
        transform=SimpleNormalize(),
        target_size=INPUT_SIZE
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"训练集: {len(train_dataset)} 张图像, {len(train_loader)} 个批次")
    print(f"验证集: {len(val_dataset)} 张图像, {len(val_loader)} 个批次")
    
    # 创建模型 - 使用完整版 SegNet
    model = SegNet(num_classes=19).to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n模型参数量: {total_params / 1e6:.2f}M")
    
    # 训练
    best_loss = float('inf')
    history = {'train_loss': [], 'val_loss': [], 'miou': [], 'global_acc': [], 'class_acc': []}
    
    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # 训练
        model.train()
        train_loss = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        avg_train_loss = train_loss / len(train_loader)
        
        # 验证
        val_results = validate(model, val_loader, criterion, device)
        
        # 打印结果
        print(f"\n📊 Epoch {epoch+1} Results:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {val_results['loss']:.4f}")
        print(f"  🎯 mIoU: {val_results['miou']:.4f} ({val_results['miou']*100:.2f}%)")
        print(f"  Global Accuracy: {val_results['global_acc']:.4f} ({val_results['global_acc']*100:.2f}%)")
        print(f"  Mean Class Accuracy: {val_results['mean_class_acc']:.4f} ({val_results['mean_class_acc']*100:.2f}%)")
        
        # 保存历史
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_results['loss'])
        history['miou'].append(val_results['miou'])
        history['global_acc'].append(val_results['global_acc'])
        history['class_acc'].append(val_results['mean_class_acc'])
        
        # 保存最佳模型
        if val_results['loss'] < best_loss:
            best_loss = val_results['loss']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': val_results,
                'history': history
            }, './best_model_full.pth')
            print(f"  ✓ Saved best model (val_loss: {best_loss:.4f}, mIoU: {val_results['miou']:.4f})")
        
        # 定期保存 checkpoint
        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': val_results,
                'history': history
            }, f'./checkpoint_epoch_{epoch+1}.pth')
            print(f"  ✓ Saved checkpoint")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # 训练完成，打印最终结果
    print("\n" + "="*60)
    print("🎉 TRAINING COMPLETED!")
    print("="*60)
    print(f"\nBest Validation Loss: {best_loss:.4f}")
    print(f"Best mIoU: {max(history['miou']):.4f} ({max(history['miou'])*100:.2f}%)")
    print(f"Best Global Accuracy: {max(history['global_acc']):.4f} ({max(history['global_acc'])*100:.2f}%)")
    print(f"Best Class Accuracy: {max(history['class_acc']):.4f} ({max(history['class_acc'])*100:.2f}%)")
    print("\n模型已保存为: best_model_full.pth")
    print("="*60)


if __name__ == "__main__":
    train()