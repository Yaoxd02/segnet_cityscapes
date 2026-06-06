"""
SegNet 模型实现 - 严格遵循论文架构
论文: https://arxiv.org/abs/1511.00561
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SegNet(nn.Module):
    """
    SegNet: A Deep Convolutional Encoder-Decoder Architecture for Image Segmentation
    
    架构特点:
    1. 编码器与 VGG16 前13个卷积层拓扑相同
    2. 解码器使用编码器记录的池化索引进行上采样
    3. 上采样后的稀疏特征图与可训练滤波器卷积生成密集特征图
    """
    
    def __init__(self, num_classes=19, input_channels=3):
        super(SegNet, self).__init__()
        
        self.num_classes = num_classes
        self.input_channels = input_channels
        
        # 存储每个编码器层的池化索引
        self.pool_indices = []
        
        # ==================== 编码器 (Encoder) ====================
        # 与 VGG16 前13个卷积层拓扑相同
        # 每个编码器块: Conv -> Conv -> MaxPool (记录索引)
        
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
        # 使用从编码器传递的池化索引进行上采样
        # 每个解码器块: Upsample (使用池化索引) -> Conv -> Conv -> Conv
        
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
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Xavier 初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # 存储每个编码器块的池化索引
        pool_indices = []
        
        # ==================== 编码器前向传播 ====================
        # Encoder Block 1
        x = F.relu(self.enc1_bn1(self.enc1_conv1(x)))
        x = F.relu(self.enc1_bn2(self.enc1_conv2(x)))
        size1 = x.size()
        x, idx1 = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
        pool_indices.append(idx1)
        
        # Encoder Block 2
        x = F.relu(self.enc2_bn1(self.enc2_conv1(x)))
        x = F.relu(self.enc2_bn2(self.enc2_conv2(x)))
        size2 = x.size()
        x, idx2 = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
        pool_indices.append(idx2)
        
        # Encoder Block 3
        x = F.relu(self.enc3_bn1(self.enc3_conv1(x)))
        x = F.relu(self.enc3_bn2(self.enc3_conv2(x)))
        x = F.relu(self.enc3_bn3(self.enc3_conv3(x)))
        size3 = x.size()
        x, idx3 = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
        pool_indices.append(idx3)
        
        # Encoder Block 4
        x = F.relu(self.enc4_bn1(self.enc4_conv1(x)))
        x = F.relu(self.enc4_bn2(self.enc4_conv2(x)))
        x = F.relu(self.enc4_bn3(self.enc4_conv3(x)))
        size4 = x.size()
        x, idx4 = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
        pool_indices.append(idx4)
        
        # Encoder Block 5
        x = F.relu(self.enc5_bn1(self.enc5_conv1(x)))
        x = F.relu(self.enc5_bn2(self.enc5_conv2(x)))
        x = F.relu(self.enc5_bn3(self.enc5_conv3(x)))
        size5 = x.size()
        x, idx5 = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
        pool_indices.append(idx5)
        
        # ==================== 解码器前向传播 ====================
        # 使用存储的池化索引进行上采样 (论文核心创新点)
        
        # Decoder Block 5
        x = F.max_unpool2d(x, pool_indices[4], kernel_size=2, stride=2, output_size=size5)
        x = F.relu(self.dec5_bn1(self.dec5_conv1(x)))
        x = F.relu(self.dec5_bn2(self.dec5_conv2(x)))
        x = F.relu(self.dec5_bn3(self.dec5_conv3(x)))
        
        # Decoder Block 4
        x = F.max_unpool2d(x, pool_indices[3], kernel_size=2, stride=2, output_size=size4)
        x = F.relu(self.dec4_bn1(self.dec4_conv1(x)))
        x = F.relu(self.dec4_bn2(self.dec4_conv2(x)))
        x = F.relu(self.dec4_bn3(self.dec4_conv3(x)))
        
        # Decoder Block 3
        x = F.max_unpool2d(x, pool_indices[2], kernel_size=2, stride=2, output_size=size3)
        x = F.relu(self.dec3_bn1(self.dec3_conv1(x)))
        x = F.relu(self.dec3_bn2(self.dec3_conv2(x)))
        x = F.relu(self.dec3_bn3(self.dec3_conv3(x)))
        
        # Decoder Block 2
        x = F.max_unpool2d(x, pool_indices[1], kernel_size=2, stride=2, output_size=size2)
        x = F.relu(self.dec2_bn1(self.dec2_conv1(x)))
        x = F.relu(self.dec2_bn2(self.dec2_conv2(x)))
        
        # Decoder Block 1
        x = F.max_unpool2d(x, pool_indices[0], kernel_size=2, stride=2, output_size=size1)
        x = F.relu(self.dec1_bn1(self.dec1_conv1(x)))
        x = self.dec1_conv2(x)
        
        return x


class SegNetLight(nn.Module):
    """
    轻量版 SegNet - 减少通道数以适应 Cityscapes 训练
    保持相同的编码器-解码器结构，但减少每层通道数
    """
    
    def __init__(self, num_classes=19, input_channels=3, base_channels=64):
        super(SegNetLight, self).__init__()
        
        self.num_classes = num_classes
        
        # 编码器通道配置
        enc_channels = [
            (input_channels, base_channels),      # Block 1
            (base_channels, base_channels * 2),    # Block 2
            (base_channels * 2, base_channels * 4), # Block 3
            (base_channels * 4, base_channels * 8), # Block 4
            (base_channels * 8, base_channels * 8)  # Block 5
        ]
        
        # 解码器通道配置 (反向)
        dec_channels = [
            (base_channels * 8, base_channels * 8),  # Block 5
            (base_channels * 8, base_channels * 4),  # Block 4
            (base_channels * 4, base_channels * 2),  # Block 3
            (base_channels * 2, base_channels),      # Block 2
            (base_channels, base_channels)           # Block 1
        ]
        
        self.encoder_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        
        # 构建编码器
        for i, (in_ch, out_ch) in enumerate(enc_channels):
            block = self._make_encoder_block(in_ch, out_ch, i)
            self.encoder_blocks.append(block)
        
        # 构建解码器
        for i, (in_ch, out_ch) in enumerate(dec_channels):
            block = self._make_decoder_block(in_ch, out_ch, i)
            self.decoder_blocks.append(block)
        
        # 最终分类层
        self.final_conv = nn.Conv2d(base_channels, num_classes, kernel_size=3, padding=1)
        
        self._initialize_weights()
    
    def _make_encoder_block(self, in_channels, out_channels, block_id):
        """创建编码器块"""
        layers = []
        # 每个编码器块包含2-3个卷积层
        num_convs = 2 if block_id in [0, 1] else 3
        
        for i in range(num_convs):
            conv_in = in_channels if i == 0 else out_channels
            layers.append(nn.Conv2d(conv_in, out_channels, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        
        return nn.Sequential(*layers)
    
    def _make_decoder_block(self, in_channels, out_channels, block_id):
        """创建解码器块"""
        layers = []
        num_convs = 2 if block_id in [3, 4] else 3
        
        for i in range(num_convs):
            conv_in = in_channels if i == 0 else out_channels
            layers.append(nn.Conv2d(conv_in, out_channels, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
    
    def forward(self, x):
        pool_indices = []
        sizes = []
        
        # 编码器
        for block in self.encoder_blocks:
            x = block(x)
            sizes.append(x.size())
            x, idx = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
            pool_indices.append(idx)
        
        # 解码器 (注意顺序反转)
        pool_indices.reverse()
        sizes.reverse()
        
        for i, block in enumerate(self.decoder_blocks):
            x = F.max_unpool2d(x, pool_indices[i], kernel_size=2, stride=2, output_size=sizes[i])
            x = block(x)
        
        x = self.final_conv(x)
        return x


# 测试代码
if __name__ == "__main__":
    # 测试完整版
    model = SegNet(num_classes=19)
    x = torch.randn(2, 3, 256, 512)
    y = model(x)
    print(f"完整版 SegNet 输出形状: {y.shape}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # 测试轻量版
    model_light = SegNetLight(num_classes=19)
    y_light = model_light(x)
    print(f"轻量版 SegNet 输出形状: {y_light.shape}")
    print(f"轻量版参数量: {sum(p.numel() for p in model_light.parameters()) / 1e6:.2f}M")