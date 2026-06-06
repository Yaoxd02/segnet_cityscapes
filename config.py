"""
训练配置文件 - 稳定版本
"""

import torch


class Config:
    """SegNet 训练配置"""
    
    # ============ 数据配置 ============
    DATA_DIR = "./data/cityscapes"
    ZIP_PATH = "./data/cityscapes.zip"
    NUM_CLASSES = 19
    INPUT_SIZE = (256, 512)
    
    # ============ 模型配置 ============
    MODEL_NAME = "segnet_light"  # 先用轻量版测试，稳定后再用 segnet
    PRETRAINED = False
    
    # ============ 训练配置 ============
    BATCH_SIZE = 4  # 先用小 batch 测试
    NUM_EPOCHS = 10  # 先测试 10 个 epoch
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    
    SCHEDULER_TYPE = "cosine"
    STEP_SIZE = 30
    GAMMA = 0.1
    
    # ============ 损失函数配置 ============
    LOSS_TYPE = "ce"
    IGNORE_INDEX = 255
    
    # ============ 优化器配置 ============
    OPTIMIZER = "adamw"
    MOMENTUM = 0.9
    
    # ============ 其他配置 ============
    NUM_WORKERS = 0  # 临时设为 0 避免多进程问题
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42
    
    # 日志和保存
    LOG_INTERVAL = 10  # 减少日志频率
    SAVE_INTERVAL = 5
    SAVE_DIR = "./checkpoints"
    LOG_DIR = "./logs"
    
    USE_AMP = False


def print_config():
    """打印配置信息"""
    print("=" * 50)
    print("Training Configuration")
    print("=" * 50)
    for key, value in Config.__dict__.items():
        if not key.startswith("__") and not callable(value):
            print(f"{key}: {value}")
    print("=" * 50)