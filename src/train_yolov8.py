from ultralytics import YOLO
import os
import yaml
import torch
import torch.nn as nn
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

def train_yolov8():
    """
    训练YOLOv8模型 - 高级优化版本，目标mAP@50 > 0.9
    """
    # 加载数据集配置文件
    with open('data.yaml', 'r', encoding="utf-8") as f:
        data_config = yaml.safe_load(f)
    
    # 打印数据集信息
    print(f"数据集配置: {data_config}")
    print(f"类别数量: {data_config['nc']}")
    print(f"类别名称: {data_config['names']}")
    
    # 计算类别权重（解决类别不平衡问题）
    def compute_class_weights(annotations_dir):
        """计算类别权重以处理类别不平衡"""
        class_counts = [0] * data_config['nc']
        for ann_file in os.listdir(annotations_dir):
            if ann_file.endswith('.txt'):
                with open(os.path.join(annotations_dir, ann_file), 'r') as f:
                    for line in f:
                        if line.strip():
                            class_id = int(line.strip().split()[0])
                            if class_id < len(class_counts):
                                class_counts[class_id] += 1
        
        # 计算权重（避免除零错误）
        total = sum(class_counts)
        class_weights = [total / (count + 1e-6) for count in class_counts]
        return class_weights
    
    # 计算类别权重
    class_weights = compute_class_weights('datasets/train/labels')
    print(f"类别权重: {class_weights}")
    
    # 加载最大的YOLOv8模型（使用YOLOv8x提升模型容量）
    model = YOLO('yolov8x.pt')  # 使用最大的预训练模型

    # 高级训练参数配置 - 针对mAP@50 > 0.9优化
    train_args = {
        'data': 'data.yaml',           # 数据集配置文件
        'epochs': 300,                 # 大幅增加训练轮数到300
        'batch': 4,                    # 进一步减小批次大小以适应最大模型
        'imgsz': 1280,                 # 增加图像尺寸到1280，提升小目标检测
        'patience': 150,               # 大幅增加早停耐心值
        'device': '0',                 # 使用GPU设备
        'workers': 2,                  # 进一步减少工作进程数
        'optimizer': 'AdamW',          # 使用AdamW优化器
        'lr0': 0.0005,                 # 进一步降低初始学习率
        'lrf': 0.005,                  # 降低最终学习率
        'momentum': 0.937,             # 标准动量值
        'weight_decay': 0.0005,        # 调整权重衰减
        'warmup_epochs': 10.0,         # 增加热身轮数
        'warmup_momentum': 0.8,        # 热身动量
        'warmup_bias_lr': 0.1,         # 热身偏置学习率
        'box': 7.5,                    # 框损失权重
        'cls': 2.0,                    # 大幅增加分类损失权重
        'dfl': 1.5,                    # DFL损失权重
        'hsv_h': 0.02,                 # 增加图像HSV-Hue增强
        'hsv_s': 0.8,                  # 增加图像HSV-Saturation增强
        'hsv_v': 0.5,                  # 增加图像HSV-Value增强
        'degrees': 15.0,               # 大幅增加图像旋转增强
        'translate': 0.3,              # 大幅增加图像平移增强
        'scale': 0.7,                  # 增加图像缩放范围
        'shear': 8.0,                  # 大幅增加图像剪切增强
        'perspective': 0.001,          # 大幅增加图像透视增强
        'flipud': 0.3,                 # 增加图像上下翻转概率
        'fliplr': 0.7,                 # 增加图像左右翻转概率
        'mosaic': 1.0,                 # 使用最大马赛克增强概率
        'mixup': 0.2,                  # 增加MixUp增强
        'copy_paste': 0.2,             # 增加复制粘贴增强
        'erasing': 0.4,                # 添加随机擦除增强
        'name': 'yolov8x_low_altitude_advanced', # 新的训练运行名称
        'save': True,                  # 保存训练检查点和结果
        'save_period': 5,              # 每5轮保存一次检查点
        'cache': 'ram',                # 使用RAM缓存加速训练
        'single_cls': False,           # 多类别训练
        'verbose': True,               # 详细输出
        'project': 'runs/train',       # 项目保存目录
        'cos_lr': True,                # 使用余弦学习率调度
        'close_mosaic': 15,            # 最后15轮关闭马赛克增强
        'overlap_mask': True,          # 重叠掩码处理
        'mask_ratio': 4,               # 掩码比例
        'dropout': 0.2,                # 增加dropout防止过拟合
        'label_smoothing': 0.1,        # 添加标签平滑
        'nbs': 64,                     # 标准批次大小
        'auto_augment': 'randaugment', # 使用自动增强
        'cutout_fraction': 0.1,        # 添加cutout增强
        'multi_scale': True,           # 启用多尺度训练
        'scale_range': (0.5, 1.5),     # 多尺度范围
    }
    
    # 开始训练
    results = model.train(**train_args)
    
    print("训练完成！")
    print(f"最佳模型保存在: runs/train/{train_args['name']}/weights/best.pt")
    
    return results

if __name__ == '__main__':
    train_yolov8()