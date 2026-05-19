from ultralytics import YOLO
import os
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou
import numpy as np
from collections import defaultdict
import argparse

# 导入自定义损失函数
from custom_losses import FocalLoss, IoUAwareLoss, CombinedLoss, YOLOv8CustomLoss, ClassAwareFocalLoss

# 导入内置数据增强配置
from yolov8_augmentation_config import get_optimized_augmentation_config

class YOLOv8WithCustomLoss:
    """
    YOLOv8 with advanced custom loss functions integration
    通过继承和重写YOLOv8的损失计算来实现自定义损失函数
    针对类别不平衡和小目标检测进行优化
    """
    
    def __init__(self, model_path='yolov8x.pt', data_config='data.yaml'):
        self.model = YOLO(model_path)
        self.data_config = data_config
        
        # 加载数据集配置
        with open(data_config, 'r', encoding="utf-8") as f:
            self.data_info = yaml.safe_load(f)
        
        # 计算类别权重（基于数据集分析结果）
        self.class_weights = self.compute_class_weights()
        
        # 初始化高级自定义损失函数
        # 基于实际评估结果优化参数
        self.yolov8_custom_loss = YOLOv8CustomLoss(
            model=self.model,
            class_weights=self.class_weights,
            alpha=0.25,
            gamma=2.5,          # 从2.0提升到2.5
            iou_weight=2.0      # 从1.5提升到2.0，更关注定位精度
        )
        
        # 类别感知的Focal Loss（针对class_1和class_3优化）
        # 基于实际评估结果优化：class_3检测最困难，需要最高关注
        self.class_aware_focal_loss = ClassAwareFocalLoss(
            class_alphas=[0.25, 0.6, 0.25, 0.7],  # class_3使用最高的alpha=0.7
            gamma=2.5  # 从2.0提升到2.5，更关注难样本
        )
        
        print(f"初始化YOLOv8模型，使用高级自定义损失函数")
        print(f"类别数量: {self.data_info['nc']}")
        print(f"类别名称: {self.data_info['names']}")
        print(f"类别权重: {self.class_weights}")

    def compute_class_weights(self):
        """
        计算类别权重以处理类别不平衡
        基于数据集分析结果，针对class_1和class_3给予更高权重
        优化：进一步增加难分类别的权重
        """
        # 基于数据集分析结果的权重分配
        # class_0: 8.57%, class_1: 35.88%, class_2: 45.09%, class_3: 10.46%
        # 根据实际评估结果调整：class_1和class_3检测困难，需要更高权重
        return [1.0, 0.6, 1.0, 0.5]  # 优化权重分配，class_3获得最高关注

    def custom_loss_function(self, preds, targets):
        """
        高级自定义损失函数实现
        替换YOLOv8默认的损失计算，针对类别不平衡和小目标优化
        
        参数:
            preds: 模型预测输出
            targets: 训练目标
        
        返回:
            total_loss: 总损失
            loss_components: 损失组件字典
        """
        return self.yolov8_custom_loss(preds, targets), {}

    def train_with_custom_loss(self, epochs=400, batch=4, imgsz=1280, **kwargs):
        """
        使用高级自定义损失函数训练YOLOv8模型
        基于实际评估结果优化：mAP50=0.811，class_1和class_3检测困难
        
        参数:
            epochs: 训练轮数（优化为400轮，平衡性能和效率）
            batch: 批次大小
            imgsz: 图像尺寸
            **kwargs: 其他训练参数（会覆盖默认值）
        """
        # 获取优化的数据增强配置
        augmentation_config = get_optimized_augmentation_config()
        
        # 高级训练配置 - 针对类别不平衡和小目标优化
        train_args = {
            'data': self.data_config,
            'epochs': epochs,
            'batch': batch,
            'imgsz': imgsz,
            'device': '0',
            'workers': 4,  # 增加工作进程数
            'optimizer': 'AdamW',
            'lr0': 0.0003,  # 进一步降低学习率
            'lrf': 0.01,    # 调整最终学习率
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 20.0,  # 从15轮增加到20轮
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 8.0,     # 从7.5提升到8.0
            'cls': 3.0,     # 从2.5大幅提升到3.0
            'dfl': 1.5,     # 保持DFL权重
            'hsv_h': augmentation_config['hsv_h'],
            'hsv_s': augmentation_config['hsv_s'],
            'hsv_v': augmentation_config['hsv_v'],
            'degrees': augmentation_config['degrees'],
            'translate': augmentation_config['translate'],
            'scale': augmentation_config['scale'],
            'shear': augmentation_config['shear'],
            'perspective': augmentation_config['perspective'],
            'flipud': augmentation_config['flipud'],
            'fliplr': augmentation_config['fliplr'],
            'mosaic': augmentation_config['mosaic'],
            'mixup': augmentation_config['mixup'],
            'copy_paste': augmentation_config['copy_paste'],
            'name': 'yolov8x_advanced_custom_loss',
            'save': True,
            'save_period': 25,  # 从10轮改为25轮，减少IO开销
            'cache': 'ram',
            'single_cls': False,
            'verbose': True,
            'project': 'runs/train',
            'cos_lr': True,
            'close_mosaic': 25,  # 从20轮增加到25轮
            'overlap_mask': True,
            'mask_ratio': 4,
            'dropout': 0.3,     # 增加dropout防止过拟合
            'nbs': 64,
            'auto_augment': augmentation_config['auto_augment'],
            'label_smoothing': 0.15,  # 增加标签平滑
            'patience': 120,    # 从100轮增加到120轮
            'erasing': augmentation_config['erasing'],
        }
        
        # 先处理用户自定义参数（确保覆盖默认值）
        user_params = {}
        for key, value in kwargs.items():
            if key in train_args:
                old_value = train_args[key]
                train_args[key] = value
                user_params[key] = value
                if old_value != value:
                    print(f"✅ 参数更新: {key} = {old_value} → {value}")
        
        if user_params:
            print("🎯 检测到用户自定义参数:")
            for key, value in user_params.items():
                print(f"   {key}: {value}")
            print()
        
        print("开始优化训练，基于实际评估结果针对性优化...")
        print(f"最终训练参数: {train_args}")
        print(f"优化重点: class_1(mAP50=0.754)和class_3(mAP50=0.666)检测困难")
        print(f"类别权重: {self.class_weights}")
        print(f"损失权重: cls={train_args['cls']}, box={train_args['box']}")
        print(f"图像尺寸: {train_args['imgsz']}")
        
        # 保存原始损失函数
        original_loss_fn = getattr(self.model, 'compute_loss', None)
        
        try:
            # 替换损失函数
            self.model.compute_loss = self.custom_loss_function
            
            # 开始训练
            results = self.model.train(**train_args)
            
            print("训练完成！")
            print(f"最佳模型保存在: runs/train/{train_args['name']}/weights/best.pt")
            
            # 提取并显示关键指标
            if hasattr(results, 'results_dict'):
                final_metrics = {
                    'mAP50': results.results_dict.get('metrics/mAP50(B)', 0),
                    'mAP50-95': results.results_dict.get('metrics/mAP50-95(B)', 0),
                    'precision': results.results_dict.get('metrics/precision(B)', 0),
                    'recall': results.results_dict.get('metrics/recall(B)', 0)
                }
                print(f"最终性能指标: {final_metrics}")
                
                # 性能提升分析
                baseline_map50 = 0.811  # 当前最佳性能
                if final_metrics['mAP50'] > baseline_map50:
                    improvement = (final_metrics['mAP50'] - baseline_map50) * 100
                    print(f"性能提升: +{improvement:.2f}%")
                    if final_metrics['mAP50'] > 0.85:
                        print("🎉 达到优化目标！")
                    else:
                        print("📈 有提升，建议继续优化")
                else:
                    print("⚠️  性能未达预期，建议调整参数")
            
            return results
            
        except Exception as e:
            print(f"训练过程中出现错误: {e}")
            raise
        finally:
            # 恢复原始损失函数
            if original_loss_fn is not None:
                self.model.compute_loss = original_loss_fn

def main():
    """主函数：使用高级自定义损失函数训练YOLOv8模型"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='YOLOv8自定义损失函数训练')
    parser.add_argument('--epochs', type=int, default=400, help='训练轮数')
    parser.add_argument('--batch', type=int, default=4, help='批次大小')
    parser.add_argument('--imgsz', type=int, default=1280, help='图像尺寸')
    parser.add_argument('--model', type=str, default='yolov8x.pt', help='模型路径')
    parser.add_argument('--data', type=str, default='data.yaml', help='数据配置文件')
    parser.add_argument('--device', type=str, default='0', help='训练设备')
    
    args = parser.parse_args()
    
    print("🎯 命令行参数解析结果:")
    print(f"   epochs: {args.epochs}")
    print(f"   batch: {args.batch}")
    print(f"   imgsz: {args.imgsz}")
    print(f"   model: {args.model}")
    print(f"   data: {args.data}")
    print(f"   device: {args.device}")
    print()
    
    # 初始化自定义训练器
    trainer = YOLOv8WithCustomLoss(
        model_path=args.model,
        data_config=args.data
    )
    
    # 开始优化训练
    results = trainer.train_with_custom_loss(
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device
    )
    
    return results

if __name__ == '__main__':
    main()

# 新增便捷函数用于快速启动优化训练
def train_optimized_model():
    """
    快速启动优化训练的便捷函数
    使用：from train_yolov8_custom_loss import train_optimized_model
         train_optimized_model()
    """
    return main()

def continue_training_from_checkpoint(checkpoint_path, additional_epochs=100):
    """
    从检查点继续训练的函数
    参数:
        checkpoint_path: 检查点路径
        additional_epochs: 额外训练轮数
    """
    try:
        print(f"从检查点继续训练: {checkpoint_path}")
        print(f"额外训练轮数: {additional_epochs}")
        
        # 初始化训练器
        trainer = YOLOv8WithCustomLoss(
            model_path=checkpoint_path,  # 从检查点开始
            data_config='data.yaml'
        )
        
        # 继续训练
        results = trainer.train_with_custom_loss(
            epochs=additional_epochs,
            batch=4,
            imgsz=1280,
            name='yolov8x_continued_training'
        )
        
        return results
        
    except Exception as e:
        print(f"继续训练失败: {e}")
        raise