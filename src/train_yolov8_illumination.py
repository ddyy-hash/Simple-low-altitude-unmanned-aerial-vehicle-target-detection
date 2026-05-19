#!/usr/bin/env python3
"""
YOLOv8 光照不变增强训练脚本 (重构版)
使用优雅的集成方案，保留所有Ultralytics框架功能
"""

import os
import sys
import yaml
import torch
import argparse
import csv
from pathlib import Path
from typing import Dict, Any, Optional

# 导入Ultralytics YOLO
from ultralytics import YOLO

# 导入自定义模块
from illumination_integrator import IlluminationDetectionTrainer, create_illumination_trainer, CSVLogger
from custom_losses import YOLOv8CustomLoss, ClassAwareFocalLoss
from illumination_core import IlluminationInvariantModule, SimpleIlluminationInvariantModule, IlluminationInvariantLoss
from yolov8_augmentation_config import get_optimized_augmentation_config


class YOLOv8IlluminationTrainer:
    """
    YOLOv8 光照不变增强训练器 (重构版)
    使用优雅集成方案，保留所有Ultralytics框架功能
    """
    
    def __init__(self,
                 model_path: str = 'yolov8x.pt',
                 data_config: str = 'data.yaml',
                 illumination_config: str = 'illumination_config.yaml',
                 training_phase: int = 2,
                 pretrained_illumination: Optional[str] = None):
        """
        初始化训练器
        
        Args:
            model_path: 预训练模型路径
            data_config: 数据配置文件路径
            illumination_config: 光照模块配置文件路径
        """
        self.model_path = model_path
        self.data_config = data_config
        self.illumination_config = illumination_config
        self.training_phase = training_phase
        self.pretrained_illumination = pretrained_illumination
        
        # 加载配置
        self._load_configs()
        
        # 初始化模型
        self._init_model()
        
        # 初始化损失函数
        self._init_loss_functions()
        
        # 初始化损失历史记录
        self.loss_history = {
            'total_loss': [],
            'detection_loss': [],
            'illumination_loss': [],
            'sparse_loss': [],
            'smooth_loss': []
        }
        self.epoch_losses = []
        
        print(f"🎯 YOLOv8光照增强训练器初始化完成")
        print(f"   模型: {model_path}")
        print(f"   类别数: {self.data_info['nc']}")
        print(f"   光照模块类型: {self.illumination_module.__class__.__name__}")
        print(f"   训练阶段: {training_phase}")
        if pretrained_illumination:
            print(f"   预训练光照模块: {pretrained_illumination}")
        
    def _load_configs(self):
        """加载配置文件"""
        # 加载数据配置
        with open(self.data_config, 'r', encoding='utf-8') as f:
            self.data_info = yaml.safe_load(f)
        
        # 加载光照配置
        with open(self.illumination_config, 'r', encoding='utf-8') as f:
            self.illumination_cfg = yaml.safe_load(f)
            
        print(f"✅ 配置文件加载完成")
        
    def _init_model(self):
        """初始化模型"""
        # 加载YOLO模型
        self.yolo_model = YOLO(self.model_path)
        
        # 初始化光照模块
        module_type = self.illumination_cfg['illumination_module']['module_type']
        if module_type == "IlluminationInvariantModule":
            self.illumination_module = IlluminationInvariantModule()
        elif module_type == "SimpleIlluminationInvariantModule":
            self.illumination_module = SimpleIlluminationInvariantModule()
        else:
            raise ValueError(f"不支持的光照模块类型: {module_type}")
            
        # 将光照模块移动到与YOLO模型相同的设备
        self.device = next(self.yolo_model.model.parameters()).device
        self.illumination_module = self.illumination_module.to(self.device)
        
        print(f"✅ 模型初始化完成")
        print(f"   YOLO参数量: {sum(p.numel() for p in self.yolo_model.model.parameters()):,}")
        print(f"   光照模块参数量: {sum(p.numel() for p in self.illumination_module.parameters()):,}")
        
    def _init_loss_functions(self):
        """初始化损失函数"""
        # 计算类别权重
        self.class_weights = self._compute_class_weights()
        
        # 初始化YOLO自定义损失
        self.detection_loss_fn = YOLOv8CustomLoss(
            model=self.yolo_model.model,
            class_weights=self.class_weights,
            alpha=0.25,
            gamma=2.5,
            iou_weight=2.0
        )
        
        # 初始化光照损失
        loss_params = self.illumination_cfg['illumination_module']['loss_params']
        self.illumination_loss_fn = IlluminationInvariantLoss(
            lambda_sparse=loss_params['lambda_sparse'],
            lambda_smooth=loss_params['lambda_smooth']
        )
        
        # 获取损失权重
        training_cfg = self.illumination_cfg['illumination_module']['training']
        self.detection_weight = training_cfg['detection_weight']
        self.illumination_weight = training_cfg['illumination_weight']
        
        print(f"✅ 损失函数初始化完成")
        print(f"   检测损失权重: {self.detection_weight}")
        print(f"   光照损失权重: {self.illumination_weight}")
        print(f"   稀疏性权重: {loss_params['lambda_sparse']}")
        print(f"   平滑性权重: {loss_params['lambda_smooth']}")
        
    def _compute_class_weights(self):
        """
        计算类别权重以处理类别不平衡
        基于数据集分析结果优化
        """
        # 基于数据集分析结果的权重分配
        # class_0: 8.57%, class_1: 35.88%, class_2: 45.09%, class_3: 10.46%
        # 根据实际评估结果调整：class_1和class_3检测困难，需要更高权重
        return [1.0, 0.6, 1.0, 0.5]  # 优化权重分配，class_3获得最高关注
        
    def train(self,
              epochs: int = 400,
              batch: int = 4,
              imgsz: int = 1280,
              device: str = '0',
              **kwargs) -> Dict[str, Any]:
        """
        训练模型 - 使用新的集成方案
        
        Args:
            epochs: 训练轮数
            batch: 批次大小
            imgsz: 图像尺寸
            device: 训练设备
            **kwargs: 其他训练参数
            
        Returns:
            训练结果字典
        """
        # 获取优化的数据增强配置
        augmentation_config = get_optimized_augmentation_config()
        
        # 基础训练配置
        train_args = {
            'data': self.data_config,
            'epochs': epochs,
            'batch': batch,
            'imgsz': imgsz,
            'device': device,
            'workers': 4,
            'optimizer': 'AdamW',
            'lr0': 0.0003,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 20.0,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 8.0,
            'cls': 3.0,
            'dfl': 1.5,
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
            'name': kwargs.get('name', 'yolov8x_illumination_enhanced'),
            'save': True,
            'save_period': 25,
            'cache': 'ram',
            'single_cls': False,
            'verbose': True,
            'project': 'runs/train',
            'cos_lr': True,
            'close_mosaic': 25,
            'overlap_mask': True,
            'mask_ratio': 4,
            'dropout': 0.3,
            'nbs': 64,
            'auto_augment': augmentation_config['auto_augment'],
            'label_smoothing': 0.15,
            'patience': 120,
            'erasing': augmentation_config['erasing'],
        }
        
        # 处理用户自定义参数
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
            
        # 打印训练配置
        print("🚀 开始光照增强训练...")
        print(f"训练配置: {train_args}")
        print(f"光照模块: {self.illumination_module.__class__.__name__}")
        print(f"损失权重 - 检测: {self.detection_weight}, 光照: {self.illumination_weight}")
        
        # 存储当前损失值用于日志记录
        self.current_losses = {
            'total_loss': 0.0,
            'detection_loss': 0.0,
            'illumination_loss': 0.0,
            'sparse_loss': 0.0,
            'smooth_loss': 0.0
        }
        
        # 🎯 存储损失值的临时变量
        self._illumination_loss_value = None
        self._sparse_loss_value = None
        self._smooth_loss_value = None
        
        # 🎯 设置训练阶段（关键：传递给集成器进行梯度隔离）
        self.training_phase = getattr(self, 'training_phase', 2)  # 默认为阶段2
        
        print(f"🎯 当前训练阶段: {self.training_phase}")
        if self.training_phase == 2:
            print("🔧 阶段2：启用梯度隔离机制 (detach)")
            print("   - 检测损失 → YOLO模型")
            print("   - 光照损失 → 光照模块 (独立优化)")
            print("   - 10%静态增强效果保留")
        
        # 🎯 创建CSV日志记录器（确保不被YOLO框架覆盖）
        log_dir = f"runs/train/{train_args['name']}"
        csv_logger = CSVLogger(log_dir)
        
        try:
            # 🎯 使用新的集成方案
            print("🎯 初始化光照增强训练器...")
            illumination_trainer = create_illumination_trainer(
                illumination_trainer=self,
                cfg=train_args,
                overrides={'data': self.data_config}
            )
            
            # 🎯 关键：将训练阶段信息传递给光照模块
            setattr(self.illumination_module, 'training_phase', self.training_phase)
            print(f"✅ 训练阶段信息已传递到光照模块: {self.training_phase}")
            
            # 开始训练 - 使用CSV日志记录器的上下文管理器
            with csv_logger:
                # 将CSV日志记录器连接到训练器
                illumination_trainer.set_csv_logger(csv_logger)
                
                # 🛡️ 添加梯度裁剪回调
                def gradient_clipping_callback(trainer):
                    """梯度裁剪回调函数"""
                    if hasattr(trainer, 'optimizer') and trainer.optimizer is not None:
                        # 梯度裁剪，max_norm=1.0防止梯度爆炸
                        torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), max_norm=1.0)
                
                # 注册梯度裁剪回调
                if hasattr(self.yolo_model, 'add_callback'):
                    self.yolo_model.add_callback('on_train_batch_end', gradient_clipping_callback)
                    print("✅ 梯度裁剪回调已注册")
                
                results = illumination_trainer.train()
            
            print("✅ 训练完成！")
            print(f"最佳模型保存在: runs/train/{train_args['name']}/weights/best.pt")
            print(f"CSV日志保存在: {csv_logger.get_csv_path()}")
            
            # 保存最终的光照模块权重
            illumination_weights_path = f"runs/train/{train_args['name']}/weights/illumination_module_final.pt"
            torch.save(self.illumination_module.state_dict(), illumination_weights_path)
            print(f"✅ 最终光照模块权重保存在: {illumination_weights_path}")
            
            # 保存完整的损失历史
            loss_history_path = f"runs/train/{train_args['name']}/loss_history.pt"
            torch.save(self.loss_history, loss_history_path)
            print(f"损失历史保存在: {loss_history_path}")
            
            # 打印训练总结
            print("\n📈 训练完成总结:")
            print(f"   总训练轮数: {len(self.epoch_losses)}")
            if self.epoch_losses:
                final_losses = self.epoch_losses[-1]
                print(f"   最终总损失: {final_losses['total_loss']:.4f}")
                print(f"   最终检测损失: {final_losses['detection_loss']:.4f}")
                print(f"   最终光照损失: {final_losses['illumination_loss']:.4f}")
            
            return results
            
        except Exception as e:
            print(f"❌ 训练过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            raise
                
    def validate(self, data: Optional[str] = None, **kwargs):
        """
        验证模型
        
        Args:
            data: 验证数据集路径
            **kwargs: 其他验证参数
            
        Returns:
            验证结果
        """
        if data is None:
            data = self.data_config
            
        val_args = {
            'data': data,
            'batch': 4,
            'imgsz': 1280,
            'device': '0',
            'verbose': True,
            'save_json': True,
            'project': 'runs/val',
            'name': 'illumination_enhanced_validation'
        }
        
        # 更新用户参数
        val_args.update(kwargs)
        
        print(f"开始验证: {val_args}")
        
        # 验证时使用原始YOLO模型，不包装（因为推理不需要光照归一化）
        results = self.yolo_model.val(**val_args)
        return results


def main():
    """主函数：命令行接口"""
    parser = argparse.ArgumentParser(
        description='YOLOv8 光照不变增强训练',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 基础训练
  python train_yolov8_illumination.py --model yolov8x.pt --data data.yaml
  
  # 自定义参数
  python train_yolov8_illumination.py --epochs 500 --batch 6 --imgsz 1280 --device 0
  
  # 使用简化光照模块
  python train_yolov8_illumination.py --illumination-config simplified_illumination_config.yaml
        '''
    )
    
    parser.add_argument('--model', type=str, default='yolov8x.pt', 
                       help='预训练模型路径 (默认: yolov8x.pt)')
    parser.add_argument('--data', type=str, default='data.yaml',
                       help='数据配置文件路径 (默认: data.yaml)')
    parser.add_argument('--illumination-config', type=str, default='illumination_config.yaml',
                       help='光照模块配置文件路径 (默认: illumination_config.yaml)')
    parser.add_argument('--epochs', type=int, default=400,
                       help='训练轮数 (默认: 400)')
    parser.add_argument('--batch', type=int, default=4,
                       help='批次大小 (默认: 4)')
    parser.add_argument('--imgsz', type=int, default=1280,
                       help='图像尺寸 (默认: 1280)')
    parser.add_argument('--device', type=str, default='0',
                       help='训练设备 (默认: 0)')
    parser.add_argument('--name', type=str, default='yolov8x_illumination',
                       help='训练名称 (默认: yolov8x_illumination)')
    parser.add_argument('--validate', action='store_true',
                       help='仅验证模式')
    
    args = parser.parse_args()
    
    print("🎯 命令行参数解析结果:")
    for arg, value in vars(args).items():
        print(f"   {arg}: {value}")
    print()
    
    # 初始化训练器
    trainer = YOLOv8IlluminationTrainer(
        model_path=args.model,
        data_config=args.data,
        illumination_config=args.illumination_config
    )
    
    if args.validate:
        # 验证模式
        print("🔍 进入验证模式...")
        results = trainer.validate()
        print(f"验证完成: {results}")
    else:
        # 训练模式
        print("🚀 开始训练...")
        results = trainer.train(
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            name=args.name
        )
        
        print("✅ 训练流程完成！")


# 便捷函数
def train_illumination_enhanced_model(
    model_path: str = 'yolov8x.pt',
    data_config: str = 'data.yaml',
    epochs: int = 400,
    batch: int = 4,
    imgsz: int = 1280,
    device: str = '0'
) -> Dict[str, Any]:
    """
    快速启动光照增强训练的便捷函数
    
    Args:
        model_path: 模型路径
        data_config: 数据配置
        epochs: 训练轮数
        batch: 批次大小
        imgsz: 图像尺寸
        device: 设备
        
    Returns:
        训练结果
    """
    trainer = YOLOv8IlluminationTrainer(
        model_path=model_path,
        data_config=data_config
    )
    
    return trainer.train(
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device
    )


if __name__ == '__main__':
    main()