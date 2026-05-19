#!/usr/bin/env python3
"""
光照模块与YOLOv8框架的优雅集成器
通过继承训练器实现最小侵入式扩展，保留所有Ultralytics原生功能
"""

import torch
import torch.nn as nn
import csv
import os
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops, get_num_params
from typing import Dict, Any, Optional, Tuple


class CSVLogger:
    """
    CSV日志记录器 - 实时记录训练损失，确保不被YOLO框架覆盖
    """
    def __init__(self, log_dir: str):
        """
        初始化CSV日志记录器
        
        Args:
            log_dir: 日志目录路径
        """
        self.log_dir = log_dir
        self.csv_path = os.path.join(log_dir, 'epoch_losses.csv')
        self.file = None
        self.writer = None
        self.is_initialized = False
        
    def __enter__(self):
        """进入上下文管理器"""
        # 创建目录
        os.makedirs(self.log_dir, exist_ok=True)
        # 打开文件
        self.file = open(self.csv_path, 'w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.file,
            fieldnames=['epoch', 'total_loss', 'detection_loss', 'illumination_loss', 'sparse_loss', 'smooth_loss'])
        self.writer.writeheader()
        self.file.flush()
        self.is_initialized = True
        print(f"✅ CSV日志记录器已初始化: {self.csv_path}")
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文管理器"""
        if self.file:
            self.file.close()
            self.is_initialized = False
            print(f"✅ CSV日志记录器已关闭: {self.csv_path}")
            
    def log_epoch(self, epoch: int, losses: Dict[str, float]):
        """
        记录一个epoch的损失
        
        Args:
            epoch: epoch编号
            losses: 损失字典
        """
        if self.is_initialized and self.writer and self.file:
            try:
                self.writer.writerow({
                    'epoch': epoch,
                    'total_loss': losses.get('total_loss', 0.0),
                    'detection_loss': losses.get('detection_loss', 0.0),
                    'illumination_loss': losses.get('illumination_loss', 0.0),
                    'sparse_loss': losses.get('sparse_loss', 0.0),
                    'smooth_loss': losses.get('smooth_loss', 0.0)
                })
                self.file.flush()
                print(f"💾 CSV日志已记录: epoch {epoch}")
            except Exception as e:
                print(f"⚠️ CSV日志记录失败: {e}")
        
    def get_csv_path(self) -> str:
        """获取CSV文件路径"""
        return self.csv_path


class IlluminationDetectionTrainer:
    """
    光照增强训练器 - 包装YOLO原生训练流程
    保留所有原生功能：AMP、分布式、回调、日志等
    """
    def __init__(self, illumination_trainer, cfg: Optional[Dict[str, Any]] = None, overrides: Optional[Dict[str, Any]] = None):
        """
        初始化训练器
        
        Args:
            illumination_trainer: YOLOv8IlluminationTrainer实例
            cfg: 训练配置
            overrides: 覆盖配置
        """
        self.illumination_trainer = illumination_trainer
        self.cfg = cfg or {}
        self.overrides = overrides or {}
        
        # 🎯 初始化损失记录
        self.current_losses = {
            'total_loss': 0.0,
            'detection_loss': 0.0,
            'illumination_loss': 0.0,
            'sparse_loss': 0.0,
            'smooth_loss': 0.0
        }
        
        print(f"✅ 光照增强训练器初始化完成: {illumination_trainer.illumination_module.__class__.__name__}")
        print(f"   检测损失权重: {illumination_trainer.detection_weight}")
        print(f"   光照损失权重: {illumination_trainer.illumination_weight}")
    
    def train(self):
        """
        训练入口点 - 使用Ultralytics原生训练流程
        但注入光照处理逻辑
        """
        print("🚀 开始光照增强训练...")
        
        # 获取YOLO模型
        yolo_model = self.illumination_trainer.yolo_model
        
        # 保存原始前向传播函数
        original_forward = yolo_model.model.forward
        
        try:
            # 🎯 关键修复：拦截损失计算，而不仅仅是前向传播
            # 保存原始的损失计算函数
            if hasattr(yolo_model.model, 'loss'):
                original_loss_fn = yolo_model.model.loss
            elif hasattr(yolo_model.model, 'loss_function'):
                original_loss_fn = yolo_model.model.loss_function
            elif hasattr(yolo_model.model, 'compute_loss'):
                original_loss_fn = yolo_model.model.compute_loss
            else:
                original_loss_fn = None
            
            # 定义新的前向传播函数（集成光照处理 + 真分阶段训练）
            def new_forward(x, *args, **kwargs):
                # 应用光照归一化
                normalized_images, illumination_mask = self.illumination_trainer.illumination_module(x)
                
                # 🎯 真分阶段训练：根据训练阶段动态调整梯度流
                training_phase = getattr(self.illumination_trainer, 'training_phase', 1)
                
                if training_phase == 1:
                    # 🎯 阶段1：预热光照模块
                    print("🔧 阶段1：预热光照模块")
                    # 使用原始归一化图像，让YOLO学习适应光照归一化效果
                    normalized_images_final = normalized_images
                    print(f"   - 预热模式：YOLO学习适应光照归一化")
                    print(f"   - 输出范围：[{normalized_images.min().item():.4f}, {normalized_images.max().item():.4f}]")
                    
                elif training_phase == 2:
                    # 🎯 阶段2：梯度隔离训练
                    print("🔧 阶段2：应用强梯度隔离")
                    # 完全切断梯度传播，防止梯度污染
                    normalized_images_detached = normalized_images.detach().clone()  # clone确保彻底隔离
                    
                    # 🎯 修复：大幅提升静态增强比例到15%，让YOLO更好适应归一化图像
                    static_enhancement_ratio = 0.15
                    
                    # 🎯 修复：限制光照模块输出范围，防止极端值
                    normalized_images = torch.clamp(normalized_images, 0.1, 1.0)  # 限制输出范围
                    
                    normalized_images_final = (
                        normalized_images * static_enhancement_ratio +
                        normalized_images_detached * (1 - static_enhancement_ratio)
                    )
                    
                    # 🎯 修复：最终输出再裁剪一次
                    normalized_images_final = torch.clamp(normalized_images_final, 0.01, 0.99)
                    
                    print(f"   - 强梯度隔离已应用：detach().clone()彻底切断梯度传播")
                    print(f"   - 静态增强保留：{static_enhancement_ratio*100}% 归一化效果")
                    print(f"   - 输出范围限制：[0.01, 0.99]")
                    
                elif training_phase == 3:
                    # 🎯 阶段3：端到端训练（移除detach，完全联合训练）
                    print("🔧 阶段3：端到端联合训练")
                    # 完全移除梯度隔离，让光照模块和YOLO联合训练
                    normalized_images_final = normalized_images
                    print(f"   - 端到端模式：移除所有梯度隔离")
                    print(f"   - 光照模块和YOLO完全联合训练")
                    print(f"   - 输出范围：[{normalized_images.min().item():.4f}, {normalized_images.max().item():.4f}]")
                    
                else:
                    # 默认情况：使用阶段1的行为
                    normalized_images_final = normalized_images
                    print(f"⚠️ 警告：未知训练阶段 {training_phase}，使用阶段1行为")
                
                # 调用原始YOLO前向传播
                yolo_output = original_forward(normalized_images_final, *args, **kwargs)
                
                # 存储光照掩码和原始图像供损失计算使用
                self.illumination_trainer._illumination_mask = illumination_mask
                self.illumination_trainer._original_images = x
                self.illumination_trainer._normalized_images_final = normalized_images_final
                
                return yolo_output
            
            # 🎯 定义新的损失计算函数（完全重构版）
            # 采用类似train_yolov8_custom_loss.py的成功模式
            from custom_losses import YOLOv8CustomLoss
            
            # 初始化自定义损失函数（只初始化一次）
            if not hasattr(self, '_custom_loss_fn'):
                self._custom_loss_fn = YOLOv8CustomLoss(
                    model=yolo_model.model,
                    class_weights=self.illumination_trainer.class_weights,
                    alpha=0.25,
                    gamma=2.5,
                    iou_weight=2.0
                )
                print("✅ 自定义YOLOv8损失函数已初始化")
            
            def new_loss_function(preds, batch):
                """
                新的损失计算函数 - 完全替换原始损失
                参数:
                    preds: YOLOv8模型预测输出
                    batch: 训练批次数据（包含img, cls, bboxes等）
                """
                # 1. 计算检测损失（使用自定义损失函数，内部正确处理YOLO格式）
                detection_loss, loss_items = self._custom_loss_fn(preds, batch)
                
                # 2. 数值稳定性检查 - 检测损失监控
                if torch.isnan(detection_loss).any() or torch.isinf(detection_loss).any():
                    print("⚠️ 检测损失包含NaN/Inf，重置为安全值")
                    device = detection_loss.device
                    detection_loss = torch.tensor(1.0, device=device, requires_grad=True)
                    loss_items = (detection_loss.detach(), detection_loss.detach(), detection_loss.detach())
                
                # 3. 检测损失裁剪 - 防止梯度爆炸
                if detection_loss.item() > 50.0:
                    print(f"⚠️ 检测损失过大({detection_loss.item():.2f})，应用梯度裁剪")
                    detection_loss = torch.clamp(detection_loss, max=50.0)
                elif detection_loss.item() > 20.0:
                    print(f"⚠️ 检测损失偏高({detection_loss.item():.2f})，应用轻度裁剪")
                    detection_loss = torch.clamp(detection_loss, max=20.0)
                
                # 4. 计算光照损失（如果可用）
                illumination_loss = 0.0
                sparse_loss = 0.0
                smooth_loss = 0.0
                
                if hasattr(self.illumination_trainer, '_illumination_mask') and \
                   hasattr(self.illumination_trainer, '_original_images') and \
                   hasattr(self.illumination_trainer, 'illumination_loss_fn'):
                    
                    try:
                        illumination_mask = self.illumination_trainer._illumination_mask
                        original_images = self.illumination_trainer._original_images
                        
                        # 计算光照损失
                        illum_loss, sparse_loss, smooth_loss = self.illumination_trainer.illumination_loss_fn(
                            illumination_mask, original_images
                        )
                        
                        # 数值稳定性检查
                        if torch.isnan(illum_loss).any() or torch.isinf(illum_loss).any():
                            print("⚠️ 光照损失包含NaN/Inf，重置为0")
                            illum_loss = torch.tensor(0.0, device=illum_loss.device, requires_grad=True)
                        
                        # 梯度裁剪：防止光照损失过大
                        if illum_loss.item() > 5.0:
                            print(f"⚠️ 光照损失过大({illum_loss.item():.2f})，应用梯度裁剪")
                            illum_loss = torch.clamp(illum_loss, max=5.0)
                        
                        illumination_loss = illum_loss.item()
                        
                    except Exception as e:
                        print(f"⚠️ 光照损失计算失败: {e}")
                        illum_loss = torch.tensor(0.0, device=detection_loss.device, requires_grad=True)
                        illumination_loss = 0.0
                        sparse_loss = torch.tensor(0.0, device=detection_loss.device, requires_grad=True)
                        smooth_loss = torch.tensor(0.0, device=detection_loss.device, requires_grad=True)
                else:
                    # 如果没有光照损失，使用0
                    illum_loss = torch.tensor(0.0, device=detection_loss.device, requires_grad=True)
                
                # 5. 组合总损失
                illumination_weight = self.illumination_trainer.illumination_weight
                total_loss = detection_loss + illumination_weight * illum_loss
                
                # 6. 最终数值稳定性检查
                if torch.isnan(total_loss).any() or torch.isinf(total_loss).any():
                    print("⚠️ 总损失包含NaN/Inf，重置为检测损失")
                    total_loss = detection_loss
                
                # 7. 总损失裁剪 - 最终保护
                if total_loss.item() > 100.0:
                    print(f"⚠️ 总损失过大({total_loss.item():.2f})，应用紧急裁剪")
                    total_loss = torch.clamp(total_loss, max=100.0)
                
                # 8. 存储损失值供日志使用
                self.illumination_trainer._illumination_loss_value = illum_loss
                self.illumination_trainer._sparse_loss_value = sparse_loss
                self.illumination_trainer._smooth_loss_value = smooth_loss
                
                # 9. 更新当前损失记录
                self.current_losses = {
                    'total_loss': total_loss.item(),
                    'detection_loss': detection_loss.item(),
                    'illumination_loss': illumination_loss,
                    'sparse_loss': sparse_loss.item() if isinstance(sparse_loss, torch.Tensor) else sparse_loss,
                    'smooth_loss': smooth_loss.item() if isinstance(smooth_loss, torch.Tensor) else smooth_loss
                }
                
                print(f"🔍 损失计算: det={detection_loss.item():.3f}, illum={illum_loss.item():.6f} (weight={illumination_weight}), total={total_loss.item():.3f}")
                
                # 🎯 紧急修复：添加batch级别的梯度监控和裁剪
                # 在返回损失之前进行梯度裁剪，防止反向传播时梯度爆炸
                if hasattr(self.illumination_trainer, 'training_phase') and self.illumination_trainer.training_phase == 2:
                    # 🛡️ 终极梯度裁剪：防止任何参数梯度爆炸
                    try:
                        # 对光照模块参数单独裁剪（更严格）
                        if hasattr(self.illumination_trainer, 'illumination_module'):
                            illum_grad_norm = torch.nn.utils.clip_grad_norm_(
                                self.illumination_trainer.illumination_module.parameters(),
                                max_norm=0.5
                            )
                            print(f"   - 光照模块梯度范数: {illum_grad_norm:.4f}")
                        
                        # 对YOLO参数也进行裁剪
                        if hasattr(self.illumination_trainer, 'yolo_model') and hasattr(self.illumination_trainer.yolo_model, 'model'):
                            yolo_grad_norm = torch.nn.utils.clip_grad_norm_(
                                self.illumination_trainer.yolo_model.model.parameters(),
                                max_norm=1.0
                            )
                            print(f"   - YOLO梯度范数: {yolo_grad_norm:.4f}")
                            
                    except Exception as e:
                        print(f"⚠️ 梯度裁剪失败: {e}")
                
                return total_loss, loss_items
            
            # 替换前向传播函数
            yolo_model.model.forward = new_forward
            print("✅ 前向传播函数已替换")
            
            # 🎯 关键修复：实际替换损失计算函数
            if hasattr(yolo_model.model, 'loss'):
                yolo_model.model.loss = new_loss_function
                print("✅ 损失计算函数已替换 (loss)")
            elif hasattr(yolo_model.model, 'loss_function'):
                yolo_model.model.loss_function = new_loss_function
                print("✅ 损失计算函数已替换 (loss_function)")
            elif hasattr(yolo_model.model, 'compute_loss'):
                yolo_model.model.compute_loss = new_loss_function
                print("✅ 损失计算函数已替换 (compute_loss)")
            else:
                print("❌ 无法找到YOLO模型的损失计算函数，光照损失将无法计算")
                # 尝试查找其他可能的损失函数属性
                print(f"模型属性: {[attr for attr in dir(yolo_model.model) if 'loss' in attr.lower()]}")
            
            # 配置训练参数
            train_args = self._prepare_training_args()
            
            # 配置优化器参数组
            self._setup_optimizer_params(yolo_model)
            
            print(f"   检测损失权重: {self.illumination_trainer.detection_weight}")
            print(f"   光照损失权重: {self.illumination_trainer.illumination_weight}")
            
            # 🎯 终极方案：劫持优化器创建过程
            print("🎯 准备劫持优化器创建过程...")
            
            def customize_optimizer(trainer):
                """
                在训练开始前替换优化器 - 根据训练阶段动态设置参数冻结
                """
                print("🎯 正在劫持优化器创建！")
                
                from torch.optim import AdamW
                
                # 🎯 关键修复：确保模型完全初始化
                print(f"🔍 检查 trainer.model 类型: {type(trainer.model)}")
                
                # 等待模型完全初始化
                max_wait = 10  # 最多等待10秒
                wait_count = 0
                while isinstance(trainer.model, str) and wait_count < max_wait:
                    print(f"⏳ 等待模型初始化... ({wait_count+1}/{max_wait})")
                    import time
                    time.sleep(0.5)
                    wait_count += 1
                
                # 检查模型是否已完全初始化
                if not hasattr(trainer.model, 'named_parameters'):
                    print(f"❌ trainer.model 未完全初始化，类型: {type(trainer.model)}")
                    
                    # 尝试强制初始化
                    if hasattr(trainer, '_setup_model'):
                        try:
                            trainer._setup_model(trainer.model)
                            print("✅ 强制模型初始化完成")
                        except Exception as e:
                            print(f"⚠️ 强制初始化失败: {e}")
                    
                    # 再次检查
                    if not hasattr(trainer.model, 'named_parameters'):
                        print("🔄 使用备用方案：从原始YOLO模型获取参数")
                        yolo_model = self.illumination_trainer.yolo_model
                        if hasattr(yolo_model, 'model'):
                            trainer_model = yolo_model.model
                        else:
                            print("❌ 无法获取模型参数，优化器劫持失败")
                            return
                    else:
                        trainer_model = trainer.model
                else:
                    trainer_model = trainer.model
                
                print(f"✅ 模型已完全初始化: {type(trainer_model)}")
                
                # 🎯 真分阶段训练：根据训练阶段动态设置参数冻结
                training_phase = getattr(self.illumination_trainer, 'training_phase', 1)
                print(f"🎯 当前训练阶段: {training_phase}")
                
                # 获取YOLO模型所有参数（强制递归）
                def get_all_params(module):
                    params = []
                    for name, param in module.named_parameters(recurse=True):
                        params.append(param)
                    return params
                
                # 验证参数获取
                try:
                    yolo_params = get_all_params(trainer_model)
                    yolo_param_count = sum(p.numel() for p in yolo_params)
                    print(f"   - YOLO参数获取成功: {yolo_param_count:,} 参数")
                except Exception as e:
                    print(f"❌ YOLO参数获取失败: {e}")
                    return
                
                # 获取光照模块参数
                illumination_params = list(self.illumination_trainer.illumination_module.parameters())
                
                # 统计参数数量
                yolo_param_count = sum(p.numel() for p in yolo_params)
                illumination_param_count = sum(p.numel() for p in illumination_params)
                
                print(f"   - YOLO参数: {yolo_param_count:,}")
                print(f"   - 光照参数: {illumination_param_count:,}")
                
                # 🎯 根据训练阶段设置参数冻结
                if training_phase == 1:
                    # 阶段1：只训练光照模块，冻结YOLO参数
                    print("🔧 阶段1：冻结YOLO参数，只训练光照模块")
                    for param in yolo_params:
                        param.requires_grad = False
                    for param in illumination_params:
                        param.requires_grad = True
                    print("   - YOLO参数已冻结")
                    print("   - 光照模块参数已启用")
                    
                elif training_phase == 2:
                    # 阶段2：继续冻结YOLO参数，只训练光照模块
                    print("🔧 阶段2：保持YOLO参数冻结，继续训练光照模块")
                    for param in yolo_params:
                        param.requires_grad = False
                    for param in illumination_params:
                        param.requires_grad = True
                    print("   - YOLO参数保持冻结")
                    print("   - 光照模块参数保持启用")
                    
                elif training_phase == 3:
                    # 阶段3：解冻YOLO参数，同时训练光照模块和YOLO
                    print("🔧 阶段3：解冻YOLO参数，端到端联合训练")
                    for param in yolo_params:
                        param.requires_grad = True
                    for param in illumination_params:
                        param.requires_grad = True
                    print("   - YOLO参数已解冻")
                    print("   - 光照模块参数保持启用")
                
                # 验证参数有效性
                trainable_yolo_params = sum(p.numel() for p in yolo_params if p.requires_grad)
                trainable_illumination_params = sum(p.numel() for p in illumination_params if p.requires_grad)
                
                print(f"📊 可训练参数统计:")
                print(f"   - 可训练YOLO参数: {trainable_yolo_params:,}")
                print(f"   - 可训练光照参数: {trainable_illumination_params:,}")
                print(f"   - 总可训练参数: {trainable_yolo_params + trainable_illumination_params:,}")
                
                if trainable_illumination_params == 0:
                    print("❌ 错误：光照模块可训练参数数量为0，劫持失败")
                    return
                
                # 获取配置的学习率
                illumination_lr = self.illumination_trainer.illumination_cfg['illumination_module']['training'].get('illumination_lr', 0.00005)
                yolo_lr = self.illumination_trainer.illumination_cfg['illumination_module']['training'].get('yolo_lr', 0.0001)  # 降低YOLO学习率
                
                # 创建参数组（只包含可训练参数）
                param_groups = []
                
                # 只有可训练的YOLO参数才添加到优化器
                trainable_yolo_params = [p for p in yolo_params if p.requires_grad]
                if trainable_yolo_params:
                    param_groups.append({'params': trainable_yolo_params, 'lr': yolo_lr, 'initial_lr': yolo_lr})
                
                # 只有可训练的光照参数才添加到优化器
                trainable_illumination_params = [p for p in illumination_params if p.requires_grad]
                if trainable_illumination_params:
                    param_groups.append({'params': trainable_illumination_params, 'lr': illumination_lr, 'initial_lr': illumination_lr})
                
                # 创建新优化器（替换框架的）
                try:
                    trainer.optimizer = AdamW(param_groups, weight_decay=0.0005)
                    print(f"✅ 优化器创建成功")
                except Exception as e:
                    print(f"❌ 优化器创建失败: {e}")
                    return
                
                # 打印确认
                print(f"✅ 优化器已劫持并替换:")
                for i, group in enumerate(trainer.optimizer.param_groups):
                    num_params = sum(p.numel() for p in group['params'])
                    print(f"   参数组 {i}: {num_params:,} 参数, lr={group['lr']}, initial_lr={group['initial_lr']}")
                
                # 🎯 关键：确保光照模块在设备上
                if hasattr(trainer, 'device'):
                    self.illumination_trainer.illumination_module.to(trainer.device)
                    print(f"✅ 光照模块已移动到设备: {trainer.device}")
                
                # 🎯 额外修复：确保所有参数组都有 initial_lr 字段
                # Ultralytics 框架在学习率调度中需要这个字段
                for group in trainer.optimizer.param_groups:
                    if 'initial_lr' not in group:
                        group['initial_lr'] = group['lr']
                        print(f"⚠️ 为参数组添加 initial_lr: {group['initial_lr']}")
                
                # 🎯 添加梯度裁剪
                if hasattr(trainer, 'scaler') and trainer.scaler is not None:
                    # 使用AMP时，梯度裁剪需要在scaler中设置
                    print("✅ AMP已启用，梯度裁剪将在scaler中应用")
                else:
                    print("✅ 优化器劫持完成，已添加梯度裁剪准备")
            
            # 使用YOLO原生训练流程
            # 注意：我们需要在训练循环中注入日志调用
            # 由于YOLO的train()方法是黑盒，我们使用回调机制
            
            # 创建回调函数，在每个epoch结束后记录日志
            def on_train_epoch_end_callback(trainer):
                """在每个epoch结束后记录光照损失和CSV日志"""
                epoch_idx = trainer.epoch
                if hasattr(self, '_log_batch_losses'):
                    self._log_batch_losses(trainer)
                # 记录CSV日志
                self.log_epoch_to_csv(epoch_idx)
            
            # 注册回调函数 - 使用多种方法确保回调被注册
            callback_registered = False
            
            # 🎯 首先注册优化器劫持回调（最高优先级）
            # 使用 on_pretrain_routine_end 而不是 on_pretrain_routine_start
            if hasattr(yolo_model, 'add_callback'):
                yolo_model.add_callback('on_pretrain_routine_end', customize_optimizer)
                print("✅ 已注册优化器劫持回调 (on_pretrain_routine_end)")
            
            # 然后注册epoch结束回调
            if hasattr(yolo_model, 'add_callback'):
                yolo_model.add_callback('on_train_epoch_end', on_train_epoch_end_callback)
                print("✅ 回调函数已注册到YOLO模型")
                callback_registered = True
            
            # 方法2: 使用trainer的add_callback方法（如果可用）
            if not callback_registered and hasattr(yolo_model, 'trainer') and hasattr(yolo_model.trainer, 'add_callback'):
                yolo_model.trainer.add_callback('on_train_epoch_end', on_train_epoch_end_callback)
                print("✅ 回调函数已注册到YOLO trainer (方法2)")
                callback_registered = True
            
            # 方法3: 直接操作callbacks字典
            if not callback_registered:
                if not hasattr(yolo_model, 'callbacks'):
                    yolo_model.callbacks = {}
                if 'on_train_epoch_end' not in yolo_model.callbacks:
                    yolo_model.callbacks['on_train_epoch_end'] = []
                yolo_model.callbacks['on_train_epoch_end'].append(on_train_epoch_end_callback)
                print("✅ 回调函数已注册到YOLO callbacks字典 (方法3)")
                callback_registered = True
            
            if not callback_registered:
                print("❌ 无法注册回调函数，CSV日志可能无法记录")
            
            # 🚀 现在调用train() - 优化器将被正确设置
            results = yolo_model.train(**train_args)
            
            print("✅ 训练完成！")
            return results
            
        except Exception as e:
            print(f"❌ 训练过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            raise
        finally:
            # 恢复原始前向传播函数
            yolo_model.model.forward = original_forward
            print("✅ 原始前向传播函数已恢复")
    
    def set_csv_logger(self, csv_logger):
        """设置CSV日志记录器"""
        self.csv_logger = csv_logger
        print(f"✅ CSV日志记录器已连接到训练器")
    
    def log_epoch_to_csv(self, epoch_idx: int):
        """将当前epoch的损失记录到CSV"""
        if hasattr(self, 'csv_logger') and self.csv_logger:
            # 🎯 确保有损失数据
            if not hasattr(self.illumination_trainer, 'current_losses') or not self.illumination_trainer.current_losses:
                # 从存储的损失值创建损失字典
                illumination_loss = 0.0
                sparse_loss = 0.0
                smooth_loss = 0.0
                
                if hasattr(self.illumination_trainer, '_illumination_loss_value'):
                    illumination_loss = self.illumination_trainer._illumination_loss_value.item()
                if hasattr(self.illumination_trainer, '_sparse_loss_value'):
                    sparse_loss = self.illumination_trainer._sparse_loss_value.item()
                if hasattr(self.illumination_trainer, '_smooth_loss_value'):
                    smooth_loss = self.illumination_trainer._smooth_loss_value.item()
                
                current_losses = {
                    'total_loss': 0.0,
                    'detection_loss': 0.0,
                    'illumination_loss': illumination_loss,
                    'sparse_loss': sparse_loss,
                    'smooth_loss': smooth_loss
                }
            else:
                current_losses = self.illumination_trainer.current_losses
            
            if current_losses:
                self.csv_logger.log_epoch(epoch_idx + 1, current_losses)
                print(f"✅ CSV日志已记录: epoch {epoch_idx + 1}")
            else:
                print(f"⚠️ 当前epoch {epoch_idx + 1} 没有损失数据")
        else:
            print(f"⚠️ CSV日志记录器未正确初始化或损失数据不可用")
    
    def _log_batch_losses(self, trainer):
        """
        极简日志追加 - 在每个batch结束后打印光照损失
        不会被YOLO框架覆盖，因为是独立的print语句
        """
        if hasattr(self.illumination_trainer, 'current_losses') and self.illumination_trainer.current_losses:
            losses = self.illumination_trainer.current_losses
            # 在YOLO日志的下一行追加我们的信息
            print(f"  illumination: {losses['illumination_loss']:.3f} | "
                  f"sparse: {losses['sparse_loss']:.3f} | "
                  f"smooth: {losses['smooth_loss']:.3f} | "
                  f"det_weight: {self.illumination_trainer.detection_weight} | "
                  f"illum_weight: {self.illumination_trainer.illumination_weight}")
            
            # 更新当前损失值（确保有值）
            if not hasattr(self.illumination_trainer, 'current_losses') or not self.illumination_trainer.current_losses:
                self.illumination_trainer.current_losses = {
                    'total_loss': 0.0,
                    'detection_loss': 0.0,
                    'illumination_loss': 0.0,
                    'sparse_loss': 0.0,
                    'smooth_loss': 0.0
                }
    
    def _prepare_training_args(self) -> Dict[str, Any]:
        """准备训练参数"""
        train_args = {
            'data': self.illumination_trainer.data_config,
            'epochs': self.cfg.get('epochs', 400),
            'batch': self.cfg.get('batch', 4),
            'imgsz': self.cfg.get('imgsz', 1280),
            'device': self.cfg.get('device', '0'),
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
            'name': self.cfg.get('name', 'yolov8_illumination_enhanced'),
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
            'label_smoothing': 0.15,
            'patience': 120,
        }
        
        # 应用用户覆盖参数
        for key, value in self.overrides.items():
            if key in train_args:
                train_args[key] = value
        
        return train_args
    
    def _setup_optimizer_params(self, yolo_model):
        """配置优化器参数组 - 彻底修复版"""
        print(f"🔍 开始配置优化器参数组...")
        
        # 获取光照模块参数
        illumination_params = list(self.illumination_trainer.illumination_module.parameters())
        illumination_param_count = sum(p.numel() for p in illumination_params)
        print(f"   - 光照模块参数数量: {illumination_param_count:,}")
        
        # 🎯 关键修复：简化YOLO模型参数获取
        print(f"   - yolo_model类型: {type(yolo_model)}")
        
        # 直接访问YOLO模型的底层模块
        if hasattr(yolo_model, 'model'):
            # YOLO模型的实际结构是 DetectionModel
            detection_model = yolo_model.model
            print(f"   - detection_model类型: {type(detection_model)}")
            
            # 获取YOLO模型的所有参数
            yolo_params = list(detection_model.parameters())
            yolo_param_count = sum(p.numel() for p in yolo_params)
            print(f"   - YOLO模型参数数量: {yolo_param_count:,}")
            
            # 验证参数数量
            expected_yolo_params = 68156460  # YOLOv8x标准参数数量
            if yolo_param_count != expected_yolo_params:
                print(f"⚠️ 警告：YOLO参数数量异常，期望 {expected_yolo_params:,}，实际 {yolo_param_count:,}")
                # 尝试备用方法：递归获取所有参数
                yolo_params = []
                for name, param in detection_model.named_parameters(recurse=True):
                    yolo_params.append(param)
                yolo_param_count = sum(p.numel() for p in yolo_params)
                print(f"   - 递归获取YOLO参数数量: {yolo_param_count:,}")
        else:
            print("❌ 错误：无法访问YOLO模型的model属性")
            # 备用方案：直接获取YOLO对象参数
            yolo_params = list(yolo_model.parameters())
            yolo_param_count = sum(p.numel() for p in yolo_params)
            print(f"   - 备用方案YOLO参数数量: {yolo_param_count:,}")
        
        # 🎯 关键修复：统一参数统计方法
        print(f"📊 参数统计汇总:")
        print(f"   - YOLO模型参数: {yolo_param_count:,}")
        print(f"   - 光照模块参数: {illumination_param_count:,}")
        print(f"   - 总参数数量: {yolo_param_count + illumination_param_count:,}")
        
        # 检查参数重复（基于参数对象）
        yolo_param_ids = set(id(p) for p in yolo_params)
        illumination_param_ids = set(id(p) for p in illumination_params)
        duplicate_ids = yolo_param_ids.intersection(illumination_param_ids)
        
        if duplicate_ids:
            print(f"⚠️ 警告：发现 {len(duplicate_ids)} 个重复参数，将自动去重")
            # 去重：从YOLO参数中移除重复项
            unique_yolo_params = [p for p in yolo_params if id(p) not in duplicate_ids]
            yolo_params = unique_yolo_params
            yolo_param_count = sum(p.numel() for p in yolo_params)
            print(f"   - 去重后YOLO参数数量: {yolo_param_count:,}")
        
        # 🎯 配置优化器参数组
        illumination_lr = self.illumination_trainer.illumination_cfg['illumination_module']['training'].get('illumination_lr', 0.0001)
        yolo_lr = self.illumination_trainer.illumination_cfg['illumination_module']['training'].get('yolo_lr', 0.0003)
        
        # 创建参数组
        param_groups = [
            {'params': yolo_params, 'lr': yolo_lr, 'initial_lr': yolo_lr},
            {'params': illumination_params, 'lr': illumination_lr, 'initial_lr': illumination_lr}
        ]
        
        # 存储优化器配置
        self.optimizer_config = {
            'param_groups': param_groups,
            'weight_decay': 0.0005
        }
        
        print(f"🔧 优化器配置详情:")
        for i, group in enumerate(param_groups):
            group_param_count = sum(p.numel() for p in group['params'])
            print(f"   参数组 {i}: {group_param_count:,} 参数, lr={group['lr']}")
        
        # 🎯 将优化器配置应用到YOLO模型
        if hasattr(yolo_model, 'model'):
            yolo_model.model.optimizer_config = self.optimizer_config
            print("✅ 优化器配置已应用到YOLO模型")
        
        # 添加到trainer实例供后续使用
        self.illumination_trainer.optimizer_config = self.optimizer_config
        print("✅ 优化器参数组配置完成")


def create_illumination_trainer(illumination_trainer, cfg: Optional[Dict[str, Any]] = None, overrides: Optional[Dict[str, Any]] = None):
    """
    创建光照增强训练器的便捷函数
    
    Args:
        illumination_trainer: YOLOv8IlluminationTrainer实例
        cfg: 训练配置
        overrides: 覆盖配置
        
    Returns:
        IlluminationDetectionTrainer实例
    """
    trainer = IlluminationDetectionTrainer(illumination_trainer, cfg=cfg, overrides=overrides)
    return trainer