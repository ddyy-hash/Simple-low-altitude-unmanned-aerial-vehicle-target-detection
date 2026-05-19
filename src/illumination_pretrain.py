#!/usr/bin/env python3
"""
光照模块预热训练脚本 - 阶段1
独立训练光照模块，验证其稳定性，不依赖YOLO模型
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
import argparse
from pathlib import Path
import time
from datetime import datetime

# 导入光照模块
from illumination_core import IlluminationInvariantModule, SimpleIlluminationInvariantModule, IlluminationInvariantLoss


class IlluminationPretrainTrainer:
    """
    光照模块预热训练器
    独立训练光照模块，验证其稳定性
    """
    
    def __init__(self, config_path='illumination_config.yaml'):
        """
        初始化训练器
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self._load_config()
        self._init_model()
        self._init_loss_function()
        self._init_optimizer()
        
        # 训练记录
        self.loss_history = {
            'total_loss': [],
            'reconstruction_loss': [],
            'sparse_loss': [],
            'smooth_loss': []
        }
        
        print("🎯 光照模块预热训练器初始化完成")
        print(f"   模块类型: {self.illumination_module.__class__.__name__}")
        print(f"   参数量: {sum(p.numel() for p in self.illumination_module.parameters()):,}")
        print(f"   学习率: {self.optimizer.param_groups[0]['lr']}")
        
    def _load_config(self):
        """加载配置文件"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"✅ 使用设备: {self.device}")
        
    def _init_model(self):
        """初始化光照模块"""
        module_type = self.config['illumination_module']['module_type']
        
        if module_type == "IlluminationInvariantModule":
            self.illumination_module = IlluminationInvariantModule()
        elif module_type == "SimpleIlluminationInvariantModule":
            self.illumination_module = SimpleIlluminationInvariantModule()
        else:
            raise ValueError(f"不支持的光照模块类型: {module_type}")
            
        self.illumination_module = self.illumination_module.to(self.device)
        
        # 冻结BatchNorm的running统计，提高稳定性
        for module in self.illumination_module.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.track_running_stats = False
                
        print("✅ 光照模块初始化完成，BatchNorm running统计已冻结")
        
    def _init_loss_function(self):
        """初始化损失函数"""
        loss_params = self.config['illumination_module']['loss_params']
        self.illumination_loss_fn = IlluminationInvariantLoss(
            lambda_sparse=loss_params['lambda_sparse'],
            lambda_smooth=loss_params['lambda_smooth']
        )
        
        # 重建损失函数 - 确保输出图像与输入图像相似
        self.reconstruction_loss_fn = nn.MSELoss()
        
        print("✅ 损失函数初始化完成")
        print(f"   稀疏性权重: {loss_params['lambda_sparse']}")
        print(f"   平滑性权重: {loss_params['lambda_smooth']}")
        
    def _init_optimizer(self):
        """初始化优化器"""
        training_cfg = self.config['illumination_module']['training']
        lr = training_cfg.get('illumination_lr', 0.0001)
        
        self.optimizer = optim.AdamW(
            self.illumination_module.parameters(),
            lr=lr,
            weight_decay=0.0001
        )
        
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=50,  # 50个epoch
            eta_min=lr * 0.01  # 最小学习率为初始的1%
        )
        
        print(f"✅ 优化器初始化完成: AdamW(lr={lr})")
        
    def create_dummy_dataloader(self, batch_size=4, image_size=640, num_batches=100):
        """
        创建虚拟数据加载器用于预热训练
        
        Args:
            batch_size: 批次大小
            image_size: 图像尺寸
            num_batches: 批次数量
            
        Returns:
            数据加载器
        """
        # 创建虚拟数据集（模拟真实图像数据）
        class DummyDataset:
            def __init__(self, num_batches, batch_size, image_size):
                self.num_batches = num_batches
                self.batch_size = batch_size
                self.image_size = image_size
                
            def __len__(self):
                return self.num_batches
                
            def __getitem__(self, idx):
                # 生成模拟图像数据（范围0-1）
                images = torch.rand(self.batch_size, 3, self.image_size, self.image_size)
                return images, images  # 输入和目标是相同的（重建任务）
                
        dataset = DummyDataset(num_batches, batch_size, image_size)
        dataloader = DataLoader(dataset, batch_size=None, shuffle=True)
        
        print(f"✅ 虚拟数据加载器创建完成")
        print(f"   批次大小: {batch_size}")
        print(f"   图像尺寸: {image_size}x{image_size}")
        print(f"   总批次: {num_batches}")
        
        return dataloader
        
    def train_epoch(self, dataloader, epoch):
        """
        训练一个epoch
        
        Args:
            dataloader: 数据加载器
            epoch: 当前epoch编号
            
        Returns:
            平均损失
        """
        self.illumination_module.train()
        total_loss = 0.0
        total_recon_loss = 0.0
        total_sparse_loss = 0.0
        total_smooth_loss = 0.0
        num_batches = 0
        
        for batch_idx, (images, _) in enumerate(dataloader):
            # 移动到设备
            images = images.to(self.device)
            
            # 前向传播
            normalized_images, illumination_mask = self.illumination_module(images)
            
            # 计算重建损失 - 确保输出与输入相似
            reconstruction_loss = self.reconstruction_loss_fn(normalized_images, images)
            
            # 计算光照约束损失
            illumination_loss, sparse_loss, smooth_loss = self.illumination_loss_fn(
                illumination_mask, images
            )
            
            # 总损失 = 重建损失 + 光照约束损失
            total_batch_loss = reconstruction_loss + illumination_loss
            
            # 反向传播
            self.optimizer.zero_grad()
            total_batch_loss.backward()
            
            # 梯度监控和裁剪
            self._monitor_and_clip_gradients()
            
            # 优化器步进
            self.optimizer.step()
            
            # 记录损失
            total_loss += total_batch_loss.item()
            total_recon_loss += reconstruction_loss.item()
            total_sparse_loss += sparse_loss.item()
            total_smooth_loss += smooth_loss.item()
            num_batches += 1
            
            # 每10个batch打印一次进度
            if (batch_idx + 1) % 10 == 0:
                print(f"  Epoch {epoch}, Batch {batch_idx+1}/{len(dataloader)}: "
                      f"Total={total_batch_loss.item():.4f}, "
                      f"Recon={reconstruction_loss.item():.4f}, "
                      f"Sparse={sparse_loss.item():.4f}, "
                      f"Smooth={smooth_loss.item():.4f}")
                      
        # 计算平均损失
        avg_loss = total_loss / num_batches
        avg_recon_loss = total_recon_loss / num_batches
        avg_sparse_loss = total_sparse_loss / num_batches
        avg_smooth_loss = total_smooth_loss / num_batches
        
        # 记录损失历史
        self.loss_history['total_loss'].append(avg_loss)
        self.loss_history['reconstruction_loss'].append(avg_recon_loss)
        self.loss_history['sparse_loss'].append(avg_sparse_loss)
        self.loss_history['smooth_loss'].append(avg_smooth_loss)
        
        return avg_loss
        
    def _monitor_and_clip_gradients(self):
        """监控和裁剪梯度"""
        max_grad_norm = 1.0  # 梯度裁剪阈值
        
        # 计算总梯度范数
        total_norm = 0.0
        for p in self.illumination_module.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        
        # 如果梯度范数过大，进行裁剪
        if total_norm > max_grad_norm:
            torch.nn.utils.clip_grad_norm_(
                self.illumination_module.parameters(), 
                max_grad_norm
            )
            print(f"⚠️  梯度裁剪: {total_norm:.4f} > {max_grad_norm}")
            
        # 监控每个参数的梯度
        if hasattr(self, 'gradient_monitoring') and self.gradient_monitoring:
            for name, param in self.illumination_module.named_parameters():
                if param.grad is not None:
                    grad_mean = param.grad.abs().mean().item()
                    grad_max = param.grad.abs().max().item()
                    if grad_mean > 0.1 or grad_max > 1.0:
                        print(f"⚠️  梯度异常: {name}, mean={grad_mean:.6f}, max={grad_max:.6f}")
                        
    def validate_stability(self, num_test_batches=10):
        """
        验证光照模块的稳定性
        
        Args:
            num_test_batches: 测试批次数量
            
        Returns:
            稳定性评估结果
        """
        print("🔍 开始稳定性验证...")
        
        self.illumination_module.eval()
        stability_issues = []
        
        with torch.no_grad():
            for i in range(num_test_batches):
                # 生成测试数据
                test_images = torch.rand(2, 3, 640, 640).to(self.device)
                
                try:
                    # 前向传播
                    normalized_images, illumination_mask = self.illumination_module(test_images)
                    
                    # 检查输出范围
                    if torch.isnan(normalized_images).any() or torch.isinf(normalized_images).any():
                        stability_issues.append(f"Batch {i}: 输出包含NaN/Inf")
                        
                    # 检查掩码范围
                    mask_min = illumination_mask.min().item()
                    mask_max = illumination_mask.max().item()
                    if mask_min < 0.8 or mask_max > 1.2:
                        stability_issues.append(f"Batch {i}: 掩码范围异常 [{mask_min:.3f}, {mask_max:.3f}]")
                        
                except Exception as e:
                    stability_issues.append(f"Batch {i}: 前向传播异常 - {str(e)}")
                    
        # 评估结果
        if not stability_issues:
            print("✅ 稳定性验证通过！")
            return True
        else:
            print("❌ 稳定性验证失败，发现问题：")
            for issue in stability_issues:
                print(f"   - {issue}")
            return False
            
    def save_checkpoint(self, epoch, save_dir="runs/pretrain"):
        """保存检查点"""
        os.makedirs(save_dir, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.illumination_module.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss_history': self.loss_history,
            'config': self.config
        }
        
        checkpoint_path = os.path.join(save_dir, f'illumination_pretrain_epoch_{epoch}.pt')
        torch.save(checkpoint, checkpoint_path)
        
        # 同时保存最终模型
        model_path = os.path.join(save_dir, 'illumination_module_pretrained.pt')
        torch.save(self.illumination_module.state_dict(), model_path)
        
        print(f"💾 检查点已保存: {checkpoint_path}")
        print(f"💾 最终模型已保存: {model_path}")
        
    def train(self, epochs=20, batch_size=4, image_size=640):
        """
        主训练函数
        
        Args:
            epochs: 训练轮数
            batch_size: 批次大小
            image_size: 图像尺寸
        """
        print("🚀 开始光照模块预热训练...")
        print(f"   训练轮数: {epochs}")
        print(f"   批次大小: {batch_size}")
        print(f"   图像尺寸: {image_size}")
        
        # 创建数据加载器
        dataloader = self.create_dummy_dataloader(
            batch_size=batch_size, 
            image_size=image_size,
            num_batches=50  # 每个epoch 50个batch
        )
        
        # 训练前稳定性验证
        print("\n📋 训练前稳定性验证...")
        if not self.validate_stability():
            print("❌ 训练前稳定性验证失败，请检查光照模块实现")
            return
            
        best_loss = float('inf')
        start_time = time.time()
        
        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            
            # 训练一个epoch
            avg_loss = self.train_epoch(dataloader, epoch)
            
            # 学习率调度
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            epoch_time = time.time() - epoch_start
            
            print(f"📈 Epoch {epoch}/{epochs}: "
                  f"Loss={avg_loss:.4f}, "
                  f"LR={current_lr:.6f}, "
                  f"Time={epoch_time:.1f}s")
                  
            # 保存最佳模型
            if avg_loss < best_loss:
                best_loss = avg_loss
                self.save_checkpoint(epoch)
                
            # 每5个epoch验证一次稳定性
            if epoch % 5 == 0:
                print("\n🔍 周期稳定性验证...")
                stability_ok = self.validate_stability()
                if not stability_ok:
                    print("❌ 训练过程中出现稳定性问题，建议停止训练检查原因")
                    break
                    
        total_time = time.time() - start_time
        print(f"\n✅ 预热训练完成！总时间: {total_time:.1f}s")
        print(f"   最佳损失: {best_loss:.4f}")
        print(f"   最终模型保存在: runs/pretrain/illumination_module_pretrained.pt")
        
        # 最终稳定性验证
        print("\n📋 最终稳定性验证...")
        final_stability = self.validate_stability()
        if final_stability:
            print("🎉 光照模块预热训练成功！模块已稳定，可以进入阶段2训练")
        else:
            print("⚠️  光照模块仍有稳定性问题，建议调整参数后重新训练")
            
        return final_stability


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='光照模块预热训练')
    parser.add_argument('--config', type=str, default='illumination_config.yaml',
                       help='配置文件路径')
    parser.add_argument('--epochs', type=int, default=20,
                       help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=4,
                       help='批次大小')
    parser.add_argument('--image-size', type=int, default=640,
                       help='图像尺寸')
    parser.add_argument('--save-dir', type=str, default='runs/pretrain',
                       help='保存目录')
    
    args = parser.parse_args()
    
    print("🎯 光照模块预热训练 - 阶段1")
    print("=" * 50)
    print(f"配置文件: {args.config}")
    print(f"训练轮数: {args.epochs}")
    print(f"批次大小: {args.batch_size}")
    print(f"图像尺寸: {args.image_size}")
    print(f"保存目录: {args.save_dir}")
    print("=" * 50)
    
    # 初始化训练器
    trainer = IlluminationPretrainTrainer(args.config)
    
    # 开始训练
    success = trainer.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size
    )
    
    if success:
        print("\n🎉 阶段1完成！光照模块已稳定，可以进入阶段2：梯度隔离训练")
        return 0
    else:
        print("\n❌ 阶段1失败！请检查光照模块实现和配置参数")
        return 1


if __name__ == '__main__':
    exit(main())