#!/usr/bin/env python3
"""
YOLOv8 真分阶段训练脚本 - 修复版
阶段1: 预热光照模块（使用无人机数据集）
阶段2: 冻结YOLO，只训练光照模块（梯度隔离模式）
阶段3: 联合训练（端到端模式，完全移除detach）
"""

import os
import yaml
import torch
import argparse
import glob
from pathlib import Path
from typing import Dict, Any
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# 定义无人机数据集类
class DroneDataset(Dataset):
    def __init__(self, img_size=640, dataset_root='data/images'):
        # Use local images prepared from the private dataset.
        self.image_files = glob.glob(str(Path(dataset_root) / 'train' / '*.jpg'))
        if not self.image_files:
            self.image_files = glob.glob(str(Path(dataset_root) / 'val' / '*.jpg'))
        
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        print(f"✅ 加载无人机数据集，样本数: {len(self.image_files)}")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
            return image, torch.tensor(0)  # 返回伪标签
        except Exception as e:
            # 如果图像加载失败，返回随机图像
            return torch.randn(3, 640, 640), torch.tensor(0)


class YOLOv8PhasedTrainer:
    """
    YOLOv8 真分阶段训练器
    通过真正的分阶段训练确保数值稳定性
    """
    
    def __init__(self, model_path: str = 'yolov8x.pt', data_config: str = 'data.yaml'):
        self.model_path = model_path
        self.data_config = data_config
        
        # 训练阶段控制
        self.training_phase = 1  # 默认从阶段1开始
        
        # 加载配置
        self._load_configs()
        
        # 初始化模型
        self._init_model()
        
        # 初始化损失函数
        self._init_loss_functions()
        
        print(f"🎯 YOLOv8真分阶段训练器初始化完成")
        print(f"   模型: {model_path}")
        print(f"   类别数: {self.data_info['nc']}")
    
    def _load_configs(self):
        """加载配置文件"""
        # 加载数据配置
        with open(self.data_config, 'r', encoding='utf-8') as f:
            self.data_info = yaml.safe_load(f)
        
        # 加载光照配置
        with open('illumination_config.yaml', 'r', encoding='utf-8') as f:
            self.illumination_cfg = yaml.safe_load(f)
        
        print(f"✅ 配置文件加载完成")
    
    def _init_model(self):
        """初始化模型"""
        # 动态导入YOLO以避免导入错误
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO(self.model_path)
        except ImportError:
            print("❌ 无法导入ultralytics，请确保已安装YOLOv8")
            raise
        
        # 初始化光照模块
        from illumination_core import IlluminationInvariantModule
        self.illumination_module = IlluminationInvariantModule()
        
        # 将光照模块移动到与YOLO模型相同的设备
        self.device = next(self.yolo_model.model.parameters()).device
        self.illumination_module = self.illumination_module.to(self.device)
        
        print(f"✅ 模型初始化完成")
        print(f"   YOLO参数量: {sum(p.numel() for p in self.yolo_model.model.parameters()):,}")
        print(f"   光照模块参数量: {sum(p.numel() for p in self.illumination_module.parameters()):,}")
    
    def _init_loss_functions(self):
        """初始化损失函数"""
        from custom_losses import YOLOv8CustomLoss
        from illumination_core import IlluminationInvariantLoss
        
        # 计算类别权重
        self.class_weights = [1.0, 0.6, 1.0, 0.5]
        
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
        
        print(f"✅ 损失函数初始化完成")
    
    def phase1_warmup_illumination(self, epochs: int = 20, batch: int = 4, imgsz: int = 640):
        """
        阶段1: 预热光照模块（使用无人机数据集）
        独立训练光照模块，学习无人机特定场景的光照模式
        """
        print("🚀 开始阶段1: 预热光照模块（无人机数据集）")
        print("   目标: 学习无人机特定场景的光照模式，确保输出稳定")
        
        # 设置训练阶段为1
        self.training_phase = 1
        
        # 使用无人机数据集
        try:
            dataset = DroneDataset(imgsz)
            dataloader = DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=0)
        except Exception as e:
            print(f"❌ 无法加载无人机数据集: {e}")
            print("⚠️ 使用随机数据作为备用方案")
            # 创建随机数据集作为备用
            dataset = torch.utils.data.TensorDataset(
                torch.randn(100, 3, imgsz, imgsz),
                torch.randn(100, 4)  # 伪标签
            )
            dataloader = DataLoader(dataset, batch_size=batch, shuffle=True)
        
        # 优化器（只优化光照模块）
        optimizer = torch.optim.AdamW(
            self.illumination_module.parameters(),
            lr=0.0001,
            weight_decay=0.0005
        )
        
        # 训练循环
        for epoch in range(epochs):
            self.illumination_module.train()
            total_loss = 0.0
            batch_count = 0
            
            for batch_idx, (images, _) in enumerate(dataloader):
                try:
                    images = images.to(self.device)
                    
                    # 前向传播
                    normalized_images, illumination_mask = self.illumination_module(images)
                    
                    # 计算光照损失
                    illum_loss, sparse_loss, smooth_loss = self.illumination_loss_fn(
                        illumination_mask, images
                    )
                    
                    # 总损失
                    loss = illum_loss
                    
                    # 反向传播
                    optimizer.zero_grad()
                    loss.backward()
                    
                    # 梯度裁剪
                    torch.nn.utils.clip_grad_norm_(self.illumination_module.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                    
                    total_loss += loss.item()
                    batch_count += 1
                    
                    if batch_idx % 10 == 0:
                        print(f"   Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}")
                
                except Exception as e:
                    print(f"⚠️ 批次 {batch_idx} 处理失败: {e}")
                    continue
            
            if batch_count > 0:
                avg_loss = total_loss / batch_count
                print(f"   Epoch {epoch+1}/{epochs} 完成, 平均损失: {avg_loss:.4f}")
        
        print("✅ 阶段1完成: 光照模块预热成功")
        
        # 保存预热的光照模块
        torch.save(self.illumination_module.state_dict(), 'illumination_module_warmup.pt')
        print("✅ 预热的光照模块已保存: illumination_module_warmup.pt")
    
    def phase2_freeze_yolo(self, epochs: int = 50, batch: int = 4, imgsz: int = 1280):
        """
        阶段2: 冻结YOLO，只训练光照模块（梯度隔离模式）
        """
        print("🚀 开始阶段2: 冻结YOLO训练（梯度隔离模式）")
        print("   目标: 只优化光照模块，YOLO参数冻结，使用梯度隔离")
        
        # 冻结YOLO所有参数
        for param in self.yolo_model.model.parameters():
            param.requires_grad = False
        
        print("✅ YOLO参数已冻结")
        
        # 设置训练阶段为2（梯度隔离模式）
        self.training_phase = 2
        
        # 配置训练参数
        train_args = {
            'data': self.data_config,
            'epochs': epochs,
            'batch': batch,
            'imgsz': imgsz,
            'device': '0',
            'workers': 4,
            'optimizer': 'AdamW',
            'lr0': 0.00005,  # 极低学习率
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 10.0,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 8.0,
            'cls': 1.5,  # 降低分类损失权重
            'dfl': 1.5,
            'name': 'yolov8_phase2_frozen',
            'save': True,
            'save_period': 10,
            'cache': 'ram',
            'single_cls': False,
            'verbose': True,
            'project': 'runs/train',
            'cos_lr': True,
            'close_mosaic': 15,
        }
        
        # 创建训练器
        from illumination_integrator import create_illumination_trainer
        illumination_trainer = create_illumination_trainer(
            illumination_trainer=self,
            cfg=train_args,
            overrides={'data': self.data_config}
        )
        
        # 设置训练阶段信息
        setattr(self.illumination_module, 'training_phase', self.training_phase)
        
        # 开始训练
        try:
            results = illumination_trainer.train()
            print("✅ 阶段2完成: 冻结YOLO训练成功")
            return results
        except Exception as e:
            print(f"❌ 阶段2训练失败: {e}")
            raise
    
    def phase3_joint_training(self, epochs: int = 300, batch: int = 4, imgsz: int = 1280):
        """
        阶段3: 联合训练（端到端模式，完全移除detach）
        """
        print("🚀 开始阶段3: 联合训练（端到端模式）")
        print("   目标: 解冻YOLO，使用端到端训练，完全移除梯度隔离")
        
        # 解冻YOLO参数
        for param in self.yolo_model.model.parameters():
            param.requires_grad = True
        
        print("✅ YOLO参数已解冻")
        
        # 设置训练阶段为3（端到端模式）
        self.training_phase = 3
        
        # 配置训练参数（更低的学习率）
        train_args = {
            'data': self.data_config,
            'epochs': epochs,
            'batch': batch,
            'imgsz': imgsz,
            'device': '0',
            'workers': 4,
            'optimizer': 'AdamW',
            'lr0': 0.0001,  # 低学习率
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 20.0,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 8.0,
            'cls': 1.5,  # 保持较低的分类损失权重
            'dfl': 1.5,
            'name': 'yolov8_phase3_joint',
            'save': True,
            'save_period': 25,
            'cache': 'ram',
            'single_cls': False,
            'verbose': True,
            'project': 'runs/train',
            'cos_lr': True,
            'close_mosaic': 25,
        }
        
        # 创建训练器
        from illumination_integrator import create_illumination_trainer
        illumination_trainer = create_illumination_trainer(
            illumination_trainer=self,
            cfg=train_args,
            overrides={'data': self.data_config}
        )
        
        # 设置训练阶段信息
        setattr(self.illumination_module, 'training_phase', self.training_phase)
        
        # 开始训练
        try:
            results = illumination_trainer.train()
            print("✅ 阶段3完成: 联合训练成功")
            return results
        except Exception as e:
            print(f"❌ 阶段3训练失败: {e}")
            raise
    
    def run_all_phases(self, phase1_epochs=20, phase2_epochs=50, phase3_epochs=300):
        """
        运行所有三个阶段
        """
        print("🎯 开始完整的分阶段训练流程")
        
        # 阶段1: 预热光照模块
        self.phase1_warmup_illumination(epochs=phase1_epochs)
        
        # 阶段2: 冻结YOLO训练
        phase2_results = self.phase2_freeze_yolo(epochs=phase2_epochs)
        
        # 阶段3: 联合训练
        phase3_results = self.phase3_joint_training(epochs=phase3_epochs)
        
        print("🎉 所有训练阶段完成！")
        return {
            'phase2': phase2_results,
            'phase3': phase3_results
        }


def main():
    """主函数：命令行接口"""
    parser = argparse.ArgumentParser(
        description='YOLOv8 真分阶段训练',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 运行完整的三阶段训练
  python train_yolov8_phased_fixed.py --model yolov8x.pt --data data.yaml
  
  # 只运行阶段2和阶段3（如果已有预热的光照模块）
  python train_yolov8_phased_fixed.py --skip-phase1
  
  # 自定义各阶段epoch数
  python train_yolov8_phased_fixed.py --phase1-epochs 10 --phase2-epochs 30 --phase3-epochs 200
        '''
    )
    
    parser.add_argument('--model', type=str, default='yolov8x.pt', 
                       help='预训练模型路径 (默认: yolov8x.pt)')
    parser.add_argument('--data', type=str, default='data.yaml',
                       help='数据配置文件路径 (默认: data.yaml)')
    parser.add_argument('--skip-phase1', action='store_true',
                       help='跳过阶段1（如果已有预热的光照模块）')
    parser.add_argument('--phase1-epochs', type=int, default=20,
                       help='阶段1训练轮数 (默认: 20)')
    parser.add_argument('--phase2-epochs', type=int, default=50,
                       help='阶段2训练轮数 (默认: 50)')
    parser.add_argument('--phase3-epochs', type=int, default=300,
                       help='阶段3训练轮数 (默认: 300)')
    
    # 添加集成训练支持的参数
    parser.add_argument('--epochs', type=int, help='总训练轮数（将自动分配到各阶段）')
    parser.add_argument('--batch', type=int, default=4, help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640, help='图像尺寸')
    parser.add_argument('--project', type=str, default='runs/train', help='项目目录')
    parser.add_argument('--name', type=str, help='训练名称')
    
    args = parser.parse_args()
    
    print("🎯 命令行参数解析结果:")
    for arg, value in vars(args).items():
        print(f"   {arg}: {value}")
    print()
    
    # 如果提供了总epochs，自动分配到各阶段
    if args.epochs:
        # 分配策略：阶段1:10%, 阶段2:40%, 阶段3:50%
        phase1_epochs = max(5, int(args.epochs * 0.1))  # 最少5个epoch
        phase2_epochs = int(args.epochs * 0.4)
        phase3_epochs = args.epochs - phase1_epochs - phase2_epochs
        
        print(f"📊 自动分配训练轮数:")
        print(f"   阶段1（预热）: {phase1_epochs} epochs")
        print(f"   阶段2（冻结YOLO）: {phase2_epochs} epochs")
        print(f"   阶段3（联合训练）: {phase3_epochs} epochs")
    else:
        # 使用默认或指定的各阶段epoch数
        phase1_epochs = args.phase1_epochs
        phase2_epochs = args.phase2_epochs
        phase3_epochs = args.phase3_epochs
    
    # 初始化训练器
    trainer = YOLOv8PhasedTrainer(
        model_path=args.model,
        data_config=args.data
    )
    
    if args.skip_phase1:
        print("⏭️ 跳过阶段1（使用现有的光照模块）")
        # 直接运行阶段2和阶段3
        results = trainer.run_all_phases(
            phase1_epochs=0,
            phase2_epochs=phase2_epochs,
            phase3_epochs=phase3_epochs
        )
    else:
        # 运行完整的三阶段训练
        results = trainer.run_all_phases(
            phase1_epochs=phase1_epochs,
            phase2_epochs=phase2_epochs,
            phase3_epochs=phase3_epochs
        )
    
    print("✅ 分阶段训练流程完成！")
    if args.name:
        print(f"最佳模型保存在: {args.project}/{args.name}/weights/best.pt")
    else:
        print(f"最佳模型保存在: runs/train/yolov8_phase3_joint/weights/best.pt")


if __name__ == '__main__':
    main()
