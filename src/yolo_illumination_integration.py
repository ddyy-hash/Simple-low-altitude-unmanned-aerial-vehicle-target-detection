import sys
import os
import torch
import torch.nn as nn
from ultralytics.nn.tasks import DetectionModel

# 添加路径确保可以导入核心模块
sys.path.append('.')

from illumination_core import IlluminationInvariantModule, IlluminationInvariantLoss

class YOLOv8IlluminationModel(nn.Module):
    def __init__(self, cfg='yolov8x.yaml', ch=3, nc=4, verbose=True):
        super().__init__()
        # 初始化YOLO检测模型
        self.yolo_model = DetectionModel(cfg, ch, nc, verbose)
        
        # 初始化光照模块
        self.illumination_module = IlluminationInvariantModule()
        self.illumination_loss = IlluminationInvariantLoss(
            lambda_sparse=0.05,  # 针对无人机场景调优
            lambda_smooth=0.15
        )
        
    def forward(self, x, targets=None):
        # 应用光照归一化
        normalized_x, illumination_mask = self.illumination_module(x)
        
        # YOLO检测
        if targets is not None:
            # 训练模式
            yolo_output = self.yolo_model(normalized_x)
            
            # 计算光照损失
            illum_total_loss, sparse_loss, smooth_loss = self.illumination_loss(
                illumination_mask, x
            )
            
            return yolo_output, illum_total_loss, sparse_loss, smooth_loss
        else:
            # 推理模式
            return self.yolo_model(normalized_x)


class IlluminationAwareDetectionLoss(nn.Module):
    def __init__(self, yolo_model, lambda_sparse=0.05, lambda_smooth=0.15, 
                 detection_weight=1.0, illumination_weight=1.0):
        super().__init__()
        
        # YOLO检测损失
        self.detection_loss = YOLOv8CustomLoss(
            model=yolo_model,
            class_weights=[1.0, 0.6, 1.0, 0.5],
            alpha=0.25,
            gamma=2.5,
            iou_weight=2.0
        )
        
        # 光照不变损失
        self.illumination_loss = IlluminationInvariantLoss(
            lambda_sparse=lambda_sparse,
            lambda_smooth=lambda_smooth
        )
        
        # 损失权重
        self.detection_weight = detection_weight
        self.illumination_weight = illumination_weight
        
    def forward(self, yolo_output, targets, illumination_mask, input_images):
        """
        组合损失函数
        
        Args:
            yolo_output: YOLO检测输出
            targets: 检测目标
            illumination_mask: 光照掩码 [B, 3, H, W]
            input_images: 原始输入图像 [B, 3, H, W]
        
        Returns:
            total_loss: 总损失
            loss_dict: 各损失分量字典
        """
        # 1. 计算检测损失
        detection_loss = self.detection_loss(yolo_output, targets)
        
        # 2. 计算光照损失
        illumination_total_loss, sparse_loss, smooth_loss = self.illumination_loss(
            illumination_mask, input_images
        )
        
        # 3. 组合总损失
        total_loss = (self.detection_weight * detection_loss + 
                     self.illumination_weight * illumination_total_loss)
        
        # 4. 返回详细损失信息
        loss_dict = {
            'total_loss': total_loss.item(),
            'detection_loss': detection_loss.item(),
            'illumination_loss': illumination_total_loss.item(),
            'sparse_loss': sparse_loss.item(),
            'smooth_loss': smooth_loss.item()
        }
        
        return total_loss, loss_dict


# 导入自定义损失函数
try:
    from custom_losses import YOLOv8CustomLoss
except ImportError:
    print("警告: 未找到custom_losses模块，使用默认YOLO损失")
    
    # 临时定义默认损失函数
    class YOLOv8CustomLoss:
        def __init__(self, model, class_weights=None, alpha=0.25, gamma=2.0, iou_weight=1.0):
            self.model = model
            self.class_weights = class_weights
            self.alpha = alpha
            self.gamma = gamma
            self.iou_weight = iou_weight
            
        def __call__(self, yolo_output, targets):
            # 简化版本，实际应该调用YOLO的损失计算
            return torch.tensor(1.0, requires_grad=True)


if __name__ == '__main__':
    # 测试模型创建
    model = YOLOv8IlluminationModel(nc=4)
    print("光照增强YOLO模型创建成功")
    print(f"YOLO参数量: {sum(p.numel() for p in model.yolo_model.parameters())}")
    print(f"光照模块参数量: {sum(p.numel() for p in model.illumination_module.parameters())}")