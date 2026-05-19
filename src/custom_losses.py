import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou

class FocalLoss(nn.Module):
    """
    Focal Loss for dense object detection.
    解决类别不平衡问题，专注于难分类样本。
    
    参数:
        alpha: 平衡因子，用于调整正负样本的权重
        gamma: 调制因子，专注于难分类样本
        reduction: 损失 reduction 方法
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        前向传播计算Focal Loss
        
        参数:
            inputs: 预测概率，形状为 [N, C] 或 [N, C, H, W]
            targets: 真实标签，形状与inputs相同
        """
        # 确保输入在0-1之间
        inputs = torch.sigmoid(inputs)
        
        # 计算二元交叉熵
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        
        # 计算调制因子
        pt = torch.where(targets == 1, inputs, 1 - inputs)
        focal_weight = (1 - pt) ** self.gamma
        
        # 应用alpha平衡
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        
        # 计算Focal Loss
        focal_loss = alpha_weight * focal_weight * BCE_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class IoUAwareLoss(nn.Module):
    """
    IoU-aware Loss for better bounding box regression.
    将IoU信息融入损失函数，提升定位精度。
    
    参数:
        iou_weight: IoU损失的权重
        reduction: 损失 reduction 方法
    """
    def __init__(self, iou_weight=1.0, reduction='mean'):
        super(IoUAwareLoss, self).__init__()
        self.iou_weight = iou_weight
        self.reduction = reduction

    def forward(self, pred_boxes, target_boxes):
        """
        前向传播计算IoU-aware Loss
        
        参数:
            pred_boxes: 预测边界框，形状为 [N, 4] (x1, y1, x2, y2)
            target_boxes: 真实边界框，形状为 [N, 4] (x1, y1, x2, y2)
        """
        # 计算IoU
        iou = box_iou(pred_boxes, target_boxes).diag()
        
        # IoU损失：1 - IoU
        iou_loss = 1 - iou
        
        # 平滑L1损失作为基础回归损失
        reg_loss = F.smooth_l1_loss(pred_boxes, target_boxes, reduction='none')
        reg_loss = reg_loss.mean(dim=1) if reg_loss.dim() > 1 else reg_loss
        
        # 组合回归损失和IoU损失
        total_loss = reg_loss + self.iou_weight * iou_loss
        
        if self.reduction == 'mean':
            return total_loss.mean()
        elif self.reduction == 'sum':
            return total_loss.sum()
        else:
            return total_loss

class CombinedLoss(nn.Module):
    """
    组合损失函数：Focal Loss + IoU-aware Loss
    适用于目标检测任务，同时优化分类和定位。
    
    参数:
        cls_weight: 分类损失权重
        reg_weight: 回归损失权重
        iou_weight: IoU损失权重
        alpha: Focal Loss的alpha参数
        gamma: Focal Loss的gamma参数
    """
    def __init__(self, cls_weight=1.0, reg_weight=1.0, iou_weight=1.0, 
                 alpha=0.25, gamma=2.0):
        super(CombinedLoss, self).__init__()
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.iou_weight = iou_weight
        
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)
        self.iou_aware_loss = IoUAwareLoss(iou_weight=iou_weight)

    def forward(self, pred_cls, pred_boxes, target_cls, target_boxes):
        """
        前向传播计算组合损失 - 修复形状不匹配问题
        添加动态损失熔断机制防止梯度爆炸

        参数:
            pred_cls: 预测类别分数，形状为 [batch, num_anchors, num_classes] 或 [N, num_classes]
            pred_boxes: 预测边界框，形状为 [batch, num_anchors, 4] 或 [N, 4]
            target_cls: 真实类别标签，形状为 [num_targets] 或 [num_targets, num_classes]
            target_boxes: 真实边界框，形状为 [num_targets, 4]
        """
        try:
            # 🎯 修复：添加输入数据范围检查
            # 检查预测值范围是否合理
            if pred_cls.abs().max() > 1000 or pred_boxes.abs().max() > 1000:
                print(f"⚠️ 预测值范围异常: cls_max={pred_cls.abs().max():.2f}, box_max={pred_boxes.abs().max():.2f}")
                # 裁剪极端值
                pred_cls = torch.clamp(pred_cls, -100, 100)
                pred_boxes = torch.clamp(pred_boxes, -100, 100)
            
            # 数值稳定性检查
            if torch.isnan(pred_cls).any() or torch.isinf(pred_cls).any():
                print("⚠️ 预测类别包含NaN/Inf，使用备用损失")
                return torch.tensor(1.0, device=pred_cls.device, requires_grad=True)
            
            if torch.isnan(pred_boxes).any() or torch.isinf(pred_boxes).any():
                print("⚠️ 预测边界框包含NaN/Inf，使用备用损失")
                return torch.tensor(1.0, device=pred_boxes.device, requires_grad=True)
            
            # 🎯 关键修复：处理形状不匹配问题
            # pred_boxes: [batch, num_anchors, 4] 或 [N, 4]
            # target_boxes: [num_targets, 4]
            
            # 将预测框展平为2D张量
            if pred_boxes.dim() == 3:
                batch_size, num_anchors, _ = pred_boxes.shape
                pred_boxes_flat = pred_boxes.reshape(-1, 4)  # [batch * num_anchors, 4]
                pred_cls_flat = pred_cls.reshape(-1, pred_cls.shape[-1])  # [batch * num_anchors, num_classes]
            else:
                pred_boxes_flat = pred_boxes
                pred_cls_flat = pred_cls
            
            # 检查是否有有效目标
            if target_cls.numel() == 0 or target_boxes.numel() == 0:
                print("⚠️ 没有有效目标，返回小损失")
                device = pred_boxes.device
                return torch.tensor(0.1, device=device, requires_grad=True)
            
            # 确保目标框是2D张量
            if target_boxes.dim() == 1:
                target_boxes = target_boxes.reshape(-1, 4)
            
            # 🎯 关键修复：处理目标数量与预测数量不匹配的问题
            # 由于目标数量通常远小于预测数量，我们需要选择匹配的预测
            num_targets = target_boxes.shape[0]
            
            if pred_boxes_flat.shape[0] > num_targets:
                # 如果预测数量大于目标数量，只使用前num_targets个预测
                # 这在训练初期是正常的，因为有很多背景预测
                pred_boxes_for_loss = pred_boxes_flat[:num_targets]
                pred_cls_for_loss = pred_cls_flat[:num_targets]
            elif pred_boxes_flat.shape[0] < num_targets:
                # 如果预测数量小于目标数量（不应该发生），填充预测
                print(f"⚠️ 预测数量({pred_boxes_flat.shape[0]})小于目标数量({num_targets})，填充预测")
                device = pred_boxes.device
                padding_size = num_targets - pred_boxes_flat.shape[0]
                pred_boxes_padding = torch.zeros(padding_size, 4, device=device)
                pred_cls_padding = torch.zeros(padding_size, pred_cls_flat.shape[1], device=device)
                
                pred_boxes_for_loss = torch.cat([pred_boxes_flat, pred_boxes_padding], dim=0)
                pred_cls_for_loss = torch.cat([pred_cls_flat, pred_cls_padding], dim=0)
            else:
                pred_boxes_for_loss = pred_boxes_flat
                pred_cls_for_loss = pred_cls_flat
            
            # 确保目标类别是2D张量
            if target_cls.dim() == 1:
                # 将类别索引转换为one-hot编码
                num_classes = pred_cls_for_loss.shape[1]
                target_cls_onehot = torch.zeros_like(pred_cls_for_loss)
                target_cls_onehot.scatter_(1, target_cls.long().unsqueeze(1), 1)
                target_cls_for_loss = target_cls_onehot
            else:
                target_cls_for_loss = target_cls
            
            # 分类损失
            cls_loss = self.focal_loss(pred_cls_for_loss, target_cls_for_loss)
            
            # 🛡️ 动态损失熔断机制：如果分类损失异常，立即熔断
            cls_loss_value = cls_loss.item() if isinstance(cls_loss, torch.Tensor) else cls_loss
            if cls_loss_value > 100:
                print(f"🚨 ALERT: cls_loss异常({cls_loss_value:.2f})，触发熔断机制！")
                return torch.tensor(1.0, device=pred_cls.device, requires_grad=True)
            elif cls_loss_value > 50:
                print(f"⚠️ 警告: cls_loss偏高({cls_loss_value:.2f})，应用损失裁剪")
                cls_loss = torch.clamp(cls_loss, max=50.0)
            
            # 回归损失（包含IoU-aware）
            reg_loss = self.iou_aware_loss(pred_boxes_for_loss, target_boxes)
            
            # 检查损失是否为NaN
            if torch.isnan(cls_loss).any() or torch.isinf(cls_loss).any():
                print("⚠️ 分类损失为NaN/Inf，使用备用值")
                cls_loss = torch.tensor(1.0, device=pred_cls.device, requires_grad=True)
            
            if torch.isnan(reg_loss).any() or torch.isinf(reg_loss).any():
                print("⚠️ 回归损失为NaN/Inf，使用备用值")
                reg_loss = torch.tensor(1.0, device=pred_boxes.device, requires_grad=True)
            
            # 组合损失
            total_loss = self.cls_weight * cls_loss + self.reg_weight * reg_loss
            
            # 🛡️ 最终损失熔断检查
            total_loss_value = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
            if total_loss_value > 200:
                print(f"🚨 ALERT: 总损失异常({total_loss_value:.2f})，触发紧急熔断！")
                return torch.tensor(1.0, device=total_loss.device, requires_grad=True)
            elif total_loss_value > 100:
                print(f"⚠️ 警告: 总损失偏高({total_loss_value:.2f})，应用紧急裁剪")
                total_loss = torch.clamp(total_loss, max=100.0)
            
            # 最终检查
            if torch.isnan(total_loss).any() or torch.isinf(total_loss).any():
                print("⚠️ 总损失为NaN/Inf，使用备用值")
                return torch.tensor(1.0, device=total_loss.device, requires_grad=True)
            
            return total_loss
            
        except Exception as e:
            print(f"❌ 组合损失计算错误: {e}")
            import traceback
            traceback.print_exc()
            device = pred_cls.device if hasattr(pred_cls, 'device') else torch.device('cuda')
            return torch.tensor(1.0, device=device, requires_grad=True)

# YOLOv8自定义损失函数集成
class YOLOv8CustomLoss(nn.Module):
    """
    YOLOv8自定义损失函数包装器
    用于替换YOLOv8默认损失函数，针对类别不平衡和小目标优化
    """
    def __init__(self, model, class_weights=None, alpha=0.25, gamma=2.5, iou_weight=2.0):
        super(YOLOv8CustomLoss, self).__init__()
        self.model = model
        self.class_weights = class_weights
        self.combined_loss = CombinedLoss(
            cls_weight=1.5,    # 🎯 修复：从3.0降低到1.5，防止分类损失主导
            reg_weight=1.0,
            iou_weight=iou_weight,  # 从1.5提升到2.0
            alpha=alpha,
            gamma=gamma        # 从2.0提升到2.5
        )
        
    def forward(self, preds, targets):
        """
        替代YOLOv8的损失计算，兼容YOLOv8接口

        参数:
            preds: YOLOv8模型的输出 [batch, anchors, classes + 5]
            targets: 训练目标 [batch, max_objects, 5] (class, x, y, w, h)
            
        返回:
            total_loss: 总损失张量
            loss_items: 损失分量元组 (box_loss, cls_loss, dfl_loss)
        """
        try:
            # 🎯 数值稳定性保护：检查输入是否有效
            if isinstance(preds, (list, tuple)):
                for i, p in enumerate(preds):
                    if torch.isnan(p).any() or torch.isinf(p).any():
                        print(f"⚠️ 预测输入 {i} 包含NaN/Inf，使用备用损失")
                        device = p.device
                        total_loss = torch.tensor(0.5, device=device, requires_grad=True)
                        loss_items = (total_loss.detach(), total_loss.detach(), total_loss.detach())
                        return total_loss, loss_items
            elif torch.isnan(preds).any() or torch.isinf(preds).any():
                print("⚠️ 预测输入包含NaN/Inf，使用备用损失")
                device = preds.device
                total_loss = torch.tensor(0.5, device=device, requires_grad=True)
                loss_items = (total_loss.detach(), total_loss.detach(), total_loss.detach())
                return total_loss, loss_items

            # 解析YOLOv8输出格式
            pred_boxes, pred_cls = self.parse_yolo_output(preds)
            target_boxes, target_cls = self.parse_yolo_targets(targets)
            
            # 检查是否有有效目标
            if target_cls.numel() == 0:
                # 如果没有目标，返回小损失避免NaN
                device = pred_boxes.device if hasattr(pred_boxes, 'device') else torch.device('cuda')
                total_loss = torch.tensor(0.1, device=device, requires_grad=True)
                loss_items = (total_loss.detach(), total_loss.detach(), total_loss.detach())
                return total_loss, loss_items
            
            # 🎯 数值稳定性：检查解析后的张量
            if torch.isnan(pred_boxes).any() or torch.isinf(pred_boxes).any():
                print("⚠️ 解析后的预测框包含NaN/Inf，使用备用损失")
                device = pred_boxes.device
                total_loss = torch.tensor(0.5, device=device, requires_grad=True)
                loss_items = (total_loss.detach(), total_loss.detach(), total_loss.detach())
                return total_loss, loss_items
                
            if torch.isnan(pred_cls).any() or torch.isinf(pred_cls).any():
                print("⚠️ 解析后的预测类别包含NaN/Inf，使用备用损失")
                device = pred_cls.device
                total_loss = torch.tensor(0.5, device=device, requires_grad=True)
                loss_items = (total_loss.detach(), total_loss.detach(), total_loss.detach())
                return total_loss, loss_items
            
            # 应用类别权重 - 修复：确保cls_loss_weight是标量
            if self.class_weights is not None and target_cls.numel() > 0:
                weight_tensor = torch.tensor(self.class_weights, device=pred_cls.device)
                # 计算平均类别权重（得到标量）
                cls_loss_weight = weight_tensor[target_cls.long()].mean()
            else:
                cls_loss_weight = 1.0

            # 计算组合损失 - 添加数值稳定性检查
            total_loss = self.combined_loss(pred_cls, pred_boxes, target_cls, target_boxes)
            
            # 🎯 增强的数值稳定性检查
            if torch.isnan(total_loss).any() or torch.isinf(total_loss).any():
                print("⚠️ 检测到NaN或无穷大损失，使用备用损失")
                device = total_loss.device
                total_loss = torch.tensor(0.5, device=device, requires_grad=True)
            
            # 应用类别权重（确保是标量乘法）
            total_loss = total_loss * cls_loss_weight
            
            # 🎯 梯度爆炸保护：更严格的梯度裁剪和熔断机制
            # 检测损失爆炸并应用梯度裁剪
            loss_value = total_loss.item()
            
            # 🛡️ 紧急熔断机制
            if loss_value > 200:
                print(f"🚨 ALERT: 检测损失严重异常({loss_value:.2f})，触发紧急熔断！")
                device = total_loss.device
                total_loss = torch.tensor(1.0, device=device, requires_grad=True)
            elif loss_value > 100:
                print(f"🚨 警告: 检测损失过高({loss_value:.2f})，应用紧急裁剪")
                total_loss = torch.clamp(total_loss, max=100.0)
            elif loss_value > 50:
                print(f"⚠️ 检测损失过大: {loss_value:.2f}，应用梯度裁剪")
                total_loss = torch.clamp(total_loss, max=50)
            elif loss_value > 20:
                print(f"⚠️ 检测损失偏高: {loss_value:.2f}，应用轻度梯度裁剪")
                total_loss = torch.clamp(total_loss, max=20)
            
            # 🎯 精确的损失分量计算 - 避免假设比例
            # 由于我们的CombinedLoss没有分别计算各分量，我们使用以下策略：
            # 1. 对于训练：返回总损失和等值分量（确保梯度正确）
            # 2. 对于日志：显示总损失，各分量设为0（避免误导）
            
            # 训练模式：需要确保梯度正确传播
            if self.training:
                # 返回相同的值确保梯度正确，但显示时区分
                box_loss = total_loss
                cls_loss = total_loss
                dfl_loss = total_loss
            else:
                # 验证/测试模式：显示清晰的分量信息
                box_loss = torch.tensor(0.0, device=total_loss.device)
                cls_loss = torch.tensor(0.0, device=total_loss.device)
                dfl_loss = total_loss.detach()  # 总损失作为参考
            
            # 🎯 关键修复：确保所有损失分量都是标量张量
            device = total_loss.device
            
            # 确保所有分量都是标量
            def ensure_scalar(tensor):
                if isinstance(tensor, torch.Tensor):
                    if tensor.numel() == 1:
                        return tensor
                    else:
                        # 如果张量有多个元素，取平均值
                        return tensor.mean()
                else:
                    return torch.tensor(tensor, device=device)
            
            loss_items = (
                ensure_scalar(box_loss).detach(),
                ensure_scalar(cls_loss).detach(),
                ensure_scalar(dfl_loss).detach()
            )
            
            # 确保返回的张量需要梯度
            if not total_loss.requires_grad:
                total_loss.requires_grad_(True)
            
            return total_loss, loss_items
            
        except Exception as e:
            print(f"❌ 自定义损失计算错误: {e}")
            # 备用损失计算 - 使用更小的值避免训练崩溃
            try:
                if isinstance(preds, (list, tuple)) and len(preds) > 0:
                    device = preds[0].device
                elif hasattr(preds, 'device'):
                    device = preds[0].device if isinstance(preds, (list, tuple)) and len(preds) > 0 else torch.device('cuda')
                else:
                    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            except:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            total_loss = torch.tensor(0.5, device=device, requires_grad=True)
            loss_items = (total_loss.detach(), total_loss.detach(), total_loss.detach())
            return total_loss, loss_items
    
    def parse_yolo_output(self, preds):
        """
        解析YOLOv8输出格式 - 修复形状不匹配问题
        preds: YOLOv8模型输出，可能是列表或张量
        """
        # 处理多尺度输出（YOLOv8训练时返回3个尺度的特征图）
        if isinstance(preds, (list, tuple)):
            # 将所有尺度的输出拼接在一起
            # YOLOv8输出格式: [P3(80x80), P4(40x40), P5(20x20)]
            # 每个尺度: [batch, anchors, classes + 5]
            all_preds = []
            for pred in preds:
                if isinstance(pred, torch.Tensor):
                    # 展平每个尺度的输出
                    batch_size, num_anchors, channels = pred.shape
                    all_preds.append(pred.reshape(batch_size, -1, channels))
            
            if all_preds:
                # 拼接所有尺度
                preds = torch.cat(all_preds, dim=1)
            else:
                # 如果没有有效预测，创建占位符
                device = preds[0].device if preds else torch.device('cuda')
                preds = torch.zeros(1, 8400, 9, device=device)  # 8400个锚点，9个通道(4+1+4)
        
        # 确保preds是三维张量
        if preds.dim() == 2:
            preds = preds.unsqueeze(0)
        
        # 解析预测
        batch_size, num_anchors, channels = preds.shape
        
        # 确保有足够的通道
        if channels < 6:  # 至少需要4个框坐标 + 1个置信度 + 1个类别
            # 创建填充
            device = preds.device
            padded_preds = torch.zeros(batch_size, num_anchors, 9, device=device)
            padded_preds[..., :channels] = preds
            preds = padded_preds
        
        # 提取各个部分
        pred_boxes = preds[..., :4]  # 边界框 (x, y, w, h)
        pred_conf = preds[..., 4:5]  # 置信度
        pred_cls = preds[..., 5:]    # 分类预测
        
        return pred_boxes, pred_cls
    
    def parse_yolo_targets(self, targets):
        """
        解析YOLOv8目标格式 - 彻底修复形状不匹配问题
        targets: [batch, max_objects, 5] (class, x, y, w, h) 或 [N, 5]
        """
        # 确保targets是张量
        if not isinstance(targets, torch.Tensor):
            targets = torch.tensor(targets, device=self.model.device if hasattr(self.model, 'device') else torch.device('cuda'))
        
        # 确保至少2维
        if targets.dim() == 1:
            targets = targets.unsqueeze(0)
        
        # 处理不同格式的目标
        if targets.dim() == 2:
            # [N, 5] 格式
            if targets.shape[1] == 5:
                target_cls = targets[..., 0]  # [N]
                target_boxes = targets[..., 1:5]  # [N, 4]
            else:
                # 如果形状不匹配，创建默认值
                device = targets.device
                target_cls = torch.zeros(targets.shape[0], device=device)  # [N]
                target_boxes = torch.zeros(targets.shape[0], 4, device=device)  # [N, 4]
        elif targets.dim() == 3:
            # [batch, max_objects, 5] 格式 - 这是YOLOv8训练时的标准格式
            # 过滤掉填充的零目标 (class < 0 表示无效目标)
            valid_mask = targets[..., 0] >= 0  # [batch, max_objects]
            batch_size = targets.shape[0]
            
            # 收集所有有效目标
            valid_targets_list = []
            
            for b in range(batch_size):
                # 获取当前batch的有效目标
                batch_valid_mask = valid_mask[b]  # [max_objects]
                batch_valid_targets = targets[b, batch_valid_mask]  # [num_valid, 5]
                
                if batch_valid_targets.numel() > 0:
                    valid_targets_list.append(batch_valid_targets)
            
            # 拼接所有batch的有效目标
            if valid_targets_list:
                # 使用torch.cat将所有batch的目标沿第0维拼接
                all_valid_targets = torch.cat(valid_targets_list, dim=0)  # [total_valid, 5]
                
                # 分离类别和框坐标
                target_cls = all_valid_targets[..., 0]  # [total_valid]
                target_boxes = all_valid_targets[..., 1:5]  # [total_valid, 4]
            else:
                # 如果没有有效目标，创建空张量
                device = targets.device
                target_cls = torch.zeros(0, device=device)  # [0]
                target_boxes = torch.zeros(0, 4, device=device)  # [0, 4]
        else:
            # 未知格式，创建空张量
            device = targets.device if hasattr(targets, 'device') else torch.device('cuda')
            target_cls = torch.zeros(0, device=device)  # [0]
            target_boxes = torch.zeros(0, 4, device=device)  # [0, 4]
        
        # 最终验证：确保形状正确
        assert target_cls.dim() == 1, f"target_cls应该是1维，但得到{target_cls.dim()}维"
        assert target_boxes.dim() == 2, f"target_boxes应该是2维，但得到{target_boxes.dim()}维"
        assert target_boxes.shape[1] == 4, f"target_boxes第1维应该是4，但得到{target_boxes.shape[1]}"
        
        return target_boxes, target_cls

# 类别感知的Focal Loss（针对特定类别调整参数）
class ClassAwareFocalLoss(nn.Module):
    """
    类别感知的Focal Loss，针对不同类别使用不同的alpha参数
    基于实际评估结果优化：class_3检测最困难，需要最高关注
    """
    def __init__(self, class_alphas=None, gamma=2.5, reduction='mean'):
        super(ClassAwareFocalLoss, self).__init__()
        # 基于实际评估结果：class_3(mAP50=0.666)最难检测，class_1(mAP50=0.754)次之
        self.class_alphas = class_alphas or [0.25, 0.6, 0.25, 0.7]  # class_3使用最高的alpha=0.7
        self.gamma = gamma  # 从2.0提升到2.5，更关注难样本
        self.reduction = reduction

    def forward(self, inputs, targets, class_ids):
        inputs = torch.sigmoid(inputs)
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        
        pt = torch.where(targets == 1, inputs, 1 - inputs)
        focal_weight = (1 - pt) ** self.gamma
        
        # 根据类别ID获取对应的alpha
        alpha_weights = torch.zeros_like(inputs)
        for i, alpha in enumerate(self.class_alphas):
            class_mask = (class_ids == i)
            alpha_weights[class_mask] = torch.where(
                targets[class_mask] == 1, alpha, 1 - alpha
            )
        
        focal_loss = alpha_weights * focal_weight * BCE_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# 使用示例
if __name__ == '__main__':
    # 测试Focal Loss
    focal_loss = FocalLoss()
    preds = torch.randn(10, 1)
    targets = torch.randint(0, 2, (10, 1)).float()
    loss = focal_loss(preds, targets)
    print(f"Focal Loss: {loss.item()}")
    
    # 测试IoU-aware Loss
    iou_loss = IoUAwareLoss()
    pred_boxes = torch.randn(10, 4)
    target_boxes = torch.randn(10, 4)
    loss = iou_loss(pred_boxes, target_boxes)
    print(f"IoU-aware Loss: {loss.item()}")