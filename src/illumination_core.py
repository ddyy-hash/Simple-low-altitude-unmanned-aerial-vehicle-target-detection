import torch
import torch.nn as nn

class IlluminationInvariantLoss(nn.Module):
    def __init__(self, lambda_sparse=0.1, lambda_smooth=0.1):
        super().__init__()
        self.lambda_sparse = lambda_sparse
        self.lambda_smooth = lambda_smooth
        
    def forward(self, illumination_mask, input_images=None):
        """
        计算光照不变性模块的联合约束损失
        🛡️ 增强版：添加数值稳定性保护
        
        Args:
            illumination_mask: 光照掩码张量 [B, 3, H, W]
            input_images: 原始输入图像 [B, 3, H, W] (可选，用于平滑性约束)
        
        Returns:
            total_loss: 总约束损失
            sparse_loss: 稀疏性损失
            smooth_loss: 平滑性损失
        """
        batch_size = illumination_mask.size(0)
        
        # 🛡️ 输入验证：检查掩码范围
        if torch.isnan(illumination_mask).any() or torch.isinf(illumination_mask).any():
            print("❌ 警告：光照掩码包含NaN/Inf，返回安全损失")
            return torch.tensor(0.01, device=illumination_mask.device, requires_grad=True), \
                   torch.tensor(0.01, device=illumination_mask.device, requires_grad=True), \
                   torch.tensor(0.0, device=illumination_mask.device, requires_grad=True)
        
        # 稀疏性约束: L_sparse = λ1 * ||M(X) - 1||1
        # 鼓励掩码接近1，即尽量少修改原始图像
        sparse_loss = torch.mean(torch.abs(illumination_mask - 1.0))
        
        # 🛡️ 稀疏性损失裁剪：防止过大
        sparse_loss = torch.clamp(sparse_loss, 0, 1.0)
        
        # 平滑性约束: L_smooth = λ2 * (||∇x M||F² + ||∇y M||F²)
        if input_images is not None:
            # 🛡️ 输入验证：检查输入图像
            if torch.isnan(input_images).any() or torch.isinf(input_images).any():
                print("❌ 警告：输入图像包含NaN/Inf，跳过平滑性约束")
                smooth_loss = torch.tensor(0.0, device=illumination_mask.device, requires_grad=True)
            else:
                # 计算掩码在x和y方向的梯度
                grad_x = torch.abs(illumination_mask[:, :, :, 1:] - illumination_mask[:, :, :, :-1])
                grad_y = torch.abs(illumination_mask[:, :, 1:, :] - illumination_mask[:, :, :-1, :])
                
                # 🛡️ 梯度裁剪：防止梯度爆炸
                grad_x = torch.clamp(grad_x, 0, 1.0)
                grad_y = torch.clamp(grad_y, 0, 1.0)
                
                smooth_loss = torch.mean(grad_x**2) + torch.mean(grad_y**2)
                
                # 🛡️ 平滑性损失裁剪
                smooth_loss = torch.clamp(smooth_loss, 0, 1.0)
        else:
            smooth_loss = torch.tensor(0.0, device=illumination_mask.device, requires_grad=True)
        
        # 🛡️ 总损失计算：添加数值稳定性保护
        total_loss = self.lambda_sparse * sparse_loss + self.lambda_smooth * smooth_loss
        
        # 🛡️ 最终损失裁剪：防止损失过大导致梯度爆炸
        total_loss = torch.clamp(total_loss, 0, 10.0)
        
        # 🛡️ 安全检查：确保损失不为NaN或Inf
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"❌ 警告：总损失为NaN/Inf，返回安全值")
            total_loss = torch.tensor(0.01, device=illumination_mask.device, requires_grad=True)
            sparse_loss = torch.clamp(sparse_loss, 0, 1.0)
            smooth_loss = torch.clamp(smooth_loss, 0, 1.0)
        
        return total_loss, sparse_loss, smooth_loss


class IlluminationInvariantModule(nn.Module):
    def __init__(self):
        super().__init__()
        # 分支1: 光照特征提取 - 添加BatchNorm稳定训练
        self.illumination_branch = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        
        # 分支2: 内容特征提取 - 添加BatchNorm稳定训练
        self.content_branch = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        
        # 特征融合和掩码生成 - 添加BatchNorm稳定训练
        self.fusion = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid()  # 输出在[0,1]范围内
        )

    def forward(self, x):
        # 🛡️ 输入验证：检查并限制输入范围
        if x.min() < -0.1 or x.max() > 1.1:
            print(f"⚠️ 警告：输入范围异常 [{x.min():.3f}, {x.max():.3f}]，已裁剪")
            x = torch.clamp(x, 0.0, 1.0)
        
        # 提取光照特征和内容特征
        illumination_feat = self.illumination_branch(x)
        content_feat = self.content_branch(x)
        
        # 🛡️ 特征裁剪：限制特征范围防止梯度爆炸
        illumination_feat = torch.clamp(illumination_feat, -2.0, 2.0)
        content_feat = torch.clamp(content_feat, -2.0, 2.0)
        
        # 特征融合
        fused_feat = torch.cat([illumination_feat, content_feat], dim=1)
        
        # 生成光照不变性掩码
        illumination_mask = self.fusion(fused_feat)
        
        # 🛡️ 更严格的掩码限制：从[0.8, 1.2]收紧到[0.9, 1.1]
        # 防止过度改变图像，提高数值稳定性
        illumination_mask = torch.clamp(illumination_mask, 0.9, 1.1)

        # 应用掩码：输出 = 输入 × 掩码
        normalized_images = x * illumination_mask
        
        # 🛡️ 输出裁剪：避免接近0和1的极端值
        # 范围[0.01, 0.99]可以防止梯度计算中的数值问题
        normalized_images = torch.clamp(normalized_images, 0.01, 0.99)
        
        # 🛡️ 最终安全检查：确保没有NaN或Inf
        if torch.isnan(normalized_images).any() or torch.isinf(normalized_images).any():
            print("❌ 错误：归一化图像包含NaN/Inf，使用原始图像")
            normalized_images = torch.clamp(x, 0.01, 0.99)
        
        return normalized_images, illumination_mask


class SimpleIlluminationInvariantModule(nn.Module):
    def __init__(self):
        super().__init__()
        # 简化网络结构：2层卷积替代原始4层 - 添加BatchNorm稳定训练
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 🛡️ 输入验证：检查并限制输入范围
        if x.min() < -0.1 or x.max() > 1.1:
            print(f"⚠️ 警告：简化模块输入范围异常 [{x.min():.3f}, {x.max():.3f}]，已裁剪")
            x = torch.clamp(x, 0.0, 1.0)
        
        # 学习光照不变性掩码并应用
        illumination_mask = self.conv(x)
        
        # 🛡️ 掩码限制：防止过度调整
        illumination_mask = torch.clamp(illumination_mask, 0.9, 1.1)
        
        # 应用掩码
        normalized_images = x * illumination_mask
        
        # 🛡️ 输出裁剪：避免极端值
        normalized_images = torch.clamp(normalized_images, 0.01, 0.99)
        
        # 🛡️ 安全检查
        if torch.isnan(normalized_images).any() or torch.isinf(normalized_images).any():
            print("❌ 错误：简化模块输出包含NaN/Inf，使用原始图像")
            normalized_images = torch.clamp(x, 0.01, 0.99)
        
        return normalized_images, illumination_mask