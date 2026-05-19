#!/usr/bin/env python3
"""
极端图像预处理模块
处理过曝、欠曝和其他异常图像，防止NaN损失
"""

import torch
import cv2
import numpy as np
from typing import Tuple, Union
import warnings


class ExtremeImageProcessor:
    """
    极端图像预处理器
    检测并处理过曝、欠曝和异常图像
    """
    
    def __init__(self,
                 brightness_threshold_high: float = 250.0,
                 brightness_threshold_low: float = 5.0,
                 gamma_overexposed: float = 0.5,
                 gamma_underexposed: float = 2.0,
                 clip_min: float = 5.0,
                 clip_max: float = 250.0):
        """
        初始化预处理器
        
        Args:
            brightness_threshold_high: 过曝亮度阈值 (0-255)
            brightness_threshold_low: 欠曝亮度阈值 (0-255)
            gamma_overexposed: 过曝图像的gamma校正参数
            gamma_underexposed: 欠曝图像的gamma校正参数
            clip_min: 像素值裁剪最小值
            clip_max: 像素值裁剪最大值
        """
        self.brightness_threshold_high = brightness_threshold_high
        self.brightness_threshold_low = brightness_threshold_low
        self.gamma_overexposed = gamma_overexposed
        self.gamma_underexposed = gamma_underexposed
        self.clip_min = clip_min
        self.clip_max = clip_max
        
        print(f"🛡️ 极端图像预处理器初始化完成")
        print(f"   过曝阈值: {brightness_threshold_high}")
        print(f"   欠曝阈值: {brightness_threshold_low}")
        print(f"   Gamma校正: 过曝={gamma_overexposed}, 欠曝={gamma_underexposed}")
    
    def process_image(self, image: Union[np.ndarray, torch.Tensor]) -> Tuple[Union[np.ndarray, torch.Tensor], dict]:
        """
        处理单张图像
        
        Args:
            image: 输入图像 (H, W, C) 或 (C, H, W)
            
        Returns:
            processed_image: 处理后的图像
            metadata: 处理元数据
        """
        if isinstance(image, torch.Tensor):
            return self._process_torch_tensor(image)
        elif isinstance(image, np.ndarray):
            return self._process_numpy_array(image)
        else:
            raise ValueError(f"不支持的图像类型: {type(image)}")
    
    def _process_numpy_array(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """处理NumPy数组"""
        original_shape = image.shape
        original_dtype = image.dtype
        
        # 确保图像在正确范围
        image = np.clip(image, 0, 255)
        
        # 计算亮度
        if len(image.shape) == 3:
            if image.shape[2] == 3:  # RGB
                brightness = np.mean(image)
            else:  # 单通道
                brightness = np.mean(image)
        else:  # 灰度
            brightness = np.mean(image)
        
        metadata = {
            'original_brightness': brightness,
            'original_shape': original_shape,
            'original_dtype': str(original_dtype),
            'processing_type': 'normal'
        }
        
        # 检测极端亮度
        if brightness > self.brightness_threshold_high:
            # 过曝图像处理
            warnings.warn(f"检测到过曝图像: 亮度={brightness:.2f}")
            image = self._correct_overexposure(image)
            metadata['processing_type'] = 'overexposed'
            metadata['gamma_applied'] = self.gamma_overexposed
        
        elif brightness < self.brightness_threshold_low:
            # 欠曝图像处理
            warnings.warn(f"检测到欠曝图像: 亮度={brightness:.2f}")
            image = self._correct_underexposure(image)
            metadata['processing_type'] = 'underexposed'
            metadata['gamma_applied'] = self.gamma_underexposed
        
        # 最终裁剪
        image = np.clip(image, self.clip_min, self.clip_max)
        
        # 转换回原始dtype
        if original_dtype == np.uint8:
            image = image.astype(np.uint8)
        
        metadata['processed_brightness'] = np.mean(image)
        
        return image, metadata
    
    def _process_torch_tensor(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """处理PyTorch张量"""
        # 转换为numpy处理
        if tensor.dim() == 3:
            if tensor.shape[0] == 3:  # (C, H, W)
                image = tensor.permute(1, 2, 0).cpu().numpy()
            else:  # (H, W, C)
                image = tensor.cpu().numpy()
        elif tensor.dim() == 4:
            # 批量处理
            results = [self._process_numpy_array(t.permute(1, 2, 0).cpu().numpy()) for t in tensor]
            images = [r[0] for r in results]
            metadatas = [r[1] for r in results]
            
            # 转换回张量
            processed_tensors = []
            for img in images:
                img_tensor = torch.from_numpy(img).permute(2, 0, 1)
                processed_tensors.append(img_tensor)
            
            return torch.stack(processed_tensors), {'batch_metadatas': metadatas}
        else:
            raise ValueError(f"不支持的tensor维度: {tensor.dim()}")
        
        # 处理numpy图像
        processed_image, metadata = self._process_numpy_array(image)
        
        # 转换回tensor
        if len(processed_image.shape) == 3:
            processed_tensor = torch.from_numpy(processed_image).permute(2, 0, 1)
        else:
            processed_tensor = torch.from_numpy(processed_image)
        
        return processed_tensor, metadata
    
    def _correct_overexposure(self, image: np.ndarray) -> np.ndarray:
        """
        校正过曝图像
        
        Args:
            image: 过曝图像
            
        Returns:
            corrected_image: 校正后的图像
        """
        # 归一化到[0,1]
        image_normalized = image.astype(np.float32) / 255.0
        
        # Gamma校正 (gamma < 1 使暗部更亮)
        image_corrected = np.power(image_normalized, self.gamma_overexposed)
        
        # 转换回[0,255]
        image_corrected = (image_corrected * 255.0).astype(np.float32)
        
        return image_corrected
    
    def _correct_underexposure(self, image: np.ndarray) -> np.ndarray:
        """
        校正欠曝图像
        
        Args:
            image: 欠曝图像
            
        Returns:
            corrected_image: 校正后的图像
        """
        # 归一化到[0,1]
        image_normalized = image.astype(np.float32) / 255.0
        
        # Gamma校正 (gamma > 1 使亮部更暗)
        image_corrected = np.power(image_normalized, self.gamma_underexposed)
        
        # 转换回[0,255]
        image_corrected = (image_corrected * 255.0).astype(np.float32)
        
        return image_corrected
    
    def is_extreme_image(self, image: Union[np.ndarray, torch.Tensor]) -> Tuple[bool, str, float]:
        """
        检测是否为极端图像
        
        Args:
            image: 输入图像
            
        Returns:
            is_extreme: 是否为极端图像
            extreme_type: 极端类型 ('overexposed', 'underexposed', 'normal')
            brightness: 亮度值
        """
        if isinstance(image, torch.Tensor):
            if image.dim() == 3:
                if image.shape[0] == 3:  # (C, H, W)
                    brightness = torch.mean(image).item()
                else:  # (H, W, C)
                    brightness = torch.mean(image).item()
            elif image.dim() == 4:  # (B, C, H, W)
                brightness = torch.mean(image).item()
            else:
                brightness = torch.mean(image).item()
        else:  # numpy array
            brightness = np.mean(image)
        
        if brightness > self.brightness_threshold_high:
            return True, 'overexposed', brightness
        elif brightness < self.brightness_threshold_low:
            return True, 'underexposed', brightness
        else:
            return False, 'normal', brightness
    
    def get_statistics(self, images: list) -> dict:
        """
        获取图像列表的统计信息
        
        Args:
            images: 图像列表
            
        Returns:
            stats: 统计信息
        """
        brightnesses = []
        extreme_count = 0
        overexposed_count = 0
        underexposed_count = 0
        
        for img in images:
            is_extreme, extreme_type, brightness = self.is_extreme_image(img)
            brightnesses.append(brightness)
            
            if is_extreme:
                extreme_count += 1
                if extreme_type == 'overexposed':
                    overexposed_count += 1
                else:
                    underexposed_count += 1
        
        return {
            'total_images': len(images),
            'extreme_images': extreme_count,
            'overexposed': overexposed_count,
            'underexposed': underexposed_count,
            'normal': len(images) - extreme_count,
            'brightness_mean': np.mean(brightnesses),
            'brightness_std': np.std(brightnesses),
            'brightness_min': np.min(brightnesses),
            'brightness_max': np.max(brightnesses)
        }


# 便捷函数
def create_safe_dataloader(original_dataloader, processor: ExtremeImageProcessor):
    """
    创建安全的DataLoader，自动处理极端图像
    
    Args:
        original_dataloader: 原始DataLoader
        processor: 极端图像预处理器
        
    Returns:
        safe_dataloader: 安全的DataLoader
    """
    class SafeDataLoader:
        def __init__(self, dataloader, image_processor):
            self.dataloader = dataloader
            self.image_processor = image_processor
        
        def __iter__(self):
            for batch in self.dataloader:
                images, targets = batch
                
                # 处理图像
                processed_images = []
                metadatas = []
                
                for img in images:
                    processed_img, metadata = self.image_processor.process_image(img)
                    processed_images.append(processed_img)
                    metadatas.append(metadata)
                
                # 转换为tensor
                if isinstance(processed_images[0], np.ndarray):
                    processed_images = torch.stack([torch.from_numpy(img) for img in processed_images])
                else:
                    processed_images = torch.stack(processed_images)
                
                yield processed_images, targets, metadatas
        
        def __len__(self):
            return len(self.dataloader)
    
    return SafeDataLoader(original_dataloader, processor)


# 测试函数
def test_extreme_image_processor():
    """测试极端图像处理器"""
    print("🧪 测试极端图像处理器")
    
    # 创建处理器
    processor = ExtremeImageProcessor()
    
    # 创建测试图像
    # 1. 正常图像
    normal_image = np.random.randint(50, 200, (224, 224, 3), dtype=np.uint8)
    
    # 2. 过曝图像
    overexposed_image = np.random.randint(240, 255, (224, 224, 3), dtype=np.uint8)
    
    # 3. 欠曝图像
    underexposed_image = np.random.randint(0, 10, (224, 224, 3), dtype=np.uint8)
    
    # 测试处理
    test_images = [
        ('正常', normal_image),
        ('过曝', overexposed_image),
        ('欠曝', underexposed_image)
    ]
    
    for name, image in test_images:
        processed_image, metadata = processor.process_image(image)
        is_extreme, extreme_type, brightness = processor.is_extreme_image(image)
        
        print(f"\n{name}图像:")
        print(f"  原始亮度: {brightness:.2f}")
        print(f"  是否极端: {is_extreme}")
        print(f"  极端类型: {extreme_type}")
        print(f"  处理后亮度: {metadata['processed_brightness']:.2f}")
        print(f"  处理类型: {metadata['processing_type']}")
    
    print("\n✅ 测试完成")


if __name__ == '__main__':
    test_extreme_image_processor()