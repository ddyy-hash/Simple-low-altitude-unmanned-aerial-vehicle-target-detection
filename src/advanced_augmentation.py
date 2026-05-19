import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import random

class ClassAwareAugmentation:
    """
    类别感知的数据增强配置
    专门针对class_1和class_3进行优化，解决类别不平衡和小目标问题
    """
    
    def __init__(self, img_size=1280):
        self.img_size = img_size
        self.class_names = ['class_0', 'class_1', 'class_2', 'class_3']
        
        # 基础增强配置（适用于所有类别）
        self.base_transform = A.Compose([
            A.HorizontalFlip(p=0.7),
            A.VerticalFlip(p=0.4),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=0.03,
                sat_shift_limit=0.8,
                val_shift_limit=0.5,
                p=0.5
            ),
            A.CLAHE(p=0.3),
            A.ToGray(p=0.1),
            A.ImageCompression(quality_lower=75, quality_upper=95, p=0.2),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.Blur(blur_limit=3, p=0.2),
            A.MedianBlur(blur_limit=3, p=0.1),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels']
        ))
        
        # 针对class_1和class_3的特殊增强（小目标优化）
        self.small_object_transform = A.Compose([
            A.RandomRotate90(p=0.8),
            A.RandomScale(scale_limit=0.5, p=0.7),  # 大幅缩放增强
            A.Affine(
                scale=(0.7, 1.3),
                translate_percent=0.4,
                rotate=(-25, 25),
                shear=(-10, 10),
                p=0.8
            ),
            A.Perspective(scale=(0.05, 0.1), p=0.4),
            A.RandomGridShuffle(grid=(3, 3), p=0.3),
            A.CoarseDropout(
                max_holes=8,
                max_height=0.1,
                max_width=0.1,
                min_holes=2,
                min_height=0.05,
                min_width=0.05,
                fill_value=0,
                p=0.4
            ),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels']
        ))
        
        # 针对大目标的增强（class_0和class_2）
        self.large_object_transform = A.Compose([
            A.Rotate(limit=15, p=0.6),
            A.Affine(
                scale=(0.8, 1.2),
                translate_percent=0.2,
                rotate=(-15, 15),
                shear=(-5, 5),
                p=0.6
            ),
            A.Perspective(scale=(0.02, 0.05), p=0.3),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels']
        ))

    def __call__(self, image, bboxes, class_labels):
        """
        应用类别感知的数据增强
        
        参数:
            image: 输入图像
            bboxes: 边界框列表 [x_center, y_center, width, height]
            class_labels: 类别标签列表
        
        返回:
            增强后的图像和边界框
        """
        # 首先应用基础增强
        augmented = self.base_transform(
            image=image,
            bboxes=bboxes,
            class_labels=class_labels
        )
        
        image = augmented['image']
        bboxes = augmented['bboxes']
        class_labels = augmented['class_labels']
        
        # 检查是否有class_1或class_3的目标
        has_small_objects = any(cls in [1, 3] for cls in class_labels)
        has_large_objects = any(cls in [0, 2] for cls in class_labels)
        
        # 对小目标应用特殊增强（70%概率）
        if has_small_objects and random.random() < 0.7:
            small_object_indices = [i for i, cls in enumerate(class_labels) if cls in [1, 3]]
            small_bboxes = [bboxes[i] for i in small_object_indices]
            small_labels = [class_labels[i] for i in small_object_indices]
            
            augmented_small = self.small_object_transform(
                image=image,
                bboxes=small_bboxes,
                class_labels=small_labels
            )
            
            # 更新小目标的边界框
            for idx, small_idx in enumerate(small_object_indices):
                bboxes[small_idx] = augmented_small['bboxes'][idx]
            
            image = augmented_small['image']
        
        # 对大目标应用增强（50%概率）
        if has_large_objects and random.random() < 0.5:
            large_object_indices = [i for i, cls in enumerate(class_labels) if cls in [0, 2]]
            large_bboxes = [bboxes[i] for i in large_object_indices]
            large_labels = [class_labels[i] for i in large_object_indices]
            
            augmented_large = self.large_object_transform(
                image=image,
                bboxes=large_bboxes,
                class_labels=large_labels
            )
            
            # 更新大目标的边界框
            for idx, large_idx in enumerate(large_object_indices):
                bboxes[large_idx] = augmented_large['bboxes'][idx]
            
            image = augmented_large['image']
        
        return image, bboxes, class_labels

    def get_yolov8_augmentation_config(self):
        """
        生成YOLOv8兼容的数据增强配置
        """
        return {
            'hsv_h': 0.03,        # 增加HSV-Hue增强
            'hsv_s': 0.9,         # 增加HSV-Saturation增强
            'hsv_v': 0.6,         # 增加HSV-Value增强
            'degrees': 25.0,      # 大幅增加旋转角度
            'translate': 0.4,     # 大幅增加平移比例
            'scale': 0.8,         # 增加缩放范围
            'shear': 12.0,        # 大幅增加剪切角度
            'perspective': 0.002, # 增加透视变换
            'flipud': 0.4,        # 增加上下翻转概率
            'fliplr': 0.8,        # 增加左右翻转概率
            'mosaic': 1.0,        # 使用马赛克增强
            'mixup': 0.4,         # 增加MixUp概率
            'copy_paste': 0.4,    # 增加复制粘贴概率
            'auto_augment': 'randaugment',  # 使用随机增强
            'erasing': 0.5,       # 增加随机擦除概率
            'cutout_fraction': 0.2,  # 增加CutOut比例
        }

# 使用示例
if __name__ == '__main__':
    # 创建增强实例
    augmentor = ClassAwareAugmentation(img_size=1280)
    
    # 获取YOLOv8配置
    yolov8_config = augmentor.get_yolov8_augmentation_config()
    print("YOLOv8数据增强配置:")
    for key, value in yolov8_config.items():
        print(f"  {key}: {value}")
    
    print("\n类别感知增强已配置完成！")
    print("特别注意: 针对class_1和class_3进行了特殊优化")