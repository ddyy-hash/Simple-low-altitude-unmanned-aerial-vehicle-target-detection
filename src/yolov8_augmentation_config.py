"""
YOLOv8内置数据增强配置优化
针对class_1和class_3进行特殊优化，避免外部依赖
"""

def get_optimized_augmentation_config():
    """
    获取针对class_1和class_3优化的YOLOv8数据增强配置
    基于数据集分析结果，特别关注小目标检测
    """
    return {
        # 色彩增强 - 基于实际评估结果大幅强化
        'hsv_h': 0.035,       # 从0.03进一步提升
        'hsv_s': 0.95,        # 从0.9进一步提升
        'hsv_v': 0.65,        # 从0.6进一步提升
        
        # 几何变换增强 - 针对class_1和class_3小目标检测困难
        'degrees': 30.0,      # 从25°大幅增加到30°
        'translate': 0.45,    # 从0.4进一步增加
        'scale': 0.9,         # 从0.8大幅增加到0.9
        'shear': 15.0,        # 从12°大幅增加到15°
        'perspective': 0.003, # 从0.002进一步增加
        
        # 翻转增强 - 提升模型对方向变化的鲁棒性
        'flipud': 0.5,        # 从0.4进一步增加
        'fliplr': 0.85,       # 从0.8进一步增加
        
        # 高级增强技术 - 特别针对小目标优化
        'mosaic': 1.0,        # 保持马赛克增强
        'mixup': 0.5,         # 从0.4进一步增加
        'copy_paste': 0.7,    # 从0.4大幅增加到0.7
        'erasing': 0.8,       # 从0.5大幅增加到0.8
        
        # 其他增强设置
        'auto_augment': 'randaugment',  # 使用随机增强
        'label_smoothing': 0.2,         # 从0.15增加到0.2
    }

def get_class_specific_augmentation_advice():
    """
    获取针对不同类别的增强建议
    基于数据集分析结果
    """
    return {
        'class_0': {
            'description': '中等尺寸目标，表现较好',
            'recommendations': [
                '适度旋转和平移增强',
                '保持现有色彩增强水平'
            ]
        },
        'class_1': {
            'description': '小尺寸目标，数量多但检测困难，mAP50=0.754',
            'recommendations': [
                '大幅强化缩放增强（scale=0.9）',
                '大幅增加旋转和剪切增强（degrees=30°）',
                '大幅强化复制粘贴增强（copy_paste=0.7）',
                '大幅强化随机擦除（erasing=0.8）',
                '增加MixUp概率到0.5提升小目标可见性'
            ]
        },
        'class_2': {
            'description': '大尺寸目标，表现最好',
            'recommendations': [
                '适度几何变换增强',
                '保持现有增强水平'
            ]
        },
        'class_3': {
            'description': '小尺寸目标，数量最少，检测最困难，mAP50=0.666',
            'recommendations': [
                '最大化所有几何变换增强（degrees=30°, scale=0.9）',
                '最大化复制粘贴增强到0.7增加样本多样性',
                '最大化色彩增强（hsv_s=0.95, hsv_v=0.65）',
                '最大化随机擦除增强到0.8提升鲁棒性',
                '使用最高级别的MixUp增强（mixup=0.5）'
            ]
        }
    }

def get_training_recommendations():
    """
    获取完整的训练建议
    """
    return {
        'general': {
            'epochs': 400,    # 从500轮优化为400轮
            'batch_size': 4,
            'image_size': 1280,
            'learning_rate': 0.0003,
            'optimizer': 'AdamW',
            'patience': 120   # 从100轮增加到120轮
        },
        'loss_weights': {
            'cls': 3.0,    # 从2.5大幅提升到3.0
            'box': 8.0,    # 从7.5提升到8.0
            'dfl': 1.5     # 保持DFL权重
        },
        'augmentation': get_optimized_augmentation_config(),
        'class_specific': get_class_specific_augmentation_advice()
    }

# 使用示例
if __name__ == '__main__':
    config = get_training_recommendations()
    print("YOLOv8优化训练配置:")
    print("=" * 50)
    
    print("\n通用训练参数:")
    for key, value in config['general'].items():
        print(f"  {key}: {value}")
    
    print("\n损失权重配置:")
    for key, value in config['loss_weights'].items():
        print(f"  {key}: {value}")
    
    print("\n数据增强配置:")
    for key, value in config['augmentation'].items():
        print(f"  {key}: {value}")
    
    print("\n类别特定建议:")
    for class_name, advice in config['class_specific'].items():
        print(f"\n  {class_name}: {advice['description']}")
        for rec in advice['recommendations']:
            print(f"    • {rec}")