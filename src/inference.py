from ultralytics import YOLO
import cv2
import os
import numpy as np
from pathlib import Path
import torch
import gc

def detect_images(model_path, source_dir, output_dir, conf_threshold=0.25):
    """
    使用训练好的YOLOv8模型进行图像检测
    
    Args:
        model_path (str): 训练好的模型路径
        source_dir (str): 待检测图像目录
        output_dir (str): 输出结果目录
        conf_threshold (float): 置信度阈值
    """
    # 强制清理GPU内存
    torch.cuda.empty_cache()
    gc.collect()
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载训练好的模型
    model = YOLO(model_path)
    
    # 获取所有图像文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(source_dir).glob(f'*{ext}'))
        image_files.extend(Path(source_dir).glob(f'*{ext.upper()}'))
    
    print(f"找到 {len(image_files)} 张待检测图像")
    
    # 分批处理图像，避免内存不足
    batch_size = 4  # 减少批次大小
    results = []
    
    for i in range(0, len(image_files), batch_size):
        batch_files = image_files[i:i+batch_size]
        print(f"处理批次 {i//batch_size + 1}/{(len(image_files)-1)//batch_size + 1}")
        
        # 处理当前批次
        for result in model.predict(
            source=list(batch_files),
            conf=conf_threshold,
            save=True,
            save_txt=True,
            save_conf=True,
            project=output_dir,
            name='predict',
            exist_ok=True,
            stream=True,  # 使用流式处理
            imgsz=640,    # 确保图像尺寸一致
            verbose=False  # 减少输出噪音
        ):
            results.append(result)
        
        # 每处理完一个批次就清理内存
        torch.cuda.empty_cache()
        gc.collect()
    
    print(f"检测完成！结果保存在: {output_dir}/predict")
    
    return results

def detect_single_image(model_path, image_path, output_dir=None, conf_threshold=0.25):
    """
    检测单张图像
    
    Args:
        model_path (str): 模型路径
        image_path (str): 图像路径
        output_dir (str): 输出目录（可选）
        conf_threshold (float): 置信度阈值
    """
    # 加载模型
    model = YOLO(model_path)
    
    # 执行检测
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        save=output_dir is not None,
        save_txt=output_dir is not None,
        project=output_dir,
        name='single_predict',
        exist_ok=True
    )
    
    # 返回检测结果
    return results[0] if results else None

if __name__ == '__main__':
    # Example usage. Replace these paths with local model and image paths.
    model_path = 'weights/best.pt'
    source_dir = 'data/images/val'
    output_dir = 'detection_results'
    
    # 批量检测
    detect_images(model_path, source_dir, output_dir)
    
    # 单张图像检测示例
    # single_result = detect_single_image(model_path, 'path/to/single/image.jpg', output_dir)
