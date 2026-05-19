import os
import yaml
import numpy as np
import pandas as pd
from collections import defaultdict
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

class DatasetAnalyzer:
    """数据集分析工具类，用于分析YOLO格式数据集的类别分布和样本特征"""
    
    def __init__(self, data_yaml_path='data.yaml'):
        """
        初始化数据集分析器
        
        参数:
            data_yaml_path: 数据集配置文件路径
        """
        with open(data_yaml_path, 'r', encoding="utf-8") as f:
            self.data_config = yaml.safe_load(f)
        
        self.train_dir = self.data_config['train']
        self.val_dir = self.data_config['val']
        self.num_classes = self.data_config['nc']
        self.class_names = self.data_config['names']
        
        print(f"数据集配置加载成功")
        print(f"训练目录: {self.train_dir}")
        print(f"验证目录: {self.val_dir}")
        print(f"类别数量: {self.num_classes}")
        print(f"类别名称: {self.class_names}")
    
    def analyze_class_distribution(self, split='train'):
        """
        分析类别分布
        
        参数:
            split: 数据集分割 ('train' 或 'val')
        
        返回:
            class_counts: 类别计数字典
            total_instances: 总实例数
        """
        if split == 'train':
            data_dir = self.train_dir
        else:
            data_dir = self.val_dir
        
        # 获取标注文件目录
        labels_dir = os.path.join(data_dir, 'labels')
        if not os.path.exists(labels_dir):
            labels_dir = data_dir  # 如果labels目录不存在，使用数据目录
        
        class_counts = defaultdict(int)
        total_images = 0
        total_instances = 0
        
        # 统计每个类别的实例数量
        for ann_file in os.listdir(labels_dir):
            if ann_file.endswith('.txt'):
                total_images += 1
                with open(os.path.join(labels_dir, ann_file), 'r') as f:
                    for line in f:
                        if line.strip():
                            class_id = int(line.strip().split()[0])
                            if class_id < self.num_classes:
                                class_counts[class_id] += 1
                                total_instances += 1
        
        print(f"\n{split.upper()} 数据集类别分布分析:")
        print(f"总图像数: {total_images}")
        print(f"总实例数: {total_instances}")
        print(f"平均每张图像实例数: {total_instances/total_images:.2f}")
        
        for class_id in range(self.num_classes):
            count = class_counts[class_id]
            percentage = (count / total_instances * 100) if total_instances > 0 else 0
            print(f"{self.class_names[class_id]}: {count} 实例 ({percentage:.2f}%)")
        
        return dict(class_counts), total_instances
    
    def analyze_bbox_size_distribution(self, split='train'):
        """
        分析边界框尺寸分布
        
        参数:
            split: 数据集分割 ('train' 或 'val')
        """
        if split == 'train':
            data_dir = self.train_dir
        else:
            data_dir = self.val_dir
        
        labels_dir = os.path.join(data_dir, 'labels')
        if not os.path.exists(labels_dir):
            labels_dir = data_dir
        
        # 获取图像尺寸信息
        images_dir = os.path.join(data_dir, 'images')
        if not os.path.exists(images_dir):
            images_dir = data_dir
        
        bbox_sizes = []
        bbox_aspect_ratios = []
        class_bbox_sizes = defaultdict(list)
        
        # 分析边界框尺寸
        for ann_file in os.listdir(labels_dir):
            if ann_file.endswith('.txt'):
                # 获取对应的图像文件
                image_file = ann_file.replace('.txt', '.jpg')
                image_path = os.path.join(images_dir, image_file)
                
                if os.path.exists(image_path):
                    img = cv2.imread(image_path)
                    if img is not None:
                        img_h, img_w = img.shape[:2]
                        
                        with open(os.path.join(labels_dir, ann_file), 'r') as f:
                            for line in f:
                                if line.strip():
                                    parts = line.strip().split()
                                    class_id = int(parts[0])
                                    x_center = float(parts[1])
                                    y_center = float(parts[2])
                                    width = float(parts[3])
                                    height = float(parts[4])
                                    
                                    # 转换为像素坐标
                                    bbox_w = width * img_w
                                    bbox_h = height * img_h
                                    bbox_size = bbox_w * bbox_h
                                    aspect_ratio = bbox_w / bbox_h if bbox_h > 0 else 0
                                    
                                    bbox_sizes.append(bbox_size)
                                    bbox_aspect_ratios.append(aspect_ratio)
                                    class_bbox_sizes[class_id].append(bbox_size)
        
        # 输出统计信息
        print(f"\n{split.upper()} 数据集边界框尺寸分析:")
        if bbox_sizes:
            print(f"平均边界框面积: {np.mean(bbox_sizes):.2f} 像素²")
            print(f"边界框面积标准差: {np.std(bbox_sizes):.2f}")
            print(f"最小边界框面积: {np.min(bbox_sizes):.2f} 像素²")
            print(f"最大边界框面积: {np.max(bbox_sizes):.2f} 像素²")
            print(f"平均宽高比: {np.mean(bbox_aspect_ratios):.2f}")
        
        # 按类别输出统计信息
        for class_id in range(self.num_classes):
            if class_id in class_bbox_sizes and class_bbox_sizes[class_id]:
                sizes = class_bbox_sizes[class_id]
                print(f"{self.class_names[class_id]}: 平均尺寸 {np.mean(sizes):.2f} 像素², "
                      f"数量 {len(sizes)}")
        
        return bbox_sizes, bbox_aspect_ratios, class_bbox_sizes
    
    def identify_hard_samples(self, split='train', size_threshold=100, aspect_ratio_range=(0.2, 5.0)):
        """
        识别难样本（小目标或极端宽高比的目标）
        
        参数:
            split: 数据集分割
            size_threshold: 小目标面积阈值
            aspect_ratio_range: 正常宽高比范围
        
        返回:
            hard_samples: 难样本列表
        """
        if split == 'train':
            data_dir = self.train_dir
        else:
            data_dir = self.val_dir
        
        labels_dir = os.path.join(data_dir, 'labels')
        if not os.path.exists(labels_dir):
            labels_dir = data_dir
        
        images_dir = os.path.join(data_dir, 'images')
        if not os.path.exists(images_dir):
            images_dir = data_dir
        
        hard_samples = []
        
        for ann_file in os.listdir(labels_dir):
            if ann_file.endswith('.txt'):
                image_file = ann_file.replace('.txt', '.jpg')
                image_path = os.path.join(images_dir, image_file)
                
                if os.path.exists(image_path):
                    img = cv2.imread(image_path)
                    if img is not None:
                        img_h, img_w = img.shape[:2]
                        
                        with open(os.path.join(labels_dir, ann_file), 'r') as f:
                            has_hard_sample = False
                            for line in f:
                                if line.strip():
                                    parts = line.strip().split()
                                    class_id = int(parts[0])
                                    x_center = float(parts[1])
                                    y_center = float(parts[2])
                                    width = float(parts[3])
                                    height = float(parts[4])
                                    
                                    # 转换为像素坐标
                                    bbox_w = width * img_w
                                    bbox_h = height * img_h
                                    bbox_size = bbox_w * bbox_h
                                    aspect_ratio = bbox_w / bbox_h if bbox_h > 0 else 0
                                    
                                    # 检查是否为难样本
                                    if (bbox_size < size_threshold or 
                                        aspect_ratio < aspect_ratio_range[0] or 
                                        aspect_ratio > aspect_ratio_range[1]):
                                        has_hard_sample = True
                                        break
                            
                            if has_hard_sample:
                                hard_samples.append(ann_file)
        
        print(f"\n{split.upper()} 数据集难样本识别:")
        print(f"难样本数量: {len(hard_samples)}")
        print(f"难样本比例: {len(hard_samples)/len(os.listdir(labels_dir)) * 100:.2f}%")
        
        return hard_samples
    
    def generate_analysis_report(self):
        """生成完整的分析报告"""
        print("=" * 60)
        print("YOLO数据集完整分析报告")
        print("=" * 60)
        
        # 分析训练集
        train_class_counts, train_total_instances = self.analyze_class_distribution('train')
        train_bbox_sizes, train_aspect_ratios, train_class_sizes = self.analyze_bbox_size_distribution('train')
        train_hard_samples = self.identify_hard_samples('train')
        
        print("\n" + "=" * 60)
        
        # 分析验证集
        val_class_counts, val_total_instances = self.analyze_class_distribution('val')
        val_bbox_sizes, val_aspect_ratios, val_class_sizes = self.analyze_bbox_size_distribution('val')
        val_hard_samples = self.identify_hard_samples('val')
        
        print("\n" + "=" * 60)
        print("分析完成！")
        
        # 返回分析结果
        return {
            'train': {
                'class_counts': train_class_counts,
                'total_instances': train_total_instances,
                'bbox_sizes': train_bbox_sizes,
                'aspect_ratios': train_aspect_ratios,
                'class_sizes': train_class_sizes,
                'hard_samples': train_hard_samples
            },
            'val': {
                'class_counts': val_class_counts,
                'total_instances': val_total_instances,
                'bbox_sizes': val_bbox_sizes,
                'aspect_ratios': val_aspect_ratios,
                'class_sizes': val_class_sizes,
                'hard_samples': val_hard_samples
            }
        }

def main():
    """主函数：运行数据集分析"""
    analyzer = DatasetAnalyzer('data.yaml')
    results = analyzer.generate_analysis_report()
    
    # 保存分析结果到文件
    with open('dataset_analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write("YOLO数据集分析报告\n")
        f.write("=" * 50 + "\n")
        
        for split in ['train', 'val']:
            f.write(f"\n{split.upper()} 数据集:\n")
            f.write(f"总实例数: {results[split]['total_instances']}\n")
            
            for class_id in range(analyzer.num_classes):
                count = results[split]['class_counts'].get(class_id, 0)
                percentage = (count / results[split]['total_instances'] * 100) if results[split]['total_instances'] > 0 else 0
                f.write(f"{analyzer.class_names[class_id]}: {count} ({percentage:.2f}%)\n")
            
            f.write(f"难样本数量: {len(results[split]['hard_samples'])}\n")
    
    print("分析报告已保存到 dataset_analysis_report.txt")

if __name__ == '__main__':
    main()