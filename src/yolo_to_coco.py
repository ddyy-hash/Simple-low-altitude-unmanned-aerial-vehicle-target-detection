import json
import os
import cv2
from pathlib import Path
from collections import defaultdict

def yolo_to_coco_conversion(yolo_results_dir, images_dir, mapping_file_path, output_coco_path):
    """
    将YOLO格式的检测结果转换为COCO格式
    
    Args:
        yolo_results_dir (str): YOLO检测结果目录（包含TXT文件）
        images_dir (str): 图像文件目录（用于获取图像尺寸）
        mapping_file_path (str): 映射文件路径（mapping.json）
        output_coco_path (str): 输出COCO JSON文件路径
    """
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_coco_path), exist_ok=True)
    
    # 加载映射文件
    with open(mapping_file_path, 'r') as f:
        mapping = json.load(f)
    
    # 反转映射：从YOLO索引到原始类别ID
    index_to_category_id = {v: int(k) for k, v in mapping.items()}
    
    # 收集所有图像文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(images_dir).glob(f'*{ext}'))
        image_files.extend(Path(images_dir).glob(f'*{ext.upper()}'))
    
    # 创建图像ID到图像信息的映射
    images_info = {}
    for image_path in image_files:
        image_id = image_path.stem
        img = cv2.imread(str(image_path))
        if img is not None:
            height, width = img.shape[:2]
            images_info[image_id] = {
                'id': image_id,
                'file_name': image_path.name,
                'width': width,
                'height': height
            }
    
    # 收集所有YOLO检测结果文件
    yolo_files = list(Path(yolo_results_dir).glob('*.txt'))
    
    # 创建COCO格式的数据结构
    coco_output = {
        'images': [],
        'annotations': [],
        'categories': []
    }
    
    # 添加图像信息
    for image_info in images_info.values():
        coco_output['images'].append(image_info)
    
    # 添加类别信息（从映射中获取）
    for yolo_index, category_id in index_to_category_id.items():
        coco_output['categories'].append({
            'id': category_id,
            'name': f'class_{category_id}',
            'supercategory': 'object'
        })
    
    # 处理每个YOLO检测结果文件
    annotation_id = 1
    for yolo_file in yolo_files:
        image_id = yolo_file.stem
        
        if image_id not in images_info:
            print(f"警告: 找不到图像 {image_id} 的信息，跳过")
            continue
        
        image_info = images_info[image_id]
        width = image_info['width']
        height = image_info['height']
        
        with open(yolo_file, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
                
            try:
                yolo_index = int(parts[0])
                center_x = float(parts[1]) * width
                center_y = float(parts[2]) * height
                bbox_width = float(parts[3]) * width
                bbox_height = float(parts[4]) * height
                confidence = float(parts[5]) if len(parts) > 5 else 1.0
                
                # 转换为COCO格式的边界框 [x, y, width, height]
                x = center_x - (bbox_width / 2)
                y = center_y - (bbox_height / 2)
                
                # 确保边界框在图像范围内
                x = max(0, min(x, width - 1))
                y = max(0, min(y, height - 1))
                bbox_width = min(bbox_width, width - x)
                bbox_height = min(bbox_height, height - y)
                
                # 获取原始类别ID
                if yolo_index not in index_to_category_id:
                    print(f"警告: 未知的YOLO索引 {yolo_index}，跳过")
                    continue
                
                category_id = index_to_category_id[yolo_index]
                
                # 计算面积
                area = bbox_width * bbox_height
                
                # 创建COCO标注
                annotation = {
                    'id': annotation_id,
                    'image_id': image_id,
                    'category_id': category_id,
                    'bbox': [x, y, bbox_width, bbox_height],
                    'area': area,
                    'segmentation': [],
                    'iscrowd': 0,
                    'score': confidence
                }
                
                coco_output['annotations'].append(annotation)
                annotation_id += 1
                
            except (ValueError, IndexError) as e:
                print(f"错误: 解析YOLO文件 {yolo_file} 时出错: {e}")
                continue
    
    # 保存COCO格式结果
    with open(output_coco_path, 'w') as f:
        json.dump(coco_output, f, indent=2)
    
    print(f"转换完成！COCO格式结果已保存到: {output_coco_path}")
    print(f"总共处理了 {len(coco_output['images'])} 张图像和 {len(coco_output['annotations'])} 个标注")

def main():
    # 示例用法
    yolo_results_dir = 'detection_results/predict/labels'  # YOLO检测结果目录
    images_dir = '测试图像'  # 图像目录
    mapping_file_path = 'yolo_annotations/mapping.json'  # 映射文件路径
    output_coco_path = 'coco_results/detection_results.json'  # 输出COCO JSON路径
    
    yolo_to_coco_conversion(yolo_results_dir, images_dir, mapping_file_path, output_coco_path)

if __name__ == '__main__':
    main()