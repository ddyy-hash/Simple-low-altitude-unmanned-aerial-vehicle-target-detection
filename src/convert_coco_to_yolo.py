import json
import os
from pathlib import Path

def convert_coco_to_yolo(coco_json_path, images_dir, output_dir, mapping_output_path=None):
    """
    将COCO格式的标注转换为YOLO格式，直接使用原始类别ID
    
    Args:
        coco_json_path (str): COCO JSON文件的路径
        images_dir (str): 图像文件的目录
        output_dir (str): 输出YOLO标注文件的目录
        mapping_output_path (str): 映射文件输出路径，如果为None则不保存映射文件
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载COCO JSON文件
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)
    
    # 收集所有唯一的类别ID
    category_ids = set()
    for annotation in coco_data['annotations']:
        category_ids.add(annotation['category_id'])
    
    # 创建类别ID到连续索引的映射（YOLO使用0-based索引）
    category_ids_sorted = sorted(category_ids)
    category_id_to_index = {cat_id: idx for idx, cat_id in enumerate(category_ids_sorted)}
    
    # 保存映射文件
    if mapping_output_path:
        mapping_dir = os.path.dirname(mapping_output_path)
        if mapping_dir:
            os.makedirs(mapping_dir, exist_ok=True)
        with open(mapping_output_path, 'w') as f:
            json.dump(category_id_to_index, f, indent=4)
        print(f"映射文件已保存到: {mapping_output_path}")
    
    # 创建图像ID到图像信息的映射
    image_id_to_info = {}
    for image in coco_data['images']:
        image_id_to_info[image['id']] = {
            'file_name': image['file_name'],
            'width': image['width'],
            'height': image['height']
        }
    
    # 为每个图像收集标注
    image_annotations = {}
    for annotation in coco_data['annotations']:
        image_id = annotation['image_id']
        if image_id not in image_annotations:
            image_annotations[image_id] = []
        image_annotations[image_id].append(annotation)
    
    # 为每个图像生成YOLO格式的标注文件
    for image_id, annotations in image_annotations.items():
        image_info = image_id_to_info[image_id]
        image_name = image_info['file_name']
        image_width = image_info['width']
        image_height = image_info['height']
        
        # 创建对应的txt文件名
        txt_name = os.path.splitext(image_name)[0] + '.txt'
        txt_path = os.path.join(output_dir, txt_name)
        
        with open(txt_path, 'w') as f:
            for annotation in annotations:
                # 获取类别索引（使用映射后的索引）
                class_index = category_id_to_index[annotation['category_id']]
                
                # 获取边界框坐标 [x, y, width, height]
                bbox = annotation['bbox']
                x, y, w, h = bbox
                
                # 转换为YOLO格式：归一化的中心坐标和宽高
                center_x = (x + w / 2) / image_width
                center_y = (y + h / 2) / image_height
                norm_w = w / image_width
                norm_h = h / image_height
                
                # 写入文件
                f.write(f"{class_index} {center_x:.6f} {center_y:.6f} {norm_w:.6f} {norm_h:.6f}\n")
    
    print(f"转换完成！标注文件已保存到: {output_dir}")
    return category_id_to_index

def main():
    # Example train conversion. Replace paths with local dataset locations.
    train_mapping = convert_coco_to_yolo(
        coco_json_path='data/annotations/train.json',
        images_dir='data/images/train',
        output_dir='data/labels/train',
        mapping_output_path='mapping.json'
    )
    
    # Example validation conversion.
    convert_coco_to_yolo(
        coco_json_path='data/annotations/val.json',
        images_dir='data/images/val',
        output_dir='data/labels/val'
    )
    
    print(f"检测到的类别ID映射: {train_mapping}")

if __name__ == '__main__':
    main()
