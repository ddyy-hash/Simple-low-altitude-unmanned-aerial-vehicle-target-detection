import json
import os
from pathlib import Path

def validate_coco_format(coco_file_path):
    """
    验证COCO格式结果文件的正确性
    
    Args:
        coco_file_path (str): COCO JSON文件路径
    """
    
    print(f"开始验证COCO格式文件: {coco_file_path}")
    
    if not os.path.exists(coco_file_path):
        print(f"错误: 文件不存在 - {coco_file_path}")
        return False
    
    try:
        # 加载COCO文件
        with open(coco_file_path, 'r') as f:
            coco_data = json.load(f)
        
        # 检查必需的基本字段
        required_fields = ['images', 'annotations', 'categories']
        for field in required_fields:
            if field not in coco_data:
                print(f"错误: 缺少必需字段 '{field}'")
                return False
        
        # 验证images字段
        print(f"图像数量: {len(coco_data['images'])}")
        for i, image in enumerate(coco_data['images']):
            image_required = ['id', 'file_name', 'width', 'height']
            for field in image_required:
                if field not in image:
                    print(f"错误: 图像 {i} 缺少字段 '{field}'")
                    return False
        
        # 验证annotations字段
        print(f"标注数量: {len(coco_data['annotations'])}")
        for i, annotation in enumerate(coco_data['annotations']):
            annotation_required = ['id', 'image_id', 'category_id', 'bbox', 'area', 'iscrowd']
            for field in annotation_required:
                if field not in annotation:
                    print(f"错误: 标注 {i} 缺少字段 '{field}'")
                    return False
            
            # 检查bbox格式
            bbox = annotation['bbox']
            if len(bbox) != 4:
                print(f"错误: 标注 {i} 的bbox格式不正确，应为4个值 [x, y, width, height]")
                return False
        
        # 验证categories字段
        print(f"类别数量: {len(coco_data['categories'])}")
        for i, category in enumerate(coco_data['categories']):
            category_required = ['id', 'name']
            for field in category_required:
                if field not in category:
                    print(f"错误: 类别 {i} 缺少字段 '{field}'")
                    return False
        
        # 检查标注与图像的对应关系
        image_ids = {img['id'] for img in coco_data['images']}
        for annotation in coco_data['annotations']:
            if annotation['image_id'] not in image_ids:
                print(f"错误: 标注 {annotation['id']} 引用了不存在的图像ID {annotation['image_id']}")
                return False
        
        # 检查类别ID的一致性
        category_ids = {cat['id'] for cat in coco_data['categories']}
        for annotation in coco_data['annotations']:
            if annotation['category_id'] not in category_ids:
                print(f"错误: 标注 {annotation['id']} 引用了不存在的类别ID {annotation['category_id']}")
                return False
        
        print("✓ COCO格式验证通过！")
        print(f"  图像数量: {len(coco_data['images'])}")
        print(f"  标注数量: {len(coco_data['annotations'])}")
        print(f"  类别数量: {len(coco_data['categories'])}")
        
        return True
        
    except json.JSONDecodeError as e:
        print(f"错误: JSON格式解析失败 - {e}")
        return False
    except Exception as e:
        print(f"错误: 验证过程中发生异常 - {e}")
        return False

def check_coco_completeness(coco_file_path, images_dir):
    """
    检查COCO文件的完整性（图像文件是否存在等）
    
    Args:
        coco_file_path (str): COCO JSON文件路径
        images_dir (str): 图像文件目录
    """
    
    print(f"\n检查COCO文件完整性: {coco_file_path}")
    
    try:
        with open(coco_file_path, 'r') as f:
            coco_data = json.load(f)
        
        # 检查图像文件是否存在
        missing_images = 0
        for image in coco_data['images']:
            image_path = os.path.join(images_dir, image['file_name'])
            if not os.path.exists(image_path):
                print(f"警告: 图像文件不存在 - {image['file_name']}")
                missing_images += 1
        
        if missing_images > 0:
            print(f"警告: 总共缺少 {missing_images} 个图像文件")
        else:
            print("✓ 所有图像文件都存在")
        
        return missing_images == 0
        
    except Exception as e:
        print(f"错误: 完整性检查失败 - {e}")
        return False

def main():
    # 示例验证
    coco_results_path = 'coco_results/detection_results.json'
    images_dir = '测试图像'
    
    # 验证COCO格式
    format_valid = validate_coco_format(coco_results_path)
    
    # 检查完整性（如果格式验证通过）
    if format_valid:
        completeness_valid = check_coco_completeness(coco_results_path, images_dir)
        
        if format_valid and completeness_valid:
            print("\n🎉 COCO结果文件验证完全通过！")
            print("文件格式符合COCO标准，可以用于评估和提交。")
        else:
            print("\n⚠️  COCO结果文件存在一些问题，请检查并修正。")
    else:
        print("\n❌ COCO格式验证失败，请检查文件格式。")

if __name__ == '__main__':
    main()