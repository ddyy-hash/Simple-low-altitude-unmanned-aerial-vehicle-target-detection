import torch
import cv2
import numpy as np
import os
from pathlib import Path
from ultralytics import YOLO
from yolo_illumination_integration import YOLOv8IlluminationModel
import gc

class IlluminationAwareDetector:
    def __init__(self, model_path=None, use_illumination=True):
        """
        初始化光照感知检测器
        
        Args:
            model_path: 模型路径，如果为None则使用标准YOLO
            use_illumination: 是否使用光照模块
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_illumination = use_illumination
        
        if model_path and use_illumination:
            # 加载光照增强模型
            self.load_illumination_model(model_path)
        else:
            # 使用标准YOLO模型
            if model_path:
                self.model = YOLO(model_path)
            else:
                self.model = YOLO('yolov8x.pt')
            print("使用标准YOLO检测器")
    
    def load_illumination_model(self, model_path):
        """加载光照增强模型"""
        try:
            # 加载检查点
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # 创建模型结构
            self.model = YOLOv8IlluminationModel(
                cfg=checkpoint.get('model_cfg', 'yolov8x.yaml'),
                ch=3,
                nc=checkpoint.get('nc', 4)
            )
            
            # 加载权重
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self.model = self.model.to(self.device)
            
            print(f"光照增强模型加载成功: {model_path}")
            print(f"光照模块参数: sparse={checkpoint.get('lambda_sparse', 0.05)}, "
                  f"smooth={checkpoint.get('lambda_smooth', 0.15)}")
                  
        except Exception as e:
            print(f"加载光照增强模型失败: {e}，回退到标准YOLO")
            self.model = YOLO(model_path)
            self.use_illumination = False
    
    def preprocess_image(self, image_path, target_size=1280):
        """预处理图像"""
        # 读取图像
        if isinstance(image_path, str):
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"无法读取图像: {image_path}")
        else:
            img = image_path.copy()
        
        # 保存原始图像用于可视化
        original_img = img.copy()
        
        # 调整尺寸
        h, w = img.shape[:2]
        scale = min(target_size / h, target_size / w)
        new_h, new_w = int(h * scale), int(w * scale)
        img_resized = cv2.resize(img, (new_w, new_h))
        
        # 填充到目标尺寸
        padded_img = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
        padded_img[:new_h, :new_w] = img_resized
        
        # 转换为RGB
        img_rgb = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)
        
        return img_rgb, original_img, (scale, (new_h, new_w))
    
    def detect_single_image(self, image_path, conf_threshold=0.25, save_illumination=False):
        """
        检测单张图像
        
        Args:
            image_path: 图像路径
            conf_threshold: 置信度阈值
            save_illumination: 是否保存光照处理结果
        
        Returns:
            results: 检测结果
            illumination_mask: 光照掩码（如果使用光照模块）
        """
        # 清理内存
        torch.cuda.empty_cache()
        gc.collect()
        
        try:
            if self.use_illumination:
                return self._detect_with_illumination(image_path, conf_threshold, save_illumination)
            else:
                return self._detect_standard(image_path, conf_threshold)
                
        except Exception as e:
            print(f"检测失败: {e}")
            return None, None
    
    def _detect_with_illumination(self, image_path, conf_threshold, save_illumination):
        """使用光照模块进行检测"""
        # 预处理图像
        img_rgb, original_img, (scale, (new_h, new_w)) = self.preprocess_image(image_path)
        
        # 转换为tensor
        img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        img_tensor = img_tensor.to(self.device)
        
        # 推理
        with torch.no_grad():
            # 应用光照归一化
            normalized_img, illumination_mask = self.model.illumination_module(img_tensor)
            
            # 检测
            detections = self.model.yolo_model(normalized_img)
            
            # 后处理
            results = self._postprocess_detections(detections, scale, conf_threshold)
            
            # 保存光照处理结果（如果需要）
            if save_illumination:
                self._save_illumination_results(
                    image_path, original_img, normalized_img, illumination_mask
                )
        
        return results, illumination_mask.cpu().numpy()
    
    def _detect_standard(self, image_path, conf_threshold):
        """使用标准YOLO进行检测"""
        results = self.model.predict(
            source=image_path,
            conf=conf_threshold,
            imgsz=1280,
            verbose=False
        )
        return results[0] if results else None, None
    
    def _postprocess_detections(self, detections, scale, conf_threshold):
        """后处理检测结果"""
        # 这里简化处理，实际应该根据YOLO输出格式进行解析
        # 在实际应用中，应该调用YOLO的后处理方法
        
        # 临时返回空结果
        return {
            'boxes': [],
            'scores': [],
            'labels': []
        }
    
    def _save_illumination_results(self, image_path, original_img, normalized_img, illumination_mask):
        """保存光照处理结果"""
        try:
            # 创建输出目录
            output_dir = 'illumination_results'
            os.makedirs(output_dir, exist_ok=True)
            
            # 获取文件名
            if isinstance(image_path, str):
                filename = Path(image_path).stem
            else:
                filename = 'result'
            
            # 转换回numpy
            normalized_np = normalized_img.squeeze(0).permute(1, 2, 0).cpu().numpy()
            normalized_np = np.clip(normalized_np * 255, 0, 255).astype(np.uint8)
            
            mask_np = illumination_mask.squeeze(0).permute(1, 2, 0).cpu().numpy()
            mask_np = np.clip(mask_np * 255, 0, 255).astype(np.uint8)
            
            # 保存图像
            cv2.imwrite(f'{output_dir}/{filename}_original.jpg', original_img)
            cv2.imwrite(f'{output_dir}/{filename}_normalized.jpg', 
                       cv2.cvtColor(normalized_np, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f'{output_dir}/{filename}_mask.jpg', mask_np)
            
            print(f"光照处理结果已保存到: {output_dir}/{filename}_*.jpg")
            
        except Exception as e:
            print(f"保存光照处理结果失败: {e}")
    
    def detect_images(self, source_dir, output_dir, conf_threshold=0.25):
        """
        批量检测图像
        
        Args:
            source_dir: 源图像目录
            output_dir: 输出目录
            conf_threshold: 置信度阈值
        """
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 获取所有图像文件
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(Path(source_dir).glob(f'*{ext}'))
            image_files.extend(Path(source_dir).glob(f'*{ext.upper()}'))
        
        print(f"找到 {len(image_files)} 张待检测图像")
        
        results = []
        
        for i, image_path in enumerate(image_files):
            print(f"处理图像 {i+1}/{len(image_files)}: {image_path.name}")
            
            # 检测单张图像
            result, illumination_mask = self.detect_single_image(
                str(image_path), conf_threshold
            )
            
            if result is not None:
                results.append({
                    'image_path': str(image_path),
                    'result': result,
                    'illumination_mask': illumination_mask
                })
            
            # 定期清理内存
            if (i + 1) % 10 == 0:
                torch.cuda.empty_cache()
                gc.collect()
        
        print(f"检测完成！处理了 {len(results)} 张图像")
        return results


def main():
    """主函数示例"""
    # 示例用法
    
    # 方法1: 使用光照增强模型
    print("=== 使用光照增强模型检测 ===")
    detector = IlluminationAwareDetector(
        model_path='best_illumination.pt',  # 训练好的光照增强模型
        use_illumination=True
    )
    
    # 检测单张图像
    result, mask = detector.detect_single_image(
        '测试图像/sample.jpg', 
        conf_threshold=0.25,
        save_illumination=True
    )
    
    # 批量检测
    # results = detector.detect_images(
    #     source_dir='测试图像',
    #     output_dir='detection_results',
    #     conf_threshold=0.25
    # )
    
    # 方法2: 使用标准YOLO模型（回退）
    print("\n=== 使用标准YOLO模型检测 ===")
    standard_detector = IlluminationAwareDetector(
        model_path='yolov8x.pt',
        use_illumination=False
    )
    
    # 检测单张图像
    # result_std, _ = standard_detector.detect_single_image(
    #     '测试图像/sample.jpg',
    #     conf_threshold=0.25
    # )


if __name__ == '__main__':
    main()