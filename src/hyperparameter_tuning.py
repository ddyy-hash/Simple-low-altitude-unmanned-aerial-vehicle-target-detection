import os
import yaml
import torch
import numpy as np
from ultralytics import YOLO
from train_yolov8_custom_loss import YOLOv8WithCustomLoss

class HyperparameterTuner:
    """
    超参数调优类
    使用网格搜索找到最佳的训练参数组合
    """
    
    def __init__(self, data_config='data.yaml', model_path='yolov8x.pt'):
        self.data_config = data_config
        self.model_path = model_path
        
        # 加载数据集配置
        with open(data_config, 'r', encoding="utf-8") as f:
            self.data_info = yaml.safe_load(f)
        
        # 定义超参数搜索空间
        self.param_grid = {
            'lr0': [0.0002, 0.0003, 0.0005],          # 初始学习率
            'weight_decay': [0.0003, 0.0005, 0.0007], # 权重衰减
            'cls': [2.0, 2.5, 3.0],                   # 分类损失权重
            'box': [7.0, 7.5, 8.0],                   # 边界框损失权重
            'dropout': [0.2, 0.3, 0.4],               # Dropout率
            'warmup_epochs': [10.0, 15.0, 20.0],      # 热身轮数
        }
        
        # 固定参数
        self.fixed_params = {
            'epochs': 100,        # 缩短训练轮数用于调优
            'batch': 4,
            'imgsz': 1280,
            'device': '0',
            'workers': 4,
            'optimizer': 'AdamW',
            'lrf': 0.01,
            'momentum': 0.937,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'dfl': 1.5,
            'name': 'yolov8x_hyperparam_tuning',
            'save': False,         # 调优时不保存模型以节省空间
            'verbose': False,      # 减少输出
        }
        
        # 存储调优结果
        self.results = []
    
    def generate_param_combinations(self, max_combinations=10):
        """
        生成参数组合，限制最大组合数以避免计算量过大
        """
        from itertools import product
        import random
        
        # 生成所有可能的参数组合
        all_combinations = list(product(*self.param_grid.values()))
        
        # 如果组合太多，随机抽样
        if len(all_combinations) > max_combinations:
            all_combinations = random.sample(all_combinations, max_combinations)
        
        # 转换为参数字典列表
        param_combinations = []
        for combo in all_combinations:
            params = dict(zip(self.param_grid.keys(), combo))
            params.update(self.fixed_params)
            param_combinations.append(params)
        
        return param_combinations
    
    def evaluate_params(self, params):
        """
        评估一组参数的性能
        """
        try:
            print(f"\n评估参数组合: {params}")
            
            # 初始化训练器
            trainer = YOLOv8WithCustomLoss(
                model_path=self.model_path,
                data_config=self.data_config
            )
            
            # 使用当前参数训练
            results = trainer.train_with_custom_loss(**params)
            
            # 提取关键指标
            metrics = {
                'map50': results.results_dict.get('metrics/mAP50(B)', 0),
                'map': results.results_dict.get('metrics/mAP50-95(B)', 0),
                'precision': results.results_dict.get('metrics/precision(B)', 0),
                'recall': results.results_dict.get('metrics/recall(B)', 0),
                'params': params
            }
            
            print(f"评估结果 - mAP50: {metrics['map50']:.4f}, mAP50-95: {metrics['map']:.4f}")
            
            return metrics
            
        except Exception as e:
            print(f"参数评估失败: {e}")
            return None
    
    def tune(self, max_combinations=5):
        """
        执行超参数调优
        """
        print("开始超参数调优...")
        print(f"参数搜索空间: {self.param_grid}")
        
        # 生成参数组合
        param_combinations = self.generate_param_combinations(max_combinations)
        print(f"将评估 {len(param_combinations)} 种参数组合")
        
        # 评估每种参数组合
        for i, params in enumerate(param_combinations):
            print(f"\n=== 评估组合 {i+1}/{len(param_combinations)} ===")
            result = self.evaluate_params(params)
            if result:
                self.results.append(result)
        
        # 找到最佳参数
        if self.results:
            best_result = max(self.results, key=lambda x: x['map50'])
            print(f"\n=== 调优完成 ===")
            print(f"最佳 mAP50: {best_result['map50']:.4f}")
            print(f"最佳参数: {best_result['params']}")
            
            return best_result
        else:
            print("没有成功的评估结果")
            return None
    
    def save_results(self, filename='hyperparameter_tuning_results.txt'):
        """
        保存调优结果
        """
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("超参数调优结果\n")
            f.write("=" * 50 + "\n\n")
            
            # 按mAP50排序
            sorted_results = sorted(self.results, key=lambda x: x['map50'], reverse=True)
            
            for i, result in enumerate(sorted_results):
                f.write(f"排名 {i+1}:\n")
                f.write(f"  mAP50: {result['map50']:.4f}\n")
                f.write(f"  mAP50-95: {result['map']:.4f}\n")
                f.write(f"  精确度: {result['precision']:.4f}\n")
                f.write(f"  召回率: {result['recall']:.4f}\n")
                f.write(f"  参数: {result['params']}\n")
                f.write("-" * 30 + "\n")
        
        print(f"结果已保存到 {filename}")

# 贝叶斯优化版本（可选）
class BayesianOptimizer:
    """
    使用贝叶斯优化进行超参数调优
    """
    def __init__(self, data_config='data.yaml', model_path='yolov8x.pt'):
        self.data_config = data_config
        self.model_path = model_path
        
        # 参数边界
        self.param_bounds = {
            'lr0': (0.0001, 0.001),
            'weight_decay': (0.0001, 0.001),
            'cls': (1.5, 3.5),
            'box': (6.0, 9.0),
            'dropout': (0.1, 0.5),
        }
    
    def objective_function(self, **params):
        """
        目标函数：最大化mAP50
        """
        try:
            # 初始化训练器
            trainer = YOLOv8WithCustomLoss(
                model_path=self.model_path,
                data_config=self.data_config
            )
            
            # 基础参数
            base_params = {
                'epochs': 100,
                'batch': 4,
                'imgsz': 1280,
                'device': '0',
                'workers': 4,
                'optimizer': 'AdamW',
                'lrf': 0.01,
                'momentum': 0.937,
                'warmup_epochs': 15.0,
                'warmup_momentum': 0.8,
                'warmup_bias_lr': 0.1,
                'dfl': 1.5,
                'name': 'yolov8x_bayesian_opt',
                'save': False,
                'verbose': False,
            }
            
            # 合并参数
            base_params.update(params)
            
            # 训练并获取结果
            results = trainer.train_with_custom_loss(**base_params)
            map50 = results.results_dict.get('metrics/mAP50(B)', 0)
            
            return map50
            
        except Exception as e:
            print(f"贝叶斯优化评估失败: {e}")
            return 0.0

# 使用示例
if __name__ == '__main__':
    # 创建调优器
    tuner = HyperparameterTuner()
    
    # 执行网格搜索调优
    best_params = tuner.tune(max_combinations=3)
    
    if best_params:
        # 保存结果
        tuner.save_results()
        
        print("\n使用最佳参数进行完整训练:")
        print(f"python train_yolov8_custom_loss.py --lr0 {best_params['params']['lr0']} "
              f"--weight_decay {best_params['params']['weight_decay']} "
              f"--cls {best_params['params']['cls']} "
              f"--box {best_params['params']['box']} "
              f"--dropout {best_params['params']['dropout']} "
              f"--warmup_epochs {best_params['params']['warmup_epochs']}")