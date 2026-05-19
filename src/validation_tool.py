#!/usr/bin/env python3
"""
模型验证工具
用于在训练过程中定期验证模型的数值稳定性和性能
"""

import os
import torch
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')


class ModelValidator:
    """
    模型验证器
    验证模型的数值稳定性、梯度健康度和输出范围
    """
    
    def __init__(self, model_config: Dict, data_config: Dict):
        self.model_config = model_config
        self.data_config = data_config
        self.validation_results = {}
        
        # 验证阈值
        self.validation_thresholds = {
            'output_nan_tolerance': 0.0,      # 输出中允许的NaN比例
            'output_inf_tolerance': 0.0,      # 输出中允许的Inf比例
            'gradient_norm_max': 10.0,        # 最大梯度范数
            'loss_stability_threshold': 100.0, # 损失稳定性阈值
            'parameter_range_threshold': 1e6,  # 参数范围阈值
        }
        
        print("🔍 模型验证器初始化完成")
    
    def validate_model_stability(self, model: torch.nn.Module, 
                               sample_input: torch.Tensor,
                               loss_fn: Optional[callable] = None) -> Dict[str, Any]:
        """
        验证模型稳定性
        
        Args:
            model: 要验证的模型
            sample_input: 样本输入
            loss_fn: 损失函数（可选）
        
        Returns:
            验证结果字典
        """
        print("🧪 开始模型稳定性验证...")
        
        results = {
            'overall_status': 'PASS',
            'checks_passed': 0,
            'checks_total': 0,
            'details': {}
        }
        
        # 检查1: 模型参数健康度
        param_check = self._validate_model_parameters(model)
        results['details']['parameter_health'] = param_check
        results['checks_total'] += 1
        if param_check['status'] == 'PASS':
            results['checks_passed'] += 1
        
        # 检查2: 前向传播稳定性
        forward_check = self._validate_forward_pass(model, sample_input)
        results['details']['forward_pass'] = forward_check
        results['checks_total'] += 1
        if forward_check['status'] == 'PASS':
            results['checks_passed'] += 1
        
        # 检查3: 梯度传播稳定性（如果提供损失函数）
        if loss_fn is not None:
            gradient_check = self._validate_gradient_flow(model, sample_input, loss_fn)
            results['details']['gradient_flow'] = gradient_check
            results['checks_total'] += 1
            if gradient_check['status'] == 'PASS':
                results['checks_passed'] += 1
        
        # 检查4: 内存使用情况
        memory_check = self._validate_memory_usage(model, sample_input)
        results['details']['memory_usage'] = memory_check
        results['checks_total'] += 1
        if memory_check['status'] == 'PASS':
            results['checks_passed'] += 1
        
        # 检查5: 数值范围稳定性
        range_check = self._validate_numerical_ranges(model, sample_input)
        results['details']['numerical_ranges'] = range_check
        results['checks_total'] += 1
        if range_check['status'] == 'PASS':
            results['checks_passed'] += 1
        
        # 总体状态
        if results['checks_passed'] == results['checks_total']:
            results['overall_status'] = 'PASS'
        else:
            results['overall_status'] = 'WARNING' if results['checks_passed'] > results['checks_total'] * 0.7 else 'FAIL'
        
        print(f"✅ 模型稳定性验证完成: {results['overall_status']}")
        print(f"   通过检查: {results['checks_passed']}/{results['checks_total']}")
        
        return results
    
    def _validate_model_parameters(self, model: torch.nn.Module) -> Dict[str, Any]:
        """验证模型参数健康度"""
        print("   📊 检查模型参数...")
        
        check_result = {
            'status': 'PASS',
            'total_parameters': 0,
            'nan_parameters': 0,
            'inf_parameters': 0,
            'large_parameters': 0,
            'frozen_parameters': 0,
            'details': {}
        }
        
        total_params = 0
        nan_params = 0
        inf_params = 0
        large_params = 0
        frozen_params = 0
        
        for name, param in model.named_parameters():
            param_count = param.numel()
            total_params += param_count
            
            # 检查NaN
            if torch.isnan(param).any():
                nan_params += param_count
                check_result['details'][f'{name}_nan'] = True
            
            # 检查Inf
            if torch.isinf(param).any():
                inf_params += param_count
                check_result['details'][f'{name}_inf'] = True
            
            # 检查大值参数
            param_max = param.abs().max().item()
            if param_max > self.validation_thresholds['parameter_range_threshold']:
                large_params += param_count
                check_result['details'][f'{name}_large'] = param_max
            
            # 检查冻结参数
            if not param.requires_grad:
                frozen_params += param_count
        
        check_result['total_parameters'] = total_params
        check_result['nan_parameters'] = nan_params
        check_result['inf_parameters'] = inf_params
        check_result['large_parameters'] = large_params
        check_result['frozen_parameters'] = frozen_params
        
        # 判断状态
        if nan_params > 0 or inf_params > 0:
            check_result['status'] = 'FAIL'
        elif large_params > total_params * 0.01:  # 超过1%的参数过大
            check_result['status'] = 'WARNING'
        
        print(f"     参数总数: {total_params:,}")
        print(f"     NaN参数: {nan_params} | Inf参数: {inf_params}")
        print(f"     大值参数: {large_params} | 冻结参数: {frozen_params}")
        
        return check_result
    
    def _validate_forward_pass(self, model: torch.nn.Module, sample_input: torch.Tensor) -> Dict[str, Any]:
        """验证前向传播稳定性"""
        print("   🔄 检查前向传播...")
        
        check_result = {
            'status': 'PASS',
            'output_shape': None,
            'output_range': None,
            'has_nan': False,
            'has_inf': False,
            'details': {}
        }
        
        try:
            model.eval()
            with torch.no_grad():
                output = model(sample_input)
            
            # 处理不同类型的输出
            if isinstance(output, tuple):
                output = output[0]  # 取第一个输出
            
            check_result['output_shape'] = output.shape
            check_result['output_range'] = (output.min().item(), output.max().item())
            
            # 检查NaN和Inf
            has_nan = torch.isnan(output).any().item()
            has_inf = torch.isinf(output).any().item()
            
            check_result['has_nan'] = has_nan
            check_result['has_inf'] = has_inf
            
            if has_nan or has_inf:
                check_result['status'] = 'FAIL'
                check_result['details']['numerical_issues'] = f"NaN: {has_nan}, Inf: {has_inf}"
            
            print(f"     输出形状: {output.shape}")
            print(f"     输出范围: [{output.min().item():.4f}, {output.max().item():.4f}]")
            print(f"     数值问题: NaN={has_nan}, Inf={has_inf}")
            
        except Exception as e:
            check_result['status'] = 'FAIL'
            check_result['details']['forward_error'] = str(e)
            print(f"     ❌ 前向传播失败: {e}")
        
        return check_result
    
    def _validate_gradient_flow(self, model: torch.nn.Module, 
                              sample_input: torch.Tensor,
                              loss_fn: callable) -> Dict[str, Any]:
        """验证梯度传播稳定性"""
        print("   📈 检查梯度传播...")
        
        check_result = {
            'status': 'PASS',
            'gradient_norms': {},
            'has_gradient_nan': False,
            'has_gradient_inf': False,
            'details': {}
        }
        
        try:
            model.train()
            sample_input.requires_grad_(True)
            
            # 前向传播
            output = model(sample_input)
            if isinstance(output, tuple):
                output = output[0]
            
            # 计算损失
            loss = loss_fn(output, sample_input)  # 假设是重建任务
            
            # 反向传播
            loss.backward()
            
            # 检查梯度
            total_grad_norm = 0.0
            has_nan_grad = False
            has_inf_grad = False
            
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    check_result['gradient_norms'][name] = grad_norm
                    total_grad_norm += grad_norm
                    
                    if torch.isnan(param.grad).any():
                        has_nan_grad = True
                        check_result['details'][f'{name}_grad_nan'] = True
                    
                    if torch.isinf(param.grad).any():
                        has_inf_grad = True
                        check_result['details'][f'{name}_grad_inf'] = True
            
            check_result['has_gradient_nan'] = has_nan_grad
            check_result['has_gradient_inf'] = has_inf_grad
            check_result['total_gradient_norm'] = total_grad_norm
            
            # 判断状态
            if has_nan_grad or has_inf_grad:
                check_result['status'] = 'FAIL'
            elif total_grad_norm > self.validation_thresholds['gradient_norm_max']:
                check_result['status'] = 'WARNING'
                check_result['details']['gradient_explosion'] = total_grad_norm
            
            print(f"     总梯度范数: {total_grad_norm:.4f}")
            print(f"     梯度问题: NaN={has_nan_grad}, Inf={has_inf_grad}")
            
        except Exception as e:
            check_result['status'] = 'FAIL'
            check_result['details']['gradient_error'] = str(e)
            print(f"     ❌ 梯度检查失败: {e}")
        
        finally:
            # 清理梯度
            model.zero_grad()
            sample_input.grad = None
        
        return check_result
    
    def _validate_memory_usage(self, model: torch.nn.Module, sample_input: torch.Tensor) -> Dict[str, Any]:
        """验证内存使用情况"""
        print("   💾 检查内存使用...")
        
        check_result = {
            'status': 'PASS',
            'parameter_memory_mb': 0,
            'activation_memory_mb': 0,
            'details': {}
        }
        
        try:
            # 计算参数内存
            param_memory = 0
            for param in model.parameters():
                param_memory += param.nelement() * param.element_size()
            
            param_memory_mb = param_memory / (1024 ** 2)
            check_result['parameter_memory_mb'] = param_memory_mb
            
            # 估算激活内存（前向传播）
            model.eval()
            with torch.no_grad():
                with torch.profiler.profile(record_shapes=True) as prof:
                    _ = model(sample_input)
            
            # 这里简化处理，实际应该分析profiler输出
            # 假设激活内存大约是参数内存的2倍
            activation_memory_mb = param_memory_mb * 2
            check_result['activation_memory_mb'] = activation_memory_mb
            
            total_memory = param_memory_mb + activation_memory_mb
            
            # 判断状态（基于经验阈值）
            if total_memory > 8000:  # 8GB
                check_result['status'] = 'WARNING'
                check_result['details']['high_memory_usage'] = total_memory
            elif total_memory > 16000:  # 16GB
                check_result['status'] = 'FAIL'
            
            print(f"     参数内存: {param_memory_mb:.1f} MB")
            print(f"     激活内存: {activation_memory_mb:.1f} MB")
            print(f"     总内存: {total_memory:.1f} MB")
            
        except Exception as e:
            check_result['status'] = 'WARNING'
            check_result['details']['memory_check_error'] = str(e)
            print(f"     ⚠️ 内存检查不完整: {e}")
        
        return check_result
    
    def _validate_numerical_ranges(self, model: torch.nn.Module, sample_input: torch.Tensor) -> Dict[str, Any]:
        """验证数值范围稳定性"""
        print("   📏 检查数值范围...")
        
        check_result = {
            'status': 'PASS',
            'input_range': None,
            'intermediate_ranges': {},
            'details': {}
        }
        
        try:
            # 记录输入范围
            check_result['input_range'] = (sample_input.min().item(), sample_input.max().item())
            
            # 注册钩子来捕获中间层输出
            intermediate_outputs = {}
            
            def hook_fn(module, input, output):
                name = str(module)
                if isinstance(output, torch.Tensor):
                    intermediate_outputs[name] = {
                        'range': (output.min().item(), output.max().item()),
                        'mean': output.mean().item(),
                        'std': output.std().item(),
                        'has_nan': torch.isnan(output).any().item(),
                        'has_inf': torch.isinf(output).any().item()
                    }
            
            hooks = []
            for name, module in model.named_modules():
                if len(list(module.children())) == 0:  # 只注册叶子模块
                    hook = module.register_forward_hook(hook_fn)
                    hooks.append(hook)
            
            # 运行前向传播
            model.eval()
            with torch.no_grad():
                _ = model(sample_input)
            
            # 移除钩子
            for hook in hooks:
                hook.remove()
            
            check_result['intermediate_ranges'] = intermediate_outputs
            
            # 检查中间层输出
            problematic_layers = []
            for name, stats in intermediate_outputs.items():
                if stats['has_nan'] or stats['has_inf']:
                    problematic_layers.append(name)
                    check_result['details'][f'{name}_numerical_issue'] = stats
            
            if problematic_layers:
                check_result['status'] = 'FAIL'
                check_result['details']['problematic_layers'] = problematic_layers
            
            print(f"     输入范围: [{check_result['input_range'][0]:.4f}, {check_result['input_range'][1]:.4f}]")
            print(f"     中间层数量: {len(intermediate_outputs)}")
            print(f"     问题层: {len(problematic_layers)}")
            
        except Exception as e:
            check_result['status'] = 'WARNING'
            check_result['details']['range_check_error'] = str(e)
            print(f"     ⚠️ 数值范围检查不完整: {e}")
        
        return check_result
    
    def generate_validation_report(self, results: Dict[str, Any], save_path: str = None) -> str:
        """生成验证报告"""
        report_lines = []
        
        report_lines.append("=" * 60)
        report_lines.append("          模型验证报告")
        report_lines.append("=" * 60)
        report_lines.append(f"总体状态: {results['overall_status']}")
        report_lines.append(f"通过检查: {results['checks_passed']}/{results['checks_total']}")
        report_lines.append("")
        
        for check_name, check_result in results['details'].items():
            report_lines.append(f"📋 {check_name.upper()}: {check_result['status']}")
            
            if check_name == 'parameter_health':
                report_lines.append(f"   参数总数: {check_result['total_parameters']:,}")
                report_lines.append(f"   NaN参数: {check_result['nan_parameters']}")
                report_lines.append(f"   Inf参数: {check_result['inf_parameters']}")
                report_lines.append(f"   大值参数: {check_result['large_parameters']}")
                report_lines.append(f"   冻结参数: {check_result['frozen_parameters']}")
            
            elif check_name == 'forward_pass':
                if check_result['output_shape']:
                    report_lines.append(f"   输出形状: {check_result['output_shape']}")
                    report_lines.append(f"   输出范围: [{check_result['output_range'][0]:.4f}, {check_result['output_range'][1]:.4f}]")
                report_lines.append(f"   包含NaN: {check_result['has_nan']}")
                report_lines.append(f"   包含Inf: {check_result['has_inf']}")
            
            elif check_name == 'gradient_flow':
                report_lines.append(f"   总梯度范数: {check_result.get('total_gradient_norm', 0):.4f}")
                report_lines.append(f"   梯度NaN: {check_result['has_gradient_nan']}")
                report_lines.append(f"   梯度Inf: {check_result['has_gradient_inf']}")
            
            elif check_name == 'memory_usage':
                report_lines.append(f"   参数内存: {check_result['parameter_memory_mb']:.1f} MB")
                report_lines.append(f"   激活内存: {check_result['activation_memory_mb']:.1f} MB")
            
            elif check_name == 'numerical_ranges':
                if check_result['input_range']:
                    report_lines.append(f"   输入范围: [{check_result['input_range'][0]:.4f}, {check_result['input_range'][1]:.4f}]")
                report_lines.append(f"   中间层数量: {len(check_result['intermediate_ranges'])}")
            
            # 添加问题详情
            if check_result['details']:
                report_lines.append("   问题详情:")
                for detail_key, detail_value in check_result['details'].items():
                    report_lines.append(f"     - {detail_key}: {detail_value}")
            
            report_lines.append("")
        
        report = "\n".join(report_lines)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"✅ 验证报告已保存: {save_path}")
        
        return report


def load_model_and_config(model_path: str, config_path: str) -> Tuple[Any, Dict]:
    """加载模型和配置"""
    try:
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 这里需要根据实际模型结构进行加载
        # 由于模型结构复杂，这里返回占位符
        model = None
        print(f"✅ 配置加载成功: {config_path}")
        
        return model, config
        
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None, {}


def main():
    """主函数：运行验证"""
    import argparse
    
    parser = argparse.ArgumentParser(description='模型验证工具')
    parser.add_argument('--model', type=str, required=True, help='模型路径')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--input-shape', type=str, default='1,3,640,640', 
                       help='输入形状，格式: batch,channels,height,width')
    parser.add_argument('--output', type=str, default='validation_report.txt',
                       help='输出报告路径')
    
    args = parser.parse_args()
    
    # 解析输入形状
    try:
        input_shape = tuple(map(int, args.input_shape.split(',')))
    except:
        print("❌ 输入形状格式错误，使用默认值 (1,3,640,640)")
        input_shape = (1, 3, 640, 640)
    
    print(f"🔍 开始模型验证")
    print(f"   模型: {args.model}")
    print(f"   配置: {args.config}")
    print(f"   输入形状: {input_shape}")
    
    # 加载模型和配置
    model, config = load_model_and_config(args.model, args.config)
    
    if model is None:
        print("❌ 无法加载模型，验证中止")
        return
    
    # 创建验证器
    validator = ModelValidator(config, {})
    
    # 创建样本输入
    sample_input = torch.randn(input_shape)
    
    # 运行验证
    results = validator.validate_model_stability(model, sample_input)
    
    # 生成报告
    report = validator.generate_validation_report(results, args.output)
    
    print("\n" + report)
    
    # 退出码
    if results['overall_status'] == 'FAIL':
        exit(1)
    elif results['overall_status'] == 'WARNING':
        exit(2)
    else:
        exit(0)


if __name__ == '__main__':
    main()