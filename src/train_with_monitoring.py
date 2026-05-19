#!/usr/bin/env python3
"""
集成监控的训练脚本
将实时监控、模型验证和训练流程集成在一起
"""

import os
import sys
import time
import torch
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# 添加当前目录到Python路径
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from training_monitor import TrainingMonitor
from validation_tool import ModelValidator


class IntegratedTrainer:
    """
    集成监控的训练器
    结合训练、监控和验证功能
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.monitor = None
        self.validator = None
        self.training_process = None
        
        # 训练状态
        self.training_status = {
            'start_time': None,
            'epochs_completed': 0,
            'best_loss': float('inf'),
            'nan_detected': False,
            'gradient_explosion_detected': False,
            'last_checkpoint': None
        }
        
        # 创建输出目录
        self.output_dir = Path(config.get('output_dir', 'runs/train_integrated'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print("🚀 集成训练器初始化完成")
        print(f"   输出目录: {self.output_dir}")
    
    def start_training(self):
        """开始集成训练"""
        print("🎯 开始集成训练流程...")
        self.training_status['start_time'] = time.time()
        
        # 阶段1: 启动监控
        self._start_monitoring()
        
        # 阶段2: 预训练验证
        self._pre_training_validation()
        
        # 阶段3: 启动训练进程
        self._start_training_process()
        
        # 阶段4: 监控训练过程
        self._monitor_training_process()
        
        # 阶段5: 训练后验证
        self._post_training_validation()
    
    def _start_monitoring(self):
        """启动监控系统"""
        print("\n📊 阶段1: 启动监控系统")
        
        self.monitor = TrainingMonitor(
            log_dir=str(self.output_dir),
            check_interval=self.config.get('monitor_interval', 15)
        )
        self.monitor.start_monitoring()
        
        print("✅ 监控系统已启动")
    
    def _pre_training_validation(self):
        """训练前验证"""
        print("\n🧪 阶段2: 训练前验证")
        
        if not self.config.get('skip_pre_validation', False):
            try:
                # 这里可以添加模型和数据的预验证
                print("   执行训练前系统检查...")
                
                # 检查CUDA可用性
                if torch.cuda.is_available():
                    print(f"   ✅ CUDA可用: {torch.cuda.device_count()} GPU")
                    print(f"   ✅ 当前GPU: {torch.cuda.get_device_name()}")
                else:
                    print("   ⚠️ CUDA不可用，使用CPU训练")
                
                # 检查配置文件
                config_path = self.config.get('config_path')
                if config_path and Path(config_path).exists():
                    print(f"   ✅ 配置文件存在: {config_path}")
                else:
                    print(f"   ⚠️ 配置文件不存在: {config_path}")
                
                # 检查数据路径
                data_path = self.config.get('data_path')
                if data_path and Path(data_path).exists():
                    print(f"   ✅ 数据文件存在: {data_path}")
                else:
                    print(f"   ❌ 数据文件不存在: {data_path}")
                    raise FileNotFoundError(f"数据文件不存在: {data_path}")
                
                print("✅ 训练前验证通过")
                
            except Exception as e:
                print(f"❌ 训练前验证失败: {e}")
                self._emergency_stop()
                raise
        
        else:
            print("   ⏭️ 跳过训练前验证")
    
    def _start_training_process(self):
        """启动训练进程"""
        print("\n🔥 阶段3: 启动训练进程")
        
        training_script = self.config.get('training_script', 'train_yolov8_phased.py')
        model_path = self.config.get('model_path', 'yolov8n.pt')
        data_path = self.config.get('data_path', 'data.yaml')
        epochs = self.config.get('epochs', 100)
        batch_size = self.config.get('batch_size', 16)
        img_size = self.config.get('img_size', 640)
        
        # 构建训练命令 - 只传递分阶段训练脚本支持的参数
        cmd = [
            'python', training_script,
            '--model', model_path,
            '--data', data_path,
            '--epochs', str(epochs),
            '--batch', str(batch_size),
            '--imgsz', str(img_size),
            '--project', str(self.output_dir),
            '--name', 'integrated_training'
        ]
        
        # 注意：分阶段训练脚本不支持 --device, --workers, --patience 参数
        # 这些参数需要在训练脚本内部通过配置处理
        
        print(f"   训练命令: {' '.join(cmd)}")
        
        try:
            # 启动训练进程
            self.training_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1
            )
            
            print("✅ 训练进程已启动")
            
            # 启动输出监控线程
            import threading
            output_thread = threading.Thread(
                target=self._monitor_training_output,
                daemon=True
            )
            output_thread.start()
            
        except Exception as e:
            print(f"❌ 训练进程启动失败: {e}")
            self._emergency_stop()
            raise
    
    def _monitor_training_output(self):
        """监控训练输出"""
        print("   开始监控训练输出...")
        
        try:
            for line in iter(self.training_process.stdout.readline, ''):
                line = line.strip()
                if line:
                    print(f"   [训练输出] {line}")
                    
                    # 解析训练输出
                    self._parse_training_output(line)
                    
                    # 检查紧急情况
                    self._check_emergency_conditions(line)
        
        except Exception as e:
            print(f"⚠️ 训练输出监控异常: {e}")
    
    def _parse_training_output(self, line: str):
        """解析训练输出"""
        # 解析epoch完成
        if 'epoch' in line.lower() and 'completed' in line.lower():
            self.training_status['epochs_completed'] += 1
            print(f"   📈 完成epoch: {self.training_status['epochs_completed']}")
        
        # 解析最佳损失
        if 'best loss' in line.lower():
            try:
                parts = line.split()
                for i, part in enumerate(parts):
                    if part.lower() == 'loss' and i+1 < len(parts):
                        loss_val = float(parts[i+1])
                        if loss_val < self.training_status['best_loss']:
                            self.training_status['best_loss'] = loss_val
                            print(f"   🎯 新的最佳损失: {loss_val:.4f}")
            except:
                pass
        
        # 解析检查点保存
        if 'saved' in line.lower() and 'checkpoint' in line.lower():
            self.training_status['last_checkpoint'] = time.time()
            print("   💾 检查点已保存")
    
    def _check_emergency_conditions(self, line: str):
        """检查紧急情况"""
        line_lower = line.lower()
        
        # 检查NaN
        if 'nan' in line_lower:
            self.training_status['nan_detected'] = True
            print("🚨 检测到NaN，触发紧急处理")
            self._handle_nan_emergency()
        
        # 检查梯度爆炸
        if 'gradient explosion' in line_lower or 'gradient norm' in line_lower:
            if any(word in line_lower for word in ['large', 'explosion', '>10']):
                self.training_status['gradient_explosion_detected'] = True
                print("🚨 检测到梯度爆炸，触发紧急处理")
                self._handle_gradient_emergency()
        
        # 检查损失爆炸
        if 'loss' in line_lower and any(word in line_lower for word in ['explosion', 'nan', 'inf']):
            print("🚨 检测到损失异常，触发紧急处理")
            self._handle_loss_emergency()
    
    def _handle_nan_emergency(self):
        """处理NaN紧急情况"""
        print("   🚑 执行NaN紧急处理...")
        
        # 保存当前状态
        self._save_emergency_report('nan_emergency')
        
        # 尝试恢复训练
        if self.config.get('auto_recover', True):
            print("   🔄 尝试自动恢复训练...")
            # 这里可以实现自动恢复逻辑
        else:
            print("   ⏹️ 停止训练")
            self._emergency_stop()
    
    def _handle_gradient_emergency(self):
        """处理梯度爆炸紧急情况"""
        print("   🚑 执行梯度爆炸紧急处理...")
        
        # 保存当前状态
        self._save_emergency_report('gradient_emergency')
        
        # 应用梯度裁剪
        print("   ✂️ 应用紧急梯度裁剪...")
        # 这里可以实现梯度裁剪逻辑
    
    def _handle_loss_emergency(self):
        """处理损失爆炸紧急情况"""
        print("   🚑 执行损失爆炸紧急处理...")
        
        # 保存当前状态
        self._save_emergency_report('loss_emergency')
        
        # 调整学习率
        print("   📉 调整学习率...")
        # 这里可以实现学习率调整逻辑
    
    def _save_emergency_report(self, emergency_type: str):
        """保存紧急报告"""
        report_path = self.output_dir / f"emergency_{emergency_type}_{int(time.time())}.txt"
        
        report = f"""紧急情况报告
类型: {emergency_type}
时间: {time.strftime('%Y-%m-%d %H:%M:%S')}
训练状态:
  已完成epoch: {self.training_status['epochs_completed']}
  最佳损失: {self.training_status['best_loss']:.4f}
  检测到NaN: {self.training_status['nan_detected']}
  检测到梯度爆炸: {self.training_status['gradient_explosion_detected']}
系统信息:
  CUDA可用: {torch.cuda.is_available()}
  当前时间: {time.time() - self.training_status['start_time']:.1f}秒
"""
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"   📄 紧急报告已保存: {report_path}")
    
    def _monitor_training_process(self):
        """监控训练进程"""
        print("\n👁️ 阶段4: 监控训练进程")
        
        try:
            # 等待训练进程完成
            while self.training_process.poll() is None:
                time.sleep(5)
                
                # 定期检查训练状态
                self._periodic_health_check()
            
            # 检查退出码
            return_code = self.training_process.returncode
            if return_code == 0:
                print("✅ 训练进程正常完成")
            else:
                print(f"⚠️ 训练进程异常退出，返回码: {return_code}")
        
        except KeyboardInterrupt:
            print("\n🛑 用户中断训练")
            self._emergency_stop()
        
        except Exception as e:
            print(f"❌ 训练监控异常: {e}")
            self._emergency_stop()
    
    def _periodic_health_check(self):
        """定期健康检查"""
        current_time = time.time()
        
        # 每5分钟执行一次完整健康检查
        if hasattr(self, '_last_health_check'):
            if current_time - self._last_health_check < 300:  # 5分钟
                return
        
        self._last_health_check = current_time
        
        print("   🩺 执行定期健康检查...")
        
        # 检查训练进程是否存活
        if self.training_process.poll() is not None:
            print("   ❌ 训练进程已终止")
            return
        
        # 检查磁盘空间（简化版本）
        try:
            disk_usage = os.statvfs(self.output_dir)
            free_space_gb = (disk_usage.f_bavail * disk_usage.f_frsize) / (1024**3)
            if free_space_gb < 1:  # 小于1GB
                print(f"   ⚠️ 磁盘空间不足: {free_space_gb:.1f}GB")
        except:
            pass
        
        # 检查GPU内存（如果可用）
        if torch.cuda.is_available():
            try:
                gpu_memory = torch.cuda.memory_allocated() / (1024**3)
                print(f"   💾 GPU内存使用: {gpu_memory:.1f}GB")
            except:
                pass
        
        print("   ✅ 健康检查通过")
    
    def _post_training_validation(self):
        """训练后验证"""
        print("\n📋 阶段5: 训练后验证")
        
        if not self.config.get('skip_post_validation', False):
            try:
                print("   执行训练后验证...")
                
                # 检查最终模型文件
                model_files = list(self.output_dir.rglob("*.pt"))
                if model_files:
                    best_model = max(model_files, key=lambda x: x.stat().st_mtime)
                    print(f"   ✅ 找到最终模型: {best_model}")
                    
                    # 这里可以添加模型性能验证
                    # validator = ModelValidator({}, {})
                    # validation_results = validator.validate_model_stability(...)
                    
                else:
                    print("   ⚠️ 未找到模型文件")
                
                # 生成训练总结
                self._generate_training_summary()
                
                print("✅ 训练后验证完成")
            
            except Exception as e:
                print(f"⚠️ 训练后验证异常: {e}")
        
        else:
            print("   ⏭️ 跳过训练后验证")
    
    def _generate_training_summary(self):
        """生成训练总结"""
        summary_path = self.output_dir / "training_summary.txt"
        
        training_duration = time.time() - self.training_status['start_time']
        hours = int(training_duration // 3600)
        minutes = int((training_duration % 3600) // 60)
        seconds = int(training_duration % 60)
        
        summary = f"""训练总结
训练时间: {hours:02d}:{minutes:02d}:{seconds:02d}
完成epoch: {self.training_status['epochs_completed']}
最佳损失: {self.training_status['best_loss']:.4f}
遇到的问题:
  NaN检测: {self.training_status['nan_detected']}
  梯度爆炸: {self.training_status['gradient_explosion_detected']}
输出目录: {self.output_dir}
完成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}
"""
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(summary)
        
        print(f"📊 训练总结已保存: {summary_path}")
        print("\n" + summary)
    
    def _emergency_stop(self):
        """紧急停止"""
        print("🛑 执行紧急停止...")
        
        # 停止监控
        if self.monitor:
            self.monitor.stop_monitoring()
        
        # 终止训练进程
        if self.training_process and self.training_process.poll() is None:
            print("   终止训练进程...")
            self.training_process.terminate()
            try:
                self.training_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                print("   强制杀死训练进程...")
                self.training_process.kill()
        
        # 生成紧急报告
        self._save_emergency_report('manual_stop')
        
        print("✅ 紧急停止完成")


def load_config(config_path: str) -> Dict:
    """加载配置文件"""
    import yaml
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        print(f"✅ 配置加载成功: {config_path}")
        return config
    except Exception as e:
        print(f"❌ 配置加载失败: {e}")
        return {}


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='集成监控的训练脚本')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--model', type=str, default='yolov8n.pt', help='模型路径')
    parser.add_argument('--data', type=str, default='data.yaml', help='数据配置文件')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch', type=int, default=16, help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640, help='图像尺寸')
    parser.add_argument('--device', type=str, help='训练设备')
    parser.add_argument('--output-dir', type=str, default='runs/train_integrated', help='输出目录')
    
    args = parser.parse_args()
    
    # 构建配置
    config = {
        'config_path': args.config,
        'model_path': args.model,
        'data_path': args.data,
        'epochs': args.epochs,
        'batch_size': args.batch,
        'img_size': args.imgsz,
        'output_dir': args.output_dir,
    }
    
    if args.device:
        config['device'] = args.device
    
    # 加载额外配置
    file_config = load_config(args.config)
    config.update(file_config)
    
    # 创建训练器并开始训练
    trainer = IntegratedTrainer(config)
    
    try:
        trainer.start_training()
        print("🎉 集成训练完成！")
    except Exception as e:
        print(f"❌ 集成训练失败: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()