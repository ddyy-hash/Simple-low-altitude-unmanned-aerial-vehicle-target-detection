#!/usr/bin/env python3
"""
实时训练监控工具
用于监控训练过程中的损失、梯度、数值稳定性
"""

import os
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class TrainingMonitor:
    """
    实时训练监控器
    监控损失、梯度、数值稳定性，并提供实时警报
    """
    
    def __init__(self, log_dir: str = "runs/train", check_interval: int = 10):
        self.log_dir = Path(log_dir)
        self.check_interval = check_interval  # 检查间隔（秒）
        self.monitoring_active = False
        
        # 监控数据存储
        self.loss_history = {
            'total_loss': [],
            'box_loss': [],
            'cls_loss': [],
            'dfl_loss': [],
            'illumination_loss': [],
            'timestamp': []
        }
        
        self.gradient_history = {
            'yolo_grad_norm': [],
            'illumination_grad_norm': [],
            'timestamp': []
        }
        
        # 警报阈值
        self.alert_thresholds = {
            'cls_loss_explosion': 50.0,      # 分类损失爆炸阈值
            'total_loss_high': 100.0,        # 总损失过高阈值
            'gradient_explosion': 10.0,      # 梯度爆炸阈值
            'nan_detected': True,            # NaN检测
        }
        
        # 创建监控目录
        self.monitor_dir = self.log_dir / "monitoring"
        self.monitor_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"🔍 训练监控器初始化完成")
        print(f"   监控目录: {self.monitor_dir}")
        print(f"   检查间隔: {check_interval}秒")
    
    def start_monitoring(self):
        """开始监控"""
        self.monitoring_active = True
        print("🚀 开始实时训练监控...")
        print("   监控项目: 损失值, 梯度范数, NaN检测, 损失爆炸")
        
        # 创建监控线程
        import threading
        self.monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitor_thread.start()
    
    def stop_monitoring(self):
        """停止监控"""
        self.monitoring_active = False
        print("🛑 训练监控已停止")
    
    def _monitoring_loop(self):
        """监控循环"""
        last_check_time = 0
        
        while self.monitoring_active:
            current_time = time.time()
            
            # 按间隔检查
            if current_time - last_check_time >= self.check_interval:
                try:
                    self._check_training_status()
                    last_check_time = current_time
                except Exception as e:
                    print(f"⚠️ 监控检查失败: {e}")
            
            time.sleep(1)  # 每秒检查一次是否停止
    
    def _check_training_status(self):
        """检查训练状态"""
        # 检查最新的训练日志
        latest_log = self._find_latest_log()
        if latest_log:
            self._analyze_log_file(latest_log)
        
        # 检查梯度文件（如果有）
        self._check_gradient_files()
        
        # 生成实时报告
        self._generate_monitoring_report()
    
    def _find_latest_log(self) -> Optional[Path]:
        """找到最新的训练日志文件"""
        log_files = list(self.log_dir.rglob("*.log"))
        log_files.extend(list(self.log_dir.rglob("epoch_losses.csv")))
        
        if not log_files:
            return None
        
        # 返回最新的文件
        latest_log = max(log_files, key=lambda x: x.stat().st_mtime)
        return latest_log
    
    def _analyze_log_file(self, log_file: Path):
        """分析日志文件"""
        try:
            with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()[-50:]  # 读取最后50行
            
            for line in lines:
                self._parse_log_line(line)
                
        except Exception as e:
            print(f"⚠️ 日志文件分析失败: {e}")
    
    def _parse_log_line(self, line: str):
        """解析日志行"""
        line = line.strip()
        current_time = time.time()
        
        # 检测NaN
        if 'nan' in line.lower() or 'inf' in line.lower():
            print(f"🚨 ALERT: 检测到NaN/Inf在日志中: {line}")
            self._trigger_alert("nan_detected", f"NaN/Inf detected: {line}")
        
        # 解析损失值
        if 'box_loss' in line and 'cls_loss' in line and 'dfl_loss' in line:
            try:
                # 解析YOLO格式的损失行
                parts = line.split()
                box_loss = None
                cls_loss = None
                dfl_loss = None
                
                for i, part in enumerate(parts):
                    if 'box_loss' in part and i+1 < len(parts):
                        box_loss = float(parts[i+1])
                    elif 'cls_loss' in part and i+1 < len(parts):
                        cls_loss = float(parts[i+1])
                    elif 'dfl_loss' in part and i+1 < len(parts):
                        dfl_loss = float(parts[i+1])
                
                if box_loss is not None and cls_loss is not None and dfl_loss is not None:
                    # 更新损失历史
                    self.loss_history['box_loss'].append(box_loss)
                    self.loss_history['cls_loss'].append(cls_loss)
                    self.loss_history['dfl_loss'].append(dfl_loss)
                    self.loss_history['timestamp'].append(current_time)
                    
                    # 计算总损失（近似）
                    total_loss = box_loss + cls_loss + dfl_loss
                    self.loss_history['total_loss'].append(total_loss)
                    
                    # 检查损失异常
                    self._check_loss_anomalies(box_loss, cls_loss, dfl_loss, total_loss)
                    
            except (ValueError, IndexError):
                pass
        
        # 解析梯度信息
        if '梯度范数' in line or 'grad_norm' in line.lower():
            try:
                if 'YOLO梯度范数' in line:
                    parts = line.split(':')
                    if len(parts) > 1:
                        grad_norm = float(parts[1].strip())
                        self.gradient_history['yolo_grad_norm'].append(grad_norm)
                        self.gradient_history['timestamp'].append(current_time)
                        
                        if grad_norm > self.alert_thresholds['gradient_explosion']:
                            self._trigger_alert("gradient_explosion", 
                                              f"YOLO梯度爆炸: {grad_norm:.2f}")
                
                elif '光照模块梯度范数' in line:
                    parts = line.split(':')
                    if len(parts) > 1:
                        grad_norm = float(parts[1].strip())
                        self.gradient_history['illumination_grad_norm'].append(grad_norm)
                        self.gradient_history['timestamp'].append(current_time)
                        
                        if grad_norm > self.alert_thresholds['gradient_explosion']:
                            self._trigger_alert("gradient_explosion", 
                                              f"光照模块梯度爆炸: {grad_norm:.2f}")
            except (ValueError, IndexError):
                pass
    
    def _check_loss_anomalies(self, box_loss: float, cls_loss: float, dfl_loss: float, total_loss: float):
        """检查损失异常"""
        # 检查分类损失爆炸
        if cls_loss > self.alert_thresholds['cls_loss_explosion']:
            self._trigger_alert("cls_loss_explosion", 
                              f"分类损失异常: {cls_loss:.2f} (阈值: {self.alert_thresholds['cls_loss_explosion']})")
        
        # 检查总损失过高
        if total_loss > self.alert_thresholds['total_loss_high']:
            self._trigger_alert("total_loss_high", 
                              f"总损失过高: {total_loss:.2f} (阈值: {self.alert_thresholds['total_loss_high']})")
        
        # 检查损失突然变化
        if len(self.loss_history['cls_loss']) > 5:
            recent_cls = self.loss_history['cls_loss'][-5:]
            if max(recent_cls) / (min(recent_cls) + 1e-7) > 10:  # 10倍变化
                self._trigger_alert("loss_volatility", 
                                  f"分类损失波动过大: {min(recent_cls):.2f} -> {max(recent_cls):.2f}")
    
    def _check_gradient_files(self):
        """检查梯度文件（如果有）"""
        # 这里可以扩展为检查实际的梯度文件
        pass
    
    def _trigger_alert(self, alert_type: str, message: str):
        """触发警报"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        alert_message = f"[{timestamp}] 🚨 {alert_type.upper()}: {message}"
        
        print(alert_message)
        
        # 记录到警报文件
        alert_file = self.monitor_dir / "alerts.log"
        with open(alert_file, 'a', encoding='utf-8') as f:
            f.write(alert_message + '\n')
        
        # 这里可以添加其他警报方式，比如邮件、短信等
    
    def _generate_monitoring_report(self):
        """生成监控报告"""
        if len(self.loss_history['timestamp']) < 2:
            return
        
        # 生成损失趋势图
        self._plot_loss_trend()
        
        # 生成梯度趋势图
        if len(self.gradient_history['timestamp']) > 1:
            self._plot_gradient_trend()
        
        # 生成文本报告
        self._generate_text_report()
    
    def _plot_loss_trend(self):
        """绘制损失趋势图"""
        try:
            plt.figure(figsize=(12, 8))
            
            timestamps = self.loss_history['timestamp']
            # 转换为相对时间（分钟）
            if timestamps:
                start_time = timestamps[0]
                relative_times = [(t - start_time) / 60 for t in timestamps]
                
                # 绘制各损失分量
                plt.subplot(2, 1, 1)
                plt.plot(relative_times, self.loss_history['box_loss'], label='Box Loss', alpha=0.7)
                plt.plot(relative_times, self.loss_history['cls_loss'], label='Cls Loss', alpha=0.7)
                plt.plot(relative_times, self.loss_history['dfl_loss'], label='DFL Loss', alpha=0.7)
                plt.ylabel('Loss Values')
                plt.legend()
                plt.title('Training Loss Components')
                plt.grid(True, alpha=0.3)
                
                # 绘制总损失
                plt.subplot(2, 1, 2)
                plt.plot(relative_times, self.loss_history['total_loss'], label='Total Loss', color='red', linewidth=2)
                plt.axhline(y=self.alert_thresholds['total_loss_high'], color='r', linestyle='--', 
                           label=f'High Loss Threshold ({self.alert_thresholds["total_loss_high"]})')
                plt.xlabel('Time (minutes)')
                plt.ylabel('Total Loss')
                plt.legend()
                plt.title('Total Training Loss')
                plt.grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.savefig(self.monitor_dir / 'loss_trend.png', dpi=150, bbox_inches='tight')
                plt.close()
                
        except Exception as e:
            print(f"⚠️ 损失趋势图生成失败: {e}")
    
    def _plot_gradient_trend(self):
        """绘制梯度趋势图"""
        try:
            plt.figure(figsize=(10, 6))
            
            timestamps = self.gradient_history['timestamp']
            if timestamps:
                start_time = timestamps[0]
                relative_times = [(t - start_time) / 60 for t in timestamps]
                
                plt.plot(relative_times, self.gradient_history['yolo_grad_norm'], 
                        label='YOLO Gradient Norm', linewidth=2)
                plt.plot(relative_times, self.gradient_history['illumination_grad_norm'], 
                        label='Illumination Gradient Norm', linewidth=2)
                
                plt.axhline(y=self.alert_thresholds['gradient_explosion'], color='r', linestyle='--',
                           label=f'Gradient Explosion Threshold ({self.alert_thresholds["gradient_explosion"]})')
                
                plt.xlabel('Time (minutes)')
                plt.ylabel('Gradient Norm')
                plt.title('Training Gradient Norms')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.savefig(self.monitor_dir / 'gradient_trend.png', dpi=150, bbox_inches='tight')
                plt.close()
                
        except Exception as e:
            print(f"⚠️ 梯度趋势图生成失败: {e}")
    
    def _generate_text_report(self):
        """生成文本报告"""
        report_file = self.monitor_dir / "training_report.txt"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=== 训练监控报告 ===\n")
            f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"监控数据点数: {len(self.loss_history['timestamp'])}\n\n")
            
            # 损失统计
            if self.loss_history['total_loss']:
                f.write("损失统计:\n")
                f.write(f"  总损失: 平均={np.mean(self.loss_history['total_loss']):.2f}, "
                       f"最大={np.max(self.loss_history['total_loss']):.2f}, "
                       f"最小={np.min(self.loss_history['total_loss']):.2f}\n")
                
                f.write(f"  框损失: 平均={np.mean(self.loss_history['box_loss']):.2f}, "
                       f"最大={np.max(self.loss_history['box_loss']):.2f}\n")
                
                f.write(f"  分类损失: 平均={np.mean(self.loss_history['cls_loss']):.2f}, "
                       f"最大={np.max(self.loss_history['cls_loss']):.2f}\n")
                
                f.write(f"  DFL损失: 平均={np.mean(self.loss_history['dfl_loss']):.2f}, "
                       f"最大={np.max(self.loss_history['dfl_loss']):.2f}\n\n")
            
            # 梯度统计
            if self.gradient_history['yolo_grad_norm']:
                f.write("梯度统计:\n")
                f.write(f"  YOLO梯度范数: 平均={np.mean(self.gradient_history['yolo_grad_norm']):.4f}, "
                       f"最大={np.max(self.gradient_history['yolo_grad_norm']):.4f}\n")
                
            if self.gradient_history['illumination_grad_norm']:
                f.write(f"  光照模块梯度范数: 平均={np.mean(self.gradient_history['illumination_grad_norm']):.4f}, "
                       f"最大={np.max(self.gradient_history['illumination_grad_norm']):.4f}\n")
            
            f.write("\n训练状态: ✅ 正常\n" if not self._has_recent_alerts() else "\n训练状态: ⚠️ 需要关注\n")
    
    def _has_recent_alerts(self, minutes: int = 10) -> bool:
        """检查最近是否有警报"""
        alert_file = self.monitor_dir / "alerts.log"
        if not alert_file.exists():
            return False
        
        try:
            with open(alert_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            if not lines:
                return False
            
            # 检查最近minutes分钟内的警报
            recent_threshold = time.time() - (minutes * 60)
            for line in reversed(lines[-10:]):  # 检查最后10行
                if '[' in line and ']' in line:
                    timestamp_str = line.split('[')[1].split(']')[0]
                    alert_time = time.mktime(time.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S"))
                    if alert_time > recent_threshold:
                        return True
            
            return False
        except:
            return False
    
    def get_summary(self) -> Dict:
        """获取监控摘要"""
        return {
            'loss_count': len(self.loss_history['timestamp']),
            'gradient_count': len(self.gradient_history['timestamp']),
            'has_alerts': self._has_recent_alerts(),
            'latest_loss': self.loss_history['total_loss'][-1] if self.loss_history['total_loss'] else None,
            'report_path': str(self.monitor_dir / "training_report.txt")
        }


def create_emergency_stop_script():
    """创建紧急停止脚本"""
    script_content = '''#!/bin/bash
# 紧急停止训练脚本

echo "🚨 紧急停止训练进程..."

# 查找并杀死训练进程
pids=$(ps aux | grep "train_yolov8" | grep -v grep | awk '{print $2}')
if [ -n "$pids" ]; then
    echo "找到训练进程: $pids"
    kill -9 $pids
    echo "✅ 训练进程已停止"
else
    echo "⚠️ 未找到训练进程"
fi

# 查找Python进程
python_pids=$(ps aux | grep "python" | grep "train" | grep -v grep | awk '{print $2}')
if [ -n "$python_pids" ]; then
    echo "找到Python训练进程: $python_pids"
    kill -9 $python_pids
    echo "✅ Python训练进程已停止"
fi

echo "🛑 紧急停止完成"
'''

    script_path = Path("emergency_stop_training.sh")
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    # 设置执行权限
    import os
    os.chmod(script_path, 0o755)
    
    print(f"✅ 紧急停止脚本已创建: {script_path}")
    return script_path


def main():
    """主函数：启动监控"""
    import argparse
    
    parser = argparse.ArgumentParser(description='训练监控工具')
    parser.add_argument('--log-dir', type=str, default='runs/train', 
                       help='训练日志目录')
    parser.add_argument('--interval', type=int, default=10,
                       help='监控检查间隔（秒）')
    parser.add_argument('--create-stop-script', action='store_true',
                       help='创建紧急停止脚本')
    
    args = parser.parse_args()
    
    if args.create_stop_script:
        create_emergency_stop_script()
        return
    
    # 启动监控
    monitor = TrainingMonitor(log_dir=args.log_dir, check_interval=args.interval)
    monitor.start_monitoring()
    
    print("监控已启动，按 Ctrl+C 停止...")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        monitor.stop_monitoring()
        print("监控已停止")


if __name__ == '__main__':
    main()