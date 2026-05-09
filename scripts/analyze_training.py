#!/usr/bin/env python3
"""
分析训练结果，评估拟合情况和合适的epoch数
"""

import sys
import csv
from pathlib import Path

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("Warning: numpy not available, some analysis will be limited")

def analyze_training_results(results_csv_path: str):
    """分析训练结果CSV文件"""
    
    if not Path(results_csv_path).exists():
        print(f"[错误] 文件不存在: {results_csv_path}")
        return
    
    # Read CSV file
    with open(results_csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    if not rows:
        print(f"[错误] CSV文件为空: {results_csv_path}")
        return
    
    # Convert to list of dicts with numeric values
    df = []
    for row in rows:
        numeric_row = {}
        for key, value in row.items():
            try:
                numeric_row[key] = float(value)
            except (ValueError, TypeError):
                numeric_row[key] = value
        df.append(numeric_row)
    
    total_epochs = len(df)
    
    print("=" * 80)
    print("训练数据分析报告")
    print("=" * 80)
    
    # 基本信息
    total_epochs = len(df)
    planned_epochs = 100  # 从配置中获取，这里假设是100
    print(f"\n[基本信息]")
    print(f"  实际训练epoch数: {total_epochs}")
    print(f"  计划训练epoch数: {planned_epochs}")
    print(f"  完成度: {total_epochs/planned_epochs*100:.1f}%")
    
    # 最佳性能
    map50_values = [row['metrics/mAP50(B)'] for row in df]
    best_map50 = max(map50_values)
    best_map50_idx = map50_values.index(best_map50)
    best_map50_epoch = int(df[best_map50_idx]['epoch'])
    best_map50_95 = df[best_map50_idx]['metrics/mAP50-95(B)']
    
    print(f"\n[最佳性能]")
    print(f"  最佳epoch: {best_map50_epoch}")
    print(f"  最佳mAP50: {best_map50:.4f} ({best_map50*100:.2f}%)")
    print(f"  最佳mAP50-95: {best_map50_95:.4f} ({best_map50_95*100:.2f}%)")
    
    # 最后性能
    last_row = df[-1]
    last_epoch = int(last_row['epoch'])
    last_map50 = last_row['metrics/mAP50(B)']
    last_map50_95 = last_row['metrics/mAP50-95(B)']
    
    print(f"\n[最后性能] Epoch {last_epoch}:")
    print(f"  mAP50: {last_map50:.4f} ({last_map50*100:.2f}%)")
    print(f"  mAP50-95: {last_map50_95:.4f} ({last_map50_95*100:.2f}%)")
    
    # 拟合分析
    print(f"\n[拟合分析]")
    
    # 检查最后10个epoch的性能变化
    if total_epochs >= 10:
        last_10 = df[-10:]
        map50_trend = [row['metrics/mAP50(B)'] for row in last_10]
        map50_95_trend = [row['metrics/mAP50-95(B)'] for row in last_10]
        
        if HAS_NUMPY:
            # 计算趋势（线性回归斜率）
            x = np.arange(len(map50_trend))
            map50_slope = np.polyfit(x, map50_trend, 1)[0]
            map50_95_slope = np.polyfit(x, map50_95_trend, 1)[0]
            
            map50_std = np.std(map50_trend)
            map50_95_std = np.std(map50_95_trend)
        else:
            # Simple trend calculation without numpy
            map50_slope = (map50_trend[-1] - map50_trend[0]) / len(map50_trend)
            map50_95_slope = (map50_95_trend[-1] - map50_95_trend[0]) / len(map50_95_trend)
            
            # Calculate std manually
            map50_mean = sum(map50_trend) / len(map50_trend)
            map50_std = (sum((x - map50_mean) ** 2 for x in map50_trend) / len(map50_trend)) ** 0.5
            map50_95_mean = sum(map50_95_trend) / len(map50_95_trend)
            map50_95_std = (sum((x - map50_95_mean) ** 2 for x in map50_95_trend) / len(map50_95_trend)) ** 0.5
        
        print(f"  最后10个epoch mAP50趋势: {map50_slope:.6f} (正值=上升, 负值=下降)")
        print(f"  最后10个epoch mAP50标准差: {map50_std:.6f} (越小越稳定)")
        print(f"  最后10个epoch mAP50-95趋势: {map50_95_slope:.6f}")
        print(f"  最后10个epoch mAP50-95标准差: {map50_95_std:.6f}")
        
        # 判断是否拟合
        if map50_slope < -0.001:
            print(f"  [警告] mAP50呈下降趋势，可能过拟合")
        elif map50_slope < 0.0001 and map50_std < 0.01:
            print(f"  [成功] mAP50趋于稳定，可能已拟合")
        elif map50_slope > 0.001:
            print(f"  [上升] mAP50仍在上升，还有提升空间")
        else:
            print(f"  [稳定] mAP50变化很小，可能接近拟合")
    
    # 早停分析
    print(f"\n[早停分析]")
    if total_epochs < planned_epochs:
        print(f"  [警告] 训练提前结束 (在epoch {total_epochs}停止，计划{planned_epochs})")
        
        # 检查最后10个epoch是否有提升
        if total_epochs >= 10:
            last_10_map50 = [row['metrics/mAP50(B)'] for row in df[-10:]]
            best_in_last_10 = max(last_10_map50)
            worst_in_last_10 = min(last_10_map50)
            improvement = best_in_last_10 - worst_in_last_10
            
            print(f"  最后10个epoch mAP50变化范围: {worst_in_last_10:.4f} - {best_in_last_10:.4f}")
            print(f"  最后10个epoch最大提升: {improvement:.4f}")
            
            if improvement < 0.005:  # 提升小于0.5%
                print(f"  [提示] 可能原因: 验证指标在10个epoch内无明显提升，触发早停(patience=10)")
                print(f"  [建议] 如果希望继续训练，可以:")
                print(f"     - 增加patience值 (如patience=20或30)")
                print(f"     - 或者继续从last.pt恢复训练")
            else:
                print(f"  [警告] 最后10个epoch仍有提升，但训练停止了")
                print(f"  [提示] 可能原因: 其他原因导致训练中断")
    else:
        print(f"  [成功] 训练完成所有计划的epoch")
    
    # 推荐epoch数
    print(f"\n[推荐epoch数分析]")
    if total_epochs < planned_epochs:
        # 如果提前停止，分析是否需要更多epoch
        if total_epochs >= 10:
            last_10_map50 = [row['metrics/mAP50(B)'] for row in df[-10:]]
            if HAS_NUMPY:
                std_check = np.std(last_10_map50) < 0.01
                diff_check = np.mean(np.diff(last_10_map50)) < 0.001
            else:
                mean = sum(last_10_map50) / len(last_10_map50)
                std_check = (sum((x - mean) ** 2 for x in last_10_map50) / len(last_10_map50)) ** 0.5 < 0.01
                diffs = [last_10_map50[i+1] - last_10_map50[i] for i in range(len(last_10_map50)-1)]
                diff_check = sum(diffs) / len(diffs) < 0.001 if diffs else False
            
            if std_check and diff_check:
                print(f"  [成功] 当前epoch数({total_epochs})可能已足够，模型已拟合")
                print(f"  [建议] 可以尝试30-50个epoch，观察是否还有提升")
            else:
                print(f"  [建议] 继续训练到50-80个epoch，观察性能是否继续提升")
    else:
        print(f"  [成功] 已完成{total_epochs}个epoch，可以评估是否需要更多训练")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="分析训练结果")
    parser.add_argument(
        '--results',
        type=str,
        default='runs/baseline_low_vram72/results.csv',
        help='训练结果CSV文件路径'
    )
    
    args = parser.parse_args()
    analyze_training_results(args.results)
