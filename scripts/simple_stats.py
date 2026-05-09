#!/usr/bin/env python3
"""
简单数据集统计脚本（多类别版本）
"""

import json
from pathlib import Path
from collections import Counter


CLASS_NAMES = [
    '透裂',
    '板面破损',
    '杂质',
    '板面凹坑',
    '划痕',
    '纤维素聚集',
    '油污',
    '深色斑点'
]


def main():
    yolo_dir = Path(__file__).parent.parent / 'datasets' / 'fiberboard_defects_yolo'
    
    print("="*80)
    print("纤维板缺陷数据集统计（多类别）")
    print("="*80)
    
    total_images = 0
    total_labels = 0
    total_objects = 0
    labeled_images = 0
    
    class_stats_by_split = {
        'train': Counter(),
        'val': Counter(),
        'test': Counter()
    }
    overall_class_stats = Counter()
    
    stats_by_split = {}
    
    for split in ['train', 'val', 'test']:
        img_dir = yolo_dir / 'images' / split
        label_dir = yolo_dir / 'labels' / split
        
        images = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')) + list(img_dir.glob('*.jpeg'))
        labels = list(label_dir.glob('*.txt'))
        
        num_objects = 0
        num_labeled = 0
        
        for label_file in labels:
            if label_file.stat().st_size > 0:
                num_labeled += 1
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            if 0 <= class_id < len(CLASS_NAMES):
                                class_name = CLASS_NAMES[class_id]
                                class_stats_by_split[split][class_name] += 1
                                overall_class_stats[class_name] += 1
                                num_objects += 1
        
        stats_by_split[split] = {
            'images': len(images),
            'labels': len(labels),
            'labeled': num_labeled,
            'objects': num_objects
        }
        
        total_images += len(images)
        total_labels += len(labels)
        total_objects += num_objects
        labeled_images += num_labeled
    
    print(f"\n📊 总体统计:")
    print(f"  总图片数: {total_images}")
    print(f"  总标注数: {total_labels}")
    print(f"  有标注图片: {labeled_images}")
    print(f"  总目标数: {total_objects}")
    
    print(f"\n📋 类别统计（总体）:")
    print("-"*80)
    for name in CLASS_NAMES:
        count = overall_class_stats.get(name, 0)
        percentage = (count / total_objects * 100) if total_objects > 0 else 0
        print(f"  {name:10s}: {count:4d} 个 ({percentage:5.1f}%)")
    print("-"*80)
    
    print(f"\n📁 各数据集详情:")
    for split in ['train', 'val', 'test']:
        s = stats_by_split[split]
        print(f"\n  {split.upper()}:")
        print(f"    图片: {s['images']}")
        print(f"    标注: {s['labels']}")
        print(f"    有标注: {s['labeled']}")
        print(f"    目标数: {s['objects']}")
        print(f"    类别分布:")
        for name in CLASS_NAMES:
            count = class_stats_by_split[split].get(name, 0)
            if count > 0:
                print(f"      {name}: {count}")
    
    print("\n" + "="*80)
    print("✅ 数据集已就绪，可以开始训练！")
    print("="*80)


if __name__ == "__main__":
    main()
