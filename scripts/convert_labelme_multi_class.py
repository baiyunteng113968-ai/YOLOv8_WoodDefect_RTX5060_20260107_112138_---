#!/usr/bin/env python3
"""
LabelMe 标注转 YOLO 格式（多类别版本）
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
from collections import Counter

sys.path.append(str(Path(__file__).parent.parent))


# 类别定义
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

CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def polygon_to_bbox(polygon: List[List[float]]) -> Tuple[float, float, float, float]:
    """多边形转矩形框"""
    if len(polygon) < 3:
        return None
    
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    
    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)
    
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    width = x_max - x_min
    height = y_max - y_min
    
    return (x_center, y_center, width, height)


def normalize_bbox(bbox: Tuple[float, float, float, float], 
                   img_width: int, img_height: int) -> Tuple[float, float, float, float]:
    """归一化边界框坐标"""
    x_center, y_center, width, height = bbox
    return (
        x_center / img_width,
        y_center / img_height,
        width / img_width,
        height / img_height
    )


def load_filename_mappings(mappings_file: Path) -> Dict[str, Tuple[str, str]]:
    """加载文件名映射"""
    with open(mappings_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    mappings = {}
    for split in ['train', 'val', 'test']:
        for new_name, orig_path in data.get(split, {}).items():
            orig_name = Path(orig_path).name
            mappings[orig_name] = (new_name, split)
    
    return mappings


def update_data_yaml(yolo_dir: Path):
    """更新 data.yaml 配置文件"""
    yaml_content = f"""# 纤维板缺陷检测数据集配置（多类别）
path: {yolo_dir.relative_to(Path.cwd())}
train: images/train
val: images/val
test: images/test

# 8类缺陷
names: {CLASS_NAMES}
nc: {len(CLASS_NAMES)}
"""
    yaml_path = yolo_dir / 'data.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"✅ 更新配置文件: {yaml_path}")


def convert_annotations(annotation_dir: Path, yolo_dir: Path, mappings_file: Path):
    """转换标注"""
    
    print("="*80)
    print("LabelMe 标注转 YOLO 格式（多类别）")
    print("="*80)
    
    print(f"\n📋 类别列表:")
    for i, name in enumerate(CLASS_NAMES, 1):
        print(f"  {i}. {name}")
    
    print("\n[1/5] 加载文件名映射...")
    mappings = load_filename_mappings(mappings_file)
    print(f"✅ 加载 {len(mappings)} 个文件名映射")
    
    print("\n[2/5] 收集标注文件...")
    json_files = list(annotation_dir.rglob("*.json"))
    print(f"✅ 找到 {len(json_files)} 个标注文件")
    
    print("\n[3/5] 开始转换...")
    
    converted = 0
    skipped = 0
    no_mapping = 0
    unknown_class = 0
    class_stats = Counter()
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            img_name = data.get('imagePath', '')
            if not img_name:
                img_name = json_file.stem + '.jpg'
            
            if img_name not in mappings:
                no_mapping += 1
                continue
            
            new_name, split = mappings[img_name]
            img_width = data.get('imageWidth', 0)
            img_height = data.get('imageHeight', 0)
            
            if img_width == 0 or img_height == 0:
                skipped += 1
                continue
            
            yolo_labels = []
            for shape in data.get('shapes', []):
                label = shape.get('label', '')
                if label not in CLASS_TO_ID:
                    unknown_class += 1
                    continue
                
                class_id = CLASS_TO_ID[label]
                shape_type = shape.get('shape_type', '')
                
                if shape_type == 'polygon':
                    points = shape.get('points', [])
                    if len(points) >= 3:
                        bbox = polygon_to_bbox(points)
                        if bbox:
                            norm_bbox = normalize_bbox(bbox, img_width, img_height)
                            yolo_labels.append((class_id, *norm_bbox))
                            class_stats[label] += 1
                elif shape_type == 'rectangle' or shape_type == 'box':
                    points = shape.get('points', [])
                    if len(points) >= 2:
                        x1, y1 = points[0]
                        x2, y2 = points[1]
                        x_center = (x1 + x2) / 2
                        y_center = (y1 + y2) / 2
                        width = abs(x2 - x1)
                        height = abs(y2 - y1)
                        norm_bbox = normalize_bbox((x_center, y_center, width, height), img_width, img_height)
                        yolo_labels.append((class_id, *norm_bbox))
                        class_stats[label] += 1
            
            if yolo_labels:
                label_dir = yolo_dir / 'labels' / split
                label_file = label_dir / (Path(new_name).stem + '.txt')
                
                with open(label_file, 'w') as f:
                    for lbl in yolo_labels:
                        f.write(f"{lbl[0]} {lbl[1]:.6f} {lbl[2]:.6f} {lbl[3]:.6f} {lbl[4]:.6f}\n")
                
                converted += 1
                if converted % 100 == 0:
                    print(f"  已转换: {converted} 个文件")
        
        except Exception as e:
            print(f"⚠️  处理 {json_file.name} 时出错: {e}")
            skipped += 1
    
    print("\n[4/5] 更新配置文件...")
    update_data_yaml(yolo_dir)
    
    print("\n[5/5] 转换完成！")
    print("="*80)
    print(f"✅ 成功转换: {converted} 个文件")
    print(f"⚠️  跳过: {skipped} 个文件")
    print(f"❌ 无映射: {no_mapping} 个文件")
    if unknown_class > 0:
        print(f"❓ 未知类别: {unknown_class} 个")
    
    print(f"\n📊 类别统计:")
    print("-"*80)
    for name in CLASS_NAMES:
        count = class_stats.get(name, 0)
        print(f"  {name:10s}: {count:4d} 个")
    print("-"*80)
    print(f"  总计: {sum(class_stats.values())} 个目标")
    print("="*80)


def visualize_samples(yolo_dir: Path, num_samples: int = 10):
    """可视化转换结果"""
    import random
    
    output_dir = Path(__file__).parent.parent / 'runs' / 'multi_class_conversion'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    colors = [
        (0, 255, 0),    # 绿色
        (0, 0, 255),    # 红色
        (255, 0, 0),    # 蓝色
        (0, 255, 255),  # 黄色
        (255, 0, 255),  # 紫色
        (255, 255, 0),  # 青色
        (128, 0, 128),  # 洋红
        (0, 128, 128)   # 橄榄色
    ]
    
    samples = []
    for split in ['train', 'val', 'test']:
        label_dir = yolo_dir / 'labels' / split
        img_dir = yolo_dir / 'images' / split
        
        for label_file in label_dir.glob('*.txt'):
            if label_file.stat().st_size > 0:
                for ext in ['.jpg', '.jpeg', '.png']:
                    img_file = img_dir / (label_file.stem + ext)
                    if img_file.exists():
                        samples.append((img_file, label_file, split))
                        break
    
    if len(samples) == 0:
        print("没有找到带标注的图片")
        return
    
    samples = random.sample(samples, min(num_samples, len(samples)))
    
    for i, (img_file, label_file, split) in enumerate(samples, 1):
        img = cv2.imread(str(img_file))
        h, w = img.shape[:2]
        
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = int((xc - bw/2) * w)
                y1 = int((yc - bh/2) * h)
                x2 = int((xc + bw/2) * w)
                y2 = int((yc + bh/2) * h)
                
                color = colors[class_id % len(colors)]
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
                
                label_text = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id)
                cv2.putText(img, label_text, (int(x1), int(y1)-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        out_file = output_dir / f"{split}_{i:02d}.jpg"
        cv2.imwrite(str(out_file), img)
        print(f"保存: {out_file}")
    
    print(f"\n✅ 可视化完成！保存在: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="LabelMe 标注转 YOLO 格式（多类别）")
    parser.add_argument('--annotation_dir', type=str, 
                        default='datasets/标注',
                        help='标注目录路径')
    parser.add_argument('--yolo_dir', type=str, 
                        default='datasets/fiberboard_defects_yolo',
                        help='YOLO数据集目录')
    parser.add_argument('--mappings', type=str, 
                        default='datasets/fiberboard_defects_yolo/filename_mappings.json',
                        help='文件名映射文件')
    parser.add_argument('--visualize', action='store_true', 
                        help='转换后可视化检查')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='可视化样本数量')
    
    args = parser.parse_args()
    
    project_root = Path(__file__).parent.parent
    annotation_dir = project_root / args.annotation_dir
    yolo_dir = project_root / args.yolo_dir
    mappings_file = project_root / args.mappings
    
    if not annotation_dir.exists():
        print(f"错误: 标注目录不存在 {annotation_dir}")
        return
    
    if not yolo_dir.exists():
        print(f"错误: YOLO数据集目录不存在 {yolo_dir}")
        return
    
    if not mappings_file.exists():
        print(f"错误: 映射文件不存在 {mappings_file}")
        return
    
    convert_annotations(annotation_dir, yolo_dir, mappings_file)
    
    if args.visualize:
        visualize_samples(yolo_dir, args.num_samples)


if __name__ == "__main__":
    main()
