#!/usr/bin/env python3
"""
多边形标注转YOLO矩形框脚本
支持多种多边形标注格式转换
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))


def polygon_to_bbox(polygon: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    """
    多边形转矩形框（外接矩形）
    返回: (x_center, y_center, width, height) - 归一化坐标
    """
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
    """归一化边界框坐标到 [0, 1]"""
    x_center, y_center, width, height = bbox
    return (
        x_center / img_width,
        y_center / img_height,
        width / img_width,
        height / img_height
    )


class PolygonConverter:
    """多边形标注转换器基类"""
    
    def __init__(self, yolo_dir: Path):
        self.yolo_dir = yolo_dir
        self.class_id = 0  # 单类 defect
        
    def convert_from_labelme(self, labelme_dir: Path):
        """从 LabelMe 格式转换 (JSON格式)"""
        print(f"从 LabelMe 格式转换...")
        
        converted_count = 0
        for json_file in labelme_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                img_path = labelme_dir / data['imagePath']
                if not img_path.exists():
                    img_path = labelme_dir / Path(data['imagePath'].split('/')[-1])
                
                if not img_path.exists():
                    print(f"警告: 找不到图片 {data['imagePath']}")
                    continue
                
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                img_h, img_w = img.shape[:2]
                
                yolo_labels = []
                for shape in data.get('shapes', []):
                    if shape['shape_type'] == 'polygon':
                        polygon = shape['points']
                        bbox = polygon_to_bbox(polygon)
                        if bbox:
                            norm_bbox = normalize_bbox(bbox, img_w, img_h)
                            yolo_labels.append((self.class_id, *norm_bbox)
                
                if yolo_labels:
                    self._save_yolo_label(img_path.stem, yolo_labels)
                    converted_count += 1
                    
            except Exception as e:
                print(f"处理 {json_file.name} 时出错: {e}")
        
        print(f"✅ 转换完成: {converted_count} 个文件")
    
    def convert_from_coco(self, coco_json: Path):
        """从 COCO 格式转换"""
        print("从 COCO 格式转换...")
        
        with open(coco_json, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
        
        # 建立图片ID到文件名的映射
        img_id_to_name = {img['id']: img['file_name'] for img in coco_data['images']}
        img_id_to_size = {img['id']: (img['width'], img['height']) for img in coco_data['images']}
        
        # 按图片分组标注
        img_annotations = {}
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in img_annotations:
                img_annotations[img_id] = []
            img_annotations[img_id].append(ann)
        
        converted_count = 0
        for img_id, anns in img_annotations.items():
            img_name = img_id_to_name.get(img_id)
            img_w, img_h = img_id_to_size.get(img_id, (0, 0))
            
            if not img_name or img_w == 0:
                continue
            
            yolo_labels = []
            for ann in anns:
                if 'segmentation' in ann and len(ann['segmentation']) > 0:
                    for seg in ann['segmentation']:
                        polygon = [(seg[i], seg[i+1]) for i in range(0, len(seg), 2)]
                        bbox = polygon_to_bbox(polygon)
                        if bbox:
                            norm_bbox = normalize_bbox(bbox, img_w, img_h)
                            yolo_labels.append((self.class_id, *norm_bbox))
                elif 'bbox' in ann:
                    x, y, w, h = ann['bbox']
                    x_center = x + w/2
                    y_center = y + h/2
                    norm_bbox = normalize_bbox((x_center, y_center, w, h), img_w, img_h)
                    yolo_labels.append((self.class_id, *norm_bbox))
            
            if yolo_labels:
                self._save_yolo_label(Path(img_name).stem, yolo_labels)
                converted_count += 1
        
        print(f"✅ 转换完成: {converted_count} 个文件")
    
    def convert_from_voc(self, voc_dir: Path):
        """从 VOC XML 格式转换"""
        print("从 VOC 格式转换...")
        try:
            import xml.etree.ElementTree as ET
        except ImportError:
            print("需要 xml 模块")
            return
        
        converted_count = 0
        for xml_file in voc_dir.glob("*.xml"):
            try:
                tree = ET.parse(xml_file)
                root = tree.getroot()
                
                img_name = root.find('filename').text
                size = root.find('size')
                img_w = int(size.find('width').text)
                img_h = int(size.find('height').text)
                
                yolo_labels = []
                for obj in root.findall('object'):
                    bndbox = obj.find('bndbox')
                    xmin = float(bndbox.find('xmin').text)
                    ymin = float(bndbox.find('ymin').text)
                    xmax = float(bndbox.find('xmax').text)
                    ymax = float(bndbox.find('ymax').text)
                    
                    x_center = (xmin + xmax) / 2
                    y_center = (ymin + ymax) / 2
                    width = xmax - xmin
                    height = ymax - ymin
                    
                    norm_bbox = normalize_bbox((x_center, y_center, width, height), img_w, img_h)
                    yolo_labels.append((self.class_id, *norm_bbox))
                
                if yolo_labels:
                    self._save_yolo_label(Path(img_name).stem, yolo_labels)
                    converted_count += 1
                    
            except Exception as e:
                print(f"处理 {xml_file.name} 时出错: {e}")
        
        print(f"✅ 转换完成: {converted_count} 个文件")
    
    def _save_yolo_label(self, img_stem: str, labels: List[Tuple]):
        """保存 YOLO 格式标注"""
        
        for split in ['train', 'val', 'test']:
            label_dir = self.yolo_dir / 'labels' / split
            img_dir = self.yolo_dir / 'images' / split
            
            for ext in ['.jpg', '.jpeg', '.png']:
                if (img_dir / (img_stem + ext)).exists():
                    label_file = label_dir / (img_stem + '.txt')
                    with open(label_file, 'w') as f:
                        for lbl in labels:
                            f.write(f"{lbl[0]} {lbl[1]:.6f} {lbl[2]:.6f} {lbl[3]:.6f} {lbl[4]:.6f}\n")
                    return
        
        label_file = self.yolo_dir / 'labels' / 'train' / (img_stem + '.txt')
        with open(label_file, 'w') as f:
            for lbl in labels:
                f.write(f"{lbl[0]} {lbl[1]:.6f} {lbl[2]:.6f} {lbl[3]:.6f} {lbl[4]:.6f}\n")


def visualize_conversion(yolo_dir: Path, num_samples: int = 5):
    """可视化转换结果"""
    from pathlib import Path
    import random
    import cv2
    
    output_dir = yolo_dir.parent.parent / 'runs' / 'conversion_check'
    output_dir.mkdir(parents=True, exist_ok=True)
    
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
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = int((xc - bw/2) * w)
                y1 = int((yc - bh/2) * h)
                x2 = int((xc + bw/2) * w)
                y2 = int((yc + bh/2) * h)
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        
        out_file = output_dir / f"conversion_{split}_{i:02d}.jpg"
        cv2.imwrite(str(out_file), img)
        print(f"保存: {out_file}")
    
    print(f"\n✅ 可视化完成！保存在: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="多边形标注转YOLO矩形框")
    parser.add_argument('--yolo_dir', type=str, required=True, help='YOLO数据集目录 (fiberboard_defects_yolo)')
    parser.add_argument('--format', type=str, choices=['labelme', 'coco', 'voc'], 
                        help='输入标注格式')
    parser.add_argument('--input', type=str, help='输入目录或JSON文件')
    parser.add_argument('--visualize', action='store_true', help='转换后可视化检查')
    
    args = parser.parse_args()
    
    yolo_dir = Path(args.yolo_dir)
    if not yolo_dir.exists():
        print(f"错误: YOLO目录不存在 {yolo_dir}")
        return
    
    converter = PolygonConverter(yolo_dir)
    
    if args.format == 'labelme':
        converter.convert_from_labelme(Path(args.input))
    elif args.format == 'coco':
        converter.convert_from_coco(Path(args.input))
    elif args.format == 'voc':
        converter.convert_from_voc(Path(args.input))
    else:
        print("请指定 --format 参数 (labelme/coco/voc)")
        print("\n使用示例:")
        print("  python convert_polygon_to_rect.py --yolo_dir datasets/fiberboard_defects_yolo --format labelme --input path/to/labelme/jsons")
        print("  python convert_polygon_to_rect.py --yolo_dir datasets/fiberboard_defects_yolo --format coco --input annotations.json")
        print("  python convert_polygon_to_rect.py --yolo_dir datasets/fiberboard_defects_yolo --format voc --input path/to/voc/xmls")
    
    if args.visualize:
        visualize_conversion(yolo_dir)


if __name__ == "__main__":
    main()
