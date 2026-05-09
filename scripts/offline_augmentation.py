#!/usr/bin/env python3
"""
离线数据增强脚本
在训练前扩充数据集，生成增强后的图片和标注。
"""

import argparse
import os
import random
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml


def random_flip(img: np.ndarray, labels: List[Tuple]) -> Tuple[np.ndarray, List[Tuple]]:
    """随机翻转（水平/垂直）"""
    new_labels = []
    
    flip_type = random.choice(['none', 'horizontal', 'vertical'])
    
    if flip_type == 'horizontal':
        img = cv2.flip(img, 1)
        for lbl in labels:
            class_id, xc, yc, bw, bh = lbl
            new_xc = 1.0 - xc
            new_labels.append((class_id, new_xc, yc, bw, bh))
    elif flip_type == 'vertical':
        img = cv2.flip(img, 0)
        for lbl in labels:
            class_id, xc, yc, bw, bh = lbl
            new_yc = 1.0 - yc
            new_labels.append((class_id, xc, new_yc, bw, bh))
    else:
        new_labels = labels.copy()
    
    return img, new_labels


def random_rotate(img: np.ndarray, labels: List[Tuple], max_degree: float = 15.0) -> Tuple[np.ndarray, List[Tuple]]:
    """随机旋转（±max_degree度）"""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    
    degree = random.uniform(-max_degree, max_degree)
    
    M = cv2.getRotationMatrix2D(center, degree, 1.0)
    img_rotated = cv2.warpAffine(img, M, (w, h))
    
    new_labels = []
    for lbl in labels:
        class_id, xc, yc, bw, bh = lbl
        
        # 转换到像素坐标
        xc_pix = xc * w
        yc_pix = yc * h
        bw_pix = bw * w
        bh_pix = bh * h
        
        # 计算矩形四个角
        x1 = xc_pix - bw_pix / 2
        y1 = yc_pix - bh_pix / 2
        x2 = xc_pix + bw_pix / 2
        y2 = yc_pix + bh_pix / 2
        
        points = np.array([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2]
        ], dtype=np.float32)
        
        # 旋转点
        points_rotated = cv2.transform(points.reshape(-1, 1, 2), M).reshape(-1, 2)
        
        # 计算新的边界框
        x1_new = np.min(points_rotated[:, 0])
        x2_new = np.max(points_rotated[:, 0])
        y1_new = np.min(points_rotated[:, 1])
        y2_new = np.max(points_rotated[:, 1])
        
        # 裁剪到图像边界内
        x1_new = max(0, x1_new)
        x2_new = min(w, x2_new)
        y1_new = max(0, y1_new)
        y2_new = min(h, y2_new)
        
        # 只保留有意义的框
        if x2_new > x1_new and y2_new > y1_new:
            xc_new = (x1_new + x2_new) / 2 / w
            yc_new = (y1_new + y2_new) / 2 / h
            bw_new = (x2_new - x1_new) / w
            bh_new = (y2_new - y1_new) / h
            new_labels.append((class_id, xc_new, yc_new, bw_new, bh_new))
    
    return img_rotated, new_labels


def random_brightness(img: np.ndarray, max_factor: float = 0.2) -> np.ndarray:
    """随机亮度调整（±max_factor）"""
    factor = random.uniform(1.0 - max_factor, 1.0 + max_factor)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img_hsv[:, :, 2] = np.clip(img_hsv[:, :, 2] * factor, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR)


def mosaic_augmentation(images: List[np.ndarray], labels_list: List[List[Tuple]], img_size: int = 640) -> Tuple[np.ndarray, List[Tuple]]:
    """Mosaic 增强（4张图拼接）"""
    if len(images) < 4:
        return images[0], labels_list[0]
    
    # 随机选择4张图
    indices = random.sample(range(len(images)), 4)
    imgs = [images[i] for i in indices]
    lbls = [labels_list[i] for i in indices]
    
    h, w = img_size, img_size
    yc, xc = int(random.uniform(h*0.3, h*0.7)), int(random.uniform(w*0.3, w*0.7))
    
    result_img = np.zeros((h, w, 3), dtype=np.uint8)
    result_labels = []
    
    # 左上
    img = cv2.resize(imgs[0], (xc, yc))
    result_img[0:yc, 0:xc] = img
    for lbl in lbls[0]:
        class_id, x, y, bw, bh = lbl
        x_new = x * xc / w
        y_new = y * yc / h
        bw_new = bw * xc / w
        bh_new = bh * yc / h
        result_labels.append((class_id, x_new, y_new, bw_new, bh_new))
    
    # 右上
    img = cv2.resize(imgs[1], (w - xc, yc))
    result_img[0:yc, xc:w] = img
    for lbl in lbls[1]:
        class_id, x, y, bw, bh = lbl
        x_new = xc / w + x * (w - xc) / w
        y_new = y * yc / h
        bw_new = bw * (w - xc) / w
        bh_new = bh * yc / h
        result_labels.append((class_id, x_new, y_new, bw_new, bh_new))
    
    # 左下
    img = cv2.resize(imgs[2], (xc, h - yc))
    result_img[yc:h, 0:xc] = img
    for lbl in lbls[2]:
        class_id, x, y, bw, bh = lbl
        x_new = x * xc / w
        y_new = yc / h + y * (h - yc) / h
        bw_new = bw * xc / w
        bh_new = bh * (h - yc) / h
        result_labels.append((class_id, x_new, y_new, bw_new, bh_new))
    
    # 右下
    img = cv2.resize(imgs[3], (w - xc, h - yc))
    result_img[yc:h, xc:w] = img
    for lbl in lbls[3]:
        class_id, x, y, bw, bh = lbl
        x_new = xc / w + x * (w - xc) / w
        y_new = yc / h + y * (h - yc) / h
        bw_new = bw * (w - xc) / w
        bh_new = bh * (h - yc) / h
        result_labels.append((class_id, x_new, y_new, bw_new, bh_new))
    
    return result_img, result_labels


def load_image_and_labels(img_path: Path, label_path: Path) -> Tuple[np.ndarray, List[Tuple]]:
    """加载图片和标注"""
    img = cv2.imread(str(img_path))
    labels = []
    
    if label_path.exists():
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:5])
                    labels.append((class_id, xc, yc, bw, bh))
    
    return img, labels


def save_augmented_sample(
    img: np.ndarray, labels: List[Tuple], output_img_path: Path, output_label_path: Path
):
    """保存增强后的样本"""
    cv2.imwrite(str(output_img_path), img)
    
    with open(output_label_path, 'w') as f:
        for lbl in labels:
            f.write(f"{lbl[0]} {lbl[1]:.6f} {lbl[2]:.6f} {lbl[3]:.6f} {lbl[4]:.6f}\n")


def link_or_copy(src: Path, dst: Path):
    """优先硬链接，失败时回退复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def clone_dataset(source_dir: Path, output_dir: Path, dataset_path_value: str):
    """复制一个干净的数据集骨架到输出目录。"""
    if output_dir.exists():
        shutil.rmtree(output_dir)

    for split in ["train", "val", "test"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for section in ["images", "labels"]:
        for split in ["train", "val", "test"]:
            src_dir = source_dir / section / split
            if not src_dir.exists():
                continue
            for src_file in sorted(src_dir.iterdir()):
                if not src_file.is_file():
                    continue
                if src_file.name == ".DS_Store" or src_file.suffix == ".cache":
                    continue
                if src_file.suffix.lower() == ".npy":
                    continue
                if "_aug" in src_file.stem:
                    continue
                link_or_copy(src_file, output_dir / section / split / src_file.name)

    for extra_name in ["data.yaml", "LABELING_GUIDE.md", "second_batch_summary.json", "second_batch_manifest.json"]:
        extra_path = source_dir / extra_name
        if extra_path.exists():
            link_or_copy(extra_path, output_dir / extra_name)

    data_yaml = output_dir / "data.yaml"
    if data_yaml.exists():
        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        data["path"] = dataset_path_value
        data_yaml.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def collect_original_images(img_dir: Path) -> List[Path]:
    """只收集原始图片，不重复处理已经增强过的样本。"""
    candidates = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    return [p for p in candidates if "_aug" not in p.stem]


def augment_dataset(
    yolo_dir: Path,
    num_augments: int = 1,
    target_splits: Optional[List[str]] = None,
):
    """离线增强数据集。"""
    print("="*80)
    print("离线数据增强")
    print("="*80)

    if target_splits is None:
        target_splits = ["train"]

    for split in target_splits:
        print(f"\n处理 {split.upper()} 集...")

        img_dir = yolo_dir / 'images' / split
        label_dir = yolo_dir / 'labels' / split

        # 收集原始图片
        img_files = collect_original_images(img_dir)
        print(f"  原始样本数: {len(img_files)}")

        # 加载所有原始数据（用于 mosaic）
        all_images = []
        all_labels = []
        for img_file in img_files:
            label_file = label_dir / (img_file.stem + '.txt')
            img, labels = load_image_and_labels(img_file, label_file)
            if img is not None:
                all_images.append(img)
                all_labels.append(labels)
        
        # 生成增强样本
        augmented_count = 0
        for img_file in img_files:
            label_file = label_dir / (img_file.stem + '.txt')
            img, labels = load_image_and_labels(img_file, label_file)
            
            if img is None or len(labels) == 0:
                continue
            
            for aug_idx in range(num_augments):
                aug_img = img.copy()
                aug_labels = labels.copy()
                
                # 随机选择增强方式
                aug_methods = []
                
                # 1. 随机翻转
                if random.random() < 0.5:
                    aug_img, aug_labels = random_flip(aug_img, aug_labels)
                    aug_methods.append('flip')
                
                # 2. 随机旋转
                if random.random() < 0.5:
                    aug_img, aug_labels = random_rotate(aug_img, aug_labels, max_degree=15.0)
                    aug_methods.append('rotate')
                
                # 3. 亮度调整
                if random.random() < 0.5:
                    aug_img = random_brightness(aug_img, max_factor=0.2)
                    aug_methods.append('brightness')
                
                # 4. Mosaic（有30%概率）
                if random.random() < 0.3 and len(all_images) >= 4:
                    aug_img, aug_labels = mosaic_augmentation(all_images, all_labels, img_size=640)
                    aug_methods.append('mosaic')
                
                # 保存增强样本
                if aug_labels:
                    new_stem = f"{img_file.stem}_aug{aug_idx+1}"
                    new_img_path = img_dir / (new_stem + img_file.suffix)
                    new_label_path = label_dir / (new_stem + '.txt')
                    
                    save_augmented_sample(aug_img, aug_labels, new_img_path, new_label_path)
                    augmented_count += 1
        
        print(f"  生成增强样本: {augmented_count}")

    # 统计结果
    print("\n" + "="*80)
    print("增强完成！")
    print("="*80)

    for split in ['train', 'val', 'test']:
        img_dir = yolo_dir / 'images' / split
        img_count = len(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')))
        print(f"  {split.upper()}: {img_count} 张图片")


def main():
    parser = argparse.ArgumentParser(description="离线数据增强")
    parser.add_argument(
        '--yolo_dir',
        type=str,
        default='datasets/fiberboard_defects_yolo',
        help='源 YOLO 数据集目录'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='',
        help='输出数据集目录；不传则原地增强'
    )
    parser.add_argument(
        '--num_augments',
        type=int,
        default=1,
        help='每张图生成多少个增强样本'
    )
    parser.add_argument(
        '--splits',
        nargs='+',
        default=['train'],
        choices=['train', 'val', 'test'],
        help='要做离线增强的 split，默认只增强 train'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子'
    )

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    source_dir = Path(__file__).parent.parent / args.yolo_dir
    if not source_dir.exists():
        print(f"错误: 目录不存在 {source_dir}")
        return

    if args.output_dir:
        output_dir = Path(__file__).parent.parent / args.output_dir
        print(f"复制基础数据集到: {output_dir}")
        clone_dataset(source_dir, output_dir, args.output_dir)
        target_dir = output_dir
    else:
        target_dir = source_dir

    augment_dataset(
        target_dir,
        num_augments=args.num_augments,
        target_splits=args.splits,
    )


if __name__ == "__main__":
    main()
