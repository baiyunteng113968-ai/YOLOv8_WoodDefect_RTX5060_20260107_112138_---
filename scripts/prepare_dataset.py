#!/usr/bin/env python3
"""
纤维板缺陷数据集准备脚本
功能：
1. 统计原始图片
2. 创建YOLO标准目录结构
3. 数据集自动划分
4. 标注辅助工具
"""

import os
import sys
import shutil
import random
from pathlib import Path
from typing import List, Tuple
import json

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))


def collect_raw_images(datasets_dir: Path) -> List[Path]:
    """收集所有原始图片"""
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_files.extend(datasets_dir.rglob(ext))
    return sorted(image_files)


def create_yolo_structure(base_dir: Path) -> dict:
    """创建YOLO标准目录结构"""
    yolo_dir = base_dir / "fiberboard_defects_yolo"
    
    # 目录结构
    dirs = {
        'images_train': yolo_dir / 'images' / 'train',
        'images_val': yolo_dir / 'images' / 'val',
        'images_test': yolo_dir / 'images' / 'test',
        'labels_train': yolo_dir / 'labels' / 'train',
        'labels_val': yolo_dir / 'labels' / 'val',
        'labels_test': yolo_dir / 'labels' / 'test',
    }
    
    # 创建目录
    for dir_path in dirs.values():
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✅ 创建目录: {dir_path}")
    
    return {
        'root': yolo_dir,
        'dirs': dirs
    }


def split_dataset(image_files: List[Path], 
                  train_ratio: float = 0.7, 
                  val_ratio: float = 0.2,
                  test_ratio: float = 0.1,
                  seed: int = 42) -> Tuple[List, List, List]:
    """随机划分数据集"""
    random.seed(seed)
    shuffled = image_files.copy()
    random.shuffle(shuffled)
    
    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_files = shuffled[:train_end]
    val_files = shuffled[train_end:val_end]
    test_files = shuffled[val_end:]
    
    return train_files, val_files, test_files


def copy_images_to_split(files: List[Path], target_dir: Path, prefix: str = "") -> List[Tuple[Path, str]]:
    """复制图片到目标目录，返回(新路径, 原文件名)映射"""
    mappings = []
    for i, src_file in enumerate(files, 1):
        # 生成新文件名
        ext = src_file.suffix
        new_name = f"{prefix}{i:06d}{ext}"
        dst_file = target_dir / new_name
        
        shutil.copy2(src_file, dst_file)
        mappings.append((dst_file, str(src_file)))
        
        if i % 100 == 0:
            print(f"  已复制 {i}/{len(files)} 张图片")
    
    return mappings


def create_data_yaml(yolo_dir: Path, class_names: List[str] = None):
    """创建 data.yaml 配置文件"""
    if class_names is None:
        class_names = ['defect']  # 单类别：只检测缺陷
    
    content = f"""# 纤维板缺陷检测数据集配置
path: {yolo_dir.relative_to(Path.cwd())}
train: images/train
val: images/val
test: images/test

# 类别
names: {class_names}
nc: {len(class_names)}
"""
    
    yaml_path = yolo_dir / 'data.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✅ 创建配置文件: {yaml_path}")
    return yaml_path


def create_empty_labels(label_dir: Path, image_files: List[Path]):
    """创建空的标注文件（用于标注前准备）"""
    for img_file in image_files:
        label_file = label_dir / f"{img_file.stem}.txt"
        if not label_file.exists():
            label_file.touch()


def generate_labeling_guide(yolo_dir: Path):
    """生成标注指南文档"""
    guide = """# 纤维板缺陷标注指南

## 标注工具推荐
- LabelImg: https://github.com/HumanSignal/labelImg
- CVAT: https://github.com/opencv/cvat
- LabelStudio: https://labelstud.io/

## 标注格式
使用 YOLO 格式：
```
class_id x_center y_center width height
```

说明：
- class_id: 0 (只有一类 defect)
- x_center, y_center: 边界框中心点（归一化到 0-1）
- width, height: 边界框宽高（归一化到 0-1）

## 标注要求
1. **矩形框标注**：使用矩形框（bounding box）
2. **边界准确**：框选要紧贴缺陷边缘
3. **完整性**：确保所有缺陷都被标注
4. **一致性**：同类缺陷标注标准保持一致

## 多边形转矩形框
如果团队使用多边形标注，使用 convert_polygon_to_rect.py 脚本自动转换。

## 标注流程
1. 打开标注工具
2. 导入 images/train/ 目录下的图片
3. 设置标注格式为 YOLO
4. 标注保存到 labels/train/ 目录（文件名与图片同名）
5. 同样处理 val 和 test 集

## 数据增强（训练时自动应用）
- 随机翻转（概率 0.5）
- 旋转（±15°）
- 亮度调整（±20%）
- Mosaic 增强
"""
    
    guide_path = yolo_dir / 'LABELING_GUIDE.md'
    with open(guide_path, 'w', encoding='utf-8') as f:
        f.write(guide)
    
    print(f"✅ 创建标注指南: {guide_path}")


def main():
    project_root = Path(__file__).parent.parent
    datasets_dir = project_root / 'datasets'
    
    print("="*80)
    print("纤维板缺陷数据集准备工具")
    print("="*80)
    
    # 1. 收集并统计原始图片
    print("\n[1/6] 收集原始图片...")
    image_files = collect_raw_images(datasets_dir)
    print(f"✅ 找到 {len(image_files)} 张图片")
    
    if len(image_files) == 0:
        print("❌ 未找到图片文件！")
        return
    
    # 显示一些样本
    print(f"\n前5张图片:")
    for f in image_files[:5]:
        print(f"  - {f}")
    
    # 2. 创建YOLO目录结构
    print("\n[2/6] 创建YOLO标准目录结构...")
    yolo_struct = create_yolo_structure(datasets_dir)
    yolo_dir = yolo_struct['root']
    dirs = yolo_struct['dirs']
    
    # 3. 划分数据集
    print("\n[3/6] 划分数据集 (70% train, 20% val, 10% test)...")
    train_files, val_files, test_files = split_dataset(image_files)
    print(f"  Train: {len(train_files)} 张")
    print(f"  Val:   {len(val_files)} 张")
    print(f"  Test:  {len(test_files)} 张")
    
    # 4. 复制图片到对应目录
    print("\n[4/6] 复制图片到各数据集...")
    print("  复制 Train 集...")
    train_mappings = copy_images_to_split(train_files, dirs['images_train'], 'train_')
    print("  复制 Val 集...")
    val_mappings = copy_images_to_split(val_files, dirs['images_val'], 'val_')
    print("  复制 Test 集...")
    test_mappings = copy_images_to_split(test_files, dirs['images_test'], 'test_')
    
    # 保存文件名映射
    mappings = {
        'train': {str(dst.name): str(src) for dst, src in train_mappings},
        'val': {str(dst.name): str(src) for dst, src in val_mappings},
        'test': {str(dst.name): str(src) for dst, src in test_mappings},
    }
    mappings_file = yolo_dir / 'filename_mappings.json'
    with open(mappings_file, 'w', encoding='utf-8') as f:
        json.dump(mappings, f, indent=2, ensure_ascii=False)
    print(f"✅ 保存文件名映射: {mappings_file}")
    
    # 5. 创建空标注文件和配置
    print("\n[5/6] 创建配置文件和空标注...")
    create_data_yaml(yolo_dir, class_names=['defect'])
    create_empty_labels(dirs['labels_train'], [p for p, _ in train_mappings])
    create_empty_labels(dirs['labels_val'], [p for p, _ in val_mappings])
    create_empty_labels(dirs['labels_test'], [p for p, _ in test_mappings])
    
    # 6. 生成标注指南
    print("\n[6/6] 生成标注指南...")
    generate_labeling_guide(yolo_dir)
    
    # 总结
    print("\n" + "="*80)
    print("✅ 数据集准备完成！")
    print("="*80)
    print(f"\n数据集目录: {yolo_dir}")
    print(f"\n下一步操作:")
    print(f"  1. 参考 {yolo_dir}/LABELING_GUIDE.md 进行标注")
    print(f"  2. 如果是多边形标注，使用: python scripts/convert_polygon_to_rect.py")
    print(f"  3. 标注完成后运行: python scripts/dataset_stats.py --data {yolo_dir}/data.yaml")
    print(f"  4. 然后开始训练: python scripts/train.py --config configs/baseline_low_vram.yaml")
    print(f"\n目录结构:")
    print(f"  {yolo_dir.name}/")
    print(f"  ├── data.yaml")
    print(f"  ├── LABELING_GUIDE.md")
    print(f"  ├── filename_mappings.json")
    print(f"  ├── images/")
    print(f"  │   ├── train/  ({len(train_files)} 张)")
    print(f"  │   ├── val/    ({len(val_files)} 张)")
    print(f"  │   └── test/   ({len(test_files)} 张)")
    print(f"  └── labels/")
    print(f"      ├── train/  (等待标注)")
    print(f"      ├── val/    (等待标注)")
    print(f"      └── test/   (等待标注)")


if __name__ == "__main__":
    main()
