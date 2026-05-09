# 纤维板数据集准备指南

## 📋 快速开始

### 第一步：数据集整理

运行数据集，创建标准YOLO结构

```bash
cd /Users/bytedance/Desktop/YOLOv8_WoodDefect_RTX5060_20260107_112138_副本
python scripts/prepare_dataset.py
```

这个脚本会：
- 收集所有 `datasets/` 下的图片
- 创建 `datasets/fiberboard_defects_yolo/` 目录结构
- 按 70%/20%/10% 划分 train/val/test
- 生成 `data.yaml` 配置文件

---

### 第二步：接收团队标注并转换

等团队完成多边形标注后，根据标注格式选择对应的转换脚本：

#### 格式 1：LabelMe 格式 (JSON)
```bash
python scripts/convert_polygon_to_rect.py \
  --yolo_dir datasets/fiberboard_defects_yolo \
  --format labelme \
  --input path/to/labelme/jsons \
  --visualize
```

#### 格式 2：COCO 格式
```bash
python scripts/convert_polygon_to_rect.py \
  --yolo_dir datasets/fiberboard_defects_yolo \
  --format coco \
  --input annotations.json \
  --visualize
```

#### 格式 3：VOC 格式 (XML)
```bash
python scripts/convert_polygon_to_rect.py \
  --yolo_dir datasets/fiberboard_defects_yolo \
  --format voc \
  --input path/to/voc/xmls \
  --visualize
```

---

### 第三步：检查转换结果

转换后，查看生成的可视化图片：
```
runs/conversion_check/
├── conversion_train_01.jpg
├── conversion_train_02.jpg
...
```

---

### 第四步：数据集统计分析

```bash
python scripts/dataset_stats.py --data datasets/fiberboard_defects_yolo/data.yaml
```

---

### 第五步：开始训练

标注完成后，开始训练：
```bash
python scripts/train.py --config configs/baseline_low_vram.yaml
```

---

## 📁 目录结构

```
datasets/
├── fiberboard_defects_yolo/          # 整理后的数据集
│   ├── data.yaml                    # 数据集配置
│   ├── LABELING_GUIDE.md           # 标注指南
│   ├── filename_mappings.json       # 文件名映射（新名→原名）
│   ├── images/
│   │   ├── train/                  # 训练集图片 (70%)
│   │   ├── val/                    # 验证集图片 (20%)
│   │   └── test/                   # 测试集图片 (10%)
│   └── labels/
│       ├── train/                  # 训练集标注
│       ├── val/                    # 验证集标注
│       └── test/                   # 测试集标注
├── 1/                              # 原始图片文件夹
├── 2/
├── 5/
└── ...
```

---

## 🔧 数据增强配置

训练时会自动应用以下数据增强：

| 增强方式 | 参数 |
|---------|------|
| 随机翻转 | 概率 0.5 |
| 旋转 | ±15° |
| 亮度调整 | ±20% |
| Mosaic 增强 | 启用 |

这些在 YOLOv8 训练时会自动完成，无需手动处理。

---

## 📝 注意事项

1. **标注质量**：确保团队标注的多边形紧贴缺陷边缘
2. **文件命名**：转换脚本会自动匹配图片与原始图片对应
3. **可视化检查**：转换后务必检查 `runs/conversion_check/` 中的图片
4. **数据集统计**：运行 `dataset_stats.py` 查看数据集分布

---

## ❓ 遇到问题？

- 找不到图片：检查 `filename_mappings.json` 的映射关系
- 转换失败：确认输入格式正确（labelme/coco/voc）
- 标注位置不对：检查团队标注的坐标是否是像素坐标还是归一化坐标
