# 纤维板缺陷检测 - 详细训练计划

## 📋 目录
1. [准备工作](#1-准备工作)
2. [环境检查](#2-环境检查)
3. [开始训练](#3-开始训练)
4. [监控训练](#4-监控训练)
5. [评估结果](#5-评估结果)
6. [下一步](#6-下一步)

---

## 1️⃣ 准备工作

### 1.1 确认项目结构
```
项目根目录/
├── train.py                          # 训练入口
├── README.md
├── RTX5060_TRAINING_GUIDE.md
├── requirements.txt
│
├── configs/
│   └── baseline_low_vram.yaml        # 配置文件（确保存在）
│
├── datasets/
│   └── fiberboard_defects_yolo/     # 数据集
│       ├── data.yaml
│       ├── images/{train,val,test}/
│       └── labels/{train,val,test}/
│
├── scripts/
│   ├── prepare_dataset.py
│   ├── convert_labelme_multi_class.py
│   ├── offline_augmentation.py
│   └── simple_stats.py
│
└── src/                              # 模型改进模块（可选）
    └── models/
```

### 1.2 恢复配置文件（如需要）
如果 `configs/baseline_low_vram.yaml` 被删除了，手动创建：
```yaml
# YOLOv8 Baseline Configuration - Low VRAM Optimized for RTX 5060 Laptop
experiment_name: "baseline_low_vram"
description: "YOLOv8 baseline model optimized for 8GB VRAM laptop GPU"

model:
  name: "yolov8n"
  pretrained: true
  modifications: []

data:
  path: "datasets/fiberboard_defects_yolo/data.yaml"

training:
  epochs: 100
  batch_size: 4        # 从4开始，避免OOM
  imgsz: 640
  device: "auto"
  workers: 4
  seed: 42
  amp: true
  cache: false
  optimizer: "AdamW"
  lr0: 0.001
  lrf: 0.01
  momentum: 0.937
  weight_decay: 0.0005
  warmup_epochs: 3
  patience: 10

validation:
  save_json: true
  save_hybrid: false
  conf: 0.25
  iou: 0.7
  max_det: 300
  half: false
  dnn: false
  plots: true

output:
  project: "runs"
  name: null
  exist_ok: false
  save_dir: null

augmentation:
  hsv_h: 0.015
  hsv_s: 0.7
  hsv_v: 0.4
  degrees: 0.0
  translate: 0.1
  scale: 0.5
  shear: 0.0
  perspective: 0.0
  flipud: 0.0
  fliplr: 0.5
  mosaic: 1.0
  mixup: 0.0

low_vram:
  fallback_batch_sizes: [4, 2]
  fallback_imgsz: [512]
  recommended_workers: [4, 6, 8]
  memory_fraction: 0.8
```

### 1.3 清理项目（如需要）
```bash
# 删除旧日志
rm *.log *_error.log

# 删除旧文档
rm 训练收敛分析.md 训练分析和改进说明.md 调优建议.md 参数优化效果对比分析.md 30epoch训练结果分析.md PROJECT_INFO.md PROJECT_VALIDATION_REPORT.md

# 删除IDE配置
rm -rf .idea/

# 删除原始图片（已整理）
rm -rf datasets/1/ datasets/2/ datasets/3/ datasets/4/ datasets/5/

# 备份原始标注
mv datasets/标注/ datasets/标注_backup/
```

---

## 2️⃣ 环境检查

### 2.1 检查Python环境
```bash
# 检查Python版本
python3 --version
# 预期：Python 3.8+

# 检查是否在虚拟环境中
which python3
# 预期：.../venv/bin/python3
```

### 2.2 检查依赖
```bash
# 安装依赖（如需要）
pip install -r requirements.txt

# 检查PyTorch
python3 -c "import torch; print('PyTorch:', torch.__version__)"
# 预期：PyTorch: 1.12.0+

# 检查CUDA（Windows）
python3 -c "import torch; print('CUDA可用:', torch.cuda.is_available())"
# 预期：CUDA可用: True

# 检查显卡
python3 -c "import torch; print('显卡:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
# 预期：显卡: NVIDIA GeForce RTX 5060 Laptop GPU
```

### 2.3 检查数据集
```bash
# 检查数据集统计
python3 scripts/simple_stats.py

# 预期输出：
# ================================================================================
# 纤维板缺陷数据集统计（多类别）
# ================================================================================
# 
# 📊 总体统计:
#   总图片数: 2947
#   总标注数: 2947
#   有标注图片: 2945
#   总目标数: 6209
# ...
```

---

## 3️⃣ 开始训练

### 3.1 方式一：使用根目录 train.py（推荐）
```bash
# 开始训练
python3 train.py

# 预期输出开头：
# ✅ 当前运行设备: cuda:0
# ✅ 显卡型号: NVIDIA GeForce RTX 5060 Laptop GPU
# ✅ 显卡显存: 8.00 GB
# ✅ CUDA是否可用: True
# ...
# YOLOv8n summary (fused): 268 layers, 3151904 parameters, 0 gradients, 8.7 GFLOPs
# ...
# Image sizes 640 train, 640 val
# Using 4 dataloader workers
# Logging results to runs/detect/train
# Starting training for 100 epochs...
```

### 3.2 方式二：使用 scripts/train.py
```bash
python3 scripts/train.py --config configs/baseline_low_vram.yaml
```

### 3.3 如果遇到OOM（显存不足）
修改 `train.py` 或配置文件，降低 batch_size：
```python
# 在 train.py 中修改
batch=2  # 从4改为2
```

或者降低图片尺寸：
```python
imgsz=512  # 从640改为512
```

---

## 4️⃣ 监控训练

### 4.1 训练过程输出
训练时会实时显示：
```
      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      1/100      3.2G      1.234      2.345      1.456        128        640: 100%|██████████| 554/554 [02:30<00:00,  3.68it/s]
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100%|██████████| 157/157 [00:15<00:00, 10.21it/s]
                   all        628       1400      0.123      0.234      0.156      0.067
```

**关注指标：**
- `box_loss`：边界框损失（下降）
- `cls_loss`：分类损失（下降）
- `mAP50`：IoU=0.5时的mAP（上升）
- `mAP50-95`：平均mAP（上升）

### 4.2 查看训练结果
训练过程中，结果会保存在：
```
runs/detect/train/
├── weights/
│   ├── best.pt          # 最佳模型权重
│   └── last.pt          # 最新checkpoint
├── results.csv          # 训练指标CSV
├── results.png          # 训练曲线图
├── confusion_matrix.png # 混淆矩阵
├── labels.jpg           # 标签统计
└── ...
```

### 4.3 实时查看训练曲线
```bash
# 等待训练几个epoch后，查看结果图
open runs/detect/train/results.png
```

---

## 5️⃣ 评估结果

### 5.1 训练完成后的预期指标
训练100个epoch后，预期结果：
```
Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
  all        107        141      0.654      0.523      0.587      0.345
 透裂         107          7      0.456      0.286      0.312      0.156
板面破损      107          8      0.523      0.500      0.489      0.278
  杂质        107          4      0.489      0.500      0.412      0.201
板面凹坑      107         11      0.587      0.636      0.578      0.324
  划痕        107          3      0.312      0.333      0.234      0.109
纤维素聚集     107         31      0.723      0.677      0.701      0.423
  油污        107         15      0.689      0.600      0.654      0.389
深色斑点      107         62      0.756      0.694      0.723      0.456
```

**预期性能（参考）：**
- mAP50: 0.5-0.7
- mAP50-95: 0.3-0.5
- 各类别性能差异较大（深色斑点最好，划痕可能较差）

### 5.2 查看最佳模型
```bash
# 查看模型大小
ls -lh runs/detect/train/weights/best.pt
# 预期：~6MB（YOLOv8n）

# 使用最佳模型推理示例
python3 -c "
from ultralytics import YOLO
model = YOLO('runs/detect/train/weights/best.pt')
results = model.predict('datasets/fiberboard_defects_yolo/images/test/train_000001.jpg', save=True)
"
```

---

## 6️⃣ 下一步

### 6.1 如果效果满意
- 模型已保存在 `runs/detect/train/weights/best.pt`
- 可以用于推理或部署

### 6.2 如果需要改进
1. **尝试改进模型**
   ```bash
   # 使用 BiFPN
   # 修改配置文件，或使用 scripts/train.py
   python3 scripts/train.py --config configs/bifpn_eca_low_vram.yaml
   ```

2. **调整超参数**
   - 学习率：`lr0: 0.001` → 尝试 0.0005 或 0.002
   - Batch size：如果显存足够，尝试 8
   - Image size：尝试 512 或 1024

3. **处理类别不平衡**
   - 深色斑点占48.8%，划痕只有1.8%
   - 可以考虑过采样少数类，或使用类别权重

4. **更多数据**
   - 继续收集和标注数据
   - 特别是"划痕"和"透裂"等少数类

---

## 📊 完整训练时间预估

| 配置 | Epochs | Batch | 每张图 | 总时间预估 |
|------|--------|-------|--------|------------|
| RTX 5060 | 100 | 4 | ~0.2s | ~5-7小时 |

---

## ⚠️ 常见问题

### Q1: 遇到 CUDA out of memory
**A**: 降低 batch_size 或 imgsz
```python
# 在 train.py 中
batch=2
imgsz=512
```

### Q2: 训练很慢
**A**: 检查 workers 数量
```python
workers=4  # 根据CPU核心数调整
```

### Q3: mAP 很低
**A**: 
- 检查标注质量
- 增加训练 epoch
- 调整学习率
- 检查类别平衡

---

**准备好了吗？开始训练！** 🚀
