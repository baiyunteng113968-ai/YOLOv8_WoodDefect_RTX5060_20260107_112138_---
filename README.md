# YOLOv8 Wood Surface Defects Detection - Ablation Study Framework

A comprehensive, cross-platform framework for conducting ablation studies on YOLOv8 models for wood surface defects detection. This project implements various model improvements including BiFPN, ECA attention, GhostNet, and provides automated training, evaluation, and reporting capabilities.

## 🎯 Project Overview

This framework is designed for the research paper: **"Research on Multi-scale Visual Detection Method for Fiberboard Surface Based on Improved YOLOv8"**

**Experiment Pipeline:**
YOLOv8 Baseline → +BiFPN → +ECA → +RepLoss/CIoU → +GhostNet → (Optional) Pruning → Complete Ablation Study

## 📁 Project Structure

```
project_root/
├── datasets/
│   └── wood_surface_defects_yolo/           # YOLO format dataset
│       ├── data.yaml                        # Dataset configuration
│       ├── images/{train,val,test}/         # Images
│       └── labels/{train,val,test}/         # YOLO format labels
├── src/
│   ├── models/                              # Model enhancement modules
│   │   ├── bifpn.py                        # BiFPN implementation
│   │   ├── eca.py                          # ECA attention mechanism
│   │   └── ghostnet.py                     # GhostNet lightweight backbone
│   └── utils/                              # Common utilities
│       └── common.py                       # Cross-platform utilities
├── configs/                                # Experiment configurations
│   ├── baseline.yaml                       # Baseline YOLOv8
│   ├── bifpn.yaml                          # YOLOv8 + BiFPN
│   ├── bifpn_eca.yaml                      # YOLOv8 + BiFPN + ECA
│   └── ghostnet.yaml                       # YOLOv8 + GhostNet
├── scripts/                                # Executable scripts
│   ├── dataset_stats.py                    # Dataset analysis
│   ├── vis_samples.py                      # Sample visualization
│   ├── train.py                           # Training script
│   ├── eval.py                            # Evaluation script
│   └── ablation_run_all.py                # One-click ablation study
├── runs/                                   # Experiment outputs
│   ├── baseline/, bifpn/, etc.             # Individual experiments
│   ├── ablation/                           # Ablation study results
│   └── vis/                               # Dataset visualizations
└── requirements.txt                        # Dependencies
```

## 🚀 Quick Start

### 1. Environment Setup

#### For Mac (Apple Silicon M1/M2):
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify MPS acceleration
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

#### For Windows (CUDA GPU - RTX 5060 Laptop):
```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt

# Verify CUDA
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python -c "import torch; print('GPU Memory:', torch.cuda.get_device_properties(0).total_memory / 1024**3, 'GB')"
```

#### For CPU-only systems:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

### 2. Dataset Preparation

Ensure your dataset follows this structure:
```
datasets/wood_surface_defects_yolo/
├── data.yaml                    # Dataset config with relative paths
├── images/
│   ├── train/                   # Training images
│   ├── val/                     # Validation images  
│   └── test/                    # Test images
└── labels/
    ├── train/                   # Training labels (YOLO format)
    ├── val/                     # Validation labels
    └── test/                    # Test labels
```

**data.yaml** must use relative paths:
```yaml
path: datasets/wood_surface_defects_yolo  # Relative to project root
train: images/train
val: images/val
test: images/test
names: [Blue_Stain, resin, Live_Knot, Dead_Knot, Knot_missing, Marrow, Crack, knot_with_crack, Quartzity, overgrown]
nc: 10
```

### 3. Dataset Validation

```bash
# Analyze dataset statistics
python scripts/dataset_stats.py

# Visualize random samples (20 images with bounding boxes)
python scripts/vis_samples.py --num_samples 20

# Check outputs
ls runs/dataset_stats.json  # Dataset statistics
ls runs/vis/                # Sample visualizations
```

### 4. Run Experiments

#### Single Experiment:
```bash
# Train baseline model
python scripts/train.py --config configs/baseline.yaml

# Train with BiFPN enhancement
python scripts/train.py --config configs/bifpn.yaml

# Evaluate trained model
python scripts/eval.py --weights runs/baseline/weights/best.pt --data datasets/wood_surface_defects_yolo/data.yaml
```

#### One-Click Ablation Study:
```bash
# Run all experiments sequentially
python scripts/ablation_run_all.py

# Run with custom settings
python scripts/ablation_run_all.py --device mps --epochs 50 --batch_size 16

# Run specific configurations only
python scripts/ablation_run_all.py --configs baseline.yaml bifpn.yaml bifpn_eca.yaml
```

## 📊 Output Files

### After Dataset Analysis:
- `runs/dataset_stats.json`: Complete dataset statistics
- `runs/vis/`: Sample images with bounding boxes
- `runs/vis/class_legend.jpg`: Class color legend

### After Training:
- `runs/{experiment_name}/weights/best.pt`: Best model weights
- `runs/{experiment_name}/weights/last.pt`: Last checkpoint
- `runs/{experiment_name}/training_results.json`: Training metrics
- `runs/{experiment_name}/config.yaml`: Used configuration

### After Evaluation:
- `runs/{experiment_name}/metrics.json`: Detailed metrics
- `runs/{experiment_name}/metrics.csv`: Summary metrics
- Validation plots and confusion matrices

### After Ablation Study:
- `runs/ablation/ablation_results.json`: Complete results
- `runs/ablation/ablation_results.csv`: Comparison table
- `runs/ablation/ablation_results.md`: Markdown report

## 🔧 Configuration

### Device Settings:
- `device: "auto"` - Automatically detects best device (CUDA > MPS > CPU)
- `device: "mps"` - Apple Silicon GPU (Mac)
- `device: "0"` - First CUDA GPU (Windows/Linux)
- `device: "cpu"` - CPU-only training

### RTX 5060 Laptop 推荐训练参数

**针对8GB显存的笔记本GPU优化配置:**

```yaml
# 推荐配置 (configs/baseline_low_vram.yaml)
training:
  batch_size: 8          # 优先尝试8，OOM则降至4或2
  imgsz: 640            # 不够则降至512
  amp: true             # 开启混合精度训练节省显存
  cache: false          # 关闭缓存避免显存占用
  workers: 6            # 笔记本推荐4-8
  warmup_epochs: 3      # 减少warmup epoch
  patience: 10          # 早停耐心值
  
# 显存优化策略 (按优先级)
1. batch_size: 8 → 4 → 2
2. imgsz: 640 → 512  
3. amp: true (开启AMP)
4. cache: false (关闭数据缓存)
5. workers: 减少到4-6
```

**训练命令示例:**
```bash
# 低显存baseline训练
python scripts/train.py --config configs/baseline_low_vram.yaml

# 如遇OOM，使用更保守参数
python scripts/train.py --config configs/baseline_low_vram.yaml --batch_size 4 --imgsz 512
```

**显存不足解决方案:**
- **CUDA OOM**: 依次尝试 batch减半 → imgsz=512 → workers减少
- **系统内存不足**: 设置 `cache: false` 或 `cache: "ram"`
- **训练卡顿**: 调整 `workers` 为4-6（避免过高）

### Training Parameters:
```yaml
training:
  epochs: 100
  batch_size: 16
  imgsz: 640
  device: "auto"
  seed: 42
```

### Model Modifications:
```yaml
model:
  name: "yolov8n"
  modifications: ["bifpn", "eca"]  # Apply multiple enhancements
```

## 📈 Key Metrics

The framework tracks these metrics for comparison:
- **mAP@0.5**: Mean Average Precision at IoU=0.5
- **mAP@0.5:0.95**: Mean Average Precision averaged over IoU thresholds
- **Precision/Recall**: Detection precision and recall
- **F1-Score**: Harmonic mean of precision and recall
- **FPS**: Frames per second (inference speed)
- **Parameters**: Total model parameters
- **Model Size**: Model size in MB

## 🔬 Model Enhancements

### 1. BiFPN (Bidirectional Feature Pyramid Network)
- **File**: `src/models/bifpn.py`
- **Purpose**: Multi-scale feature fusion
- **Integration**: Replaces standard FPN in neck

### 2. ECA (Efficient Channel Attention)
- **File**: `src/models/eca.py` 
- **Purpose**: Lightweight channel attention
- **Integration**: Added to backbone bottleneck blocks

### 3. GhostNet
- **File**: `src/models/ghostnet.py`
- **Purpose**: Lightweight backbone for mobile deployment
- **Integration**: Replaces standard YOLOv8 backbone

## 🐛 Troubleshooting

### Common Issues:

1. **Import Error: "No module named 'ultralytics'"**
   ```bash
   pip install ultralytics
   ```

2. **CUDA Out of Memory**
   - Reduce batch_size in config
   - Use smaller model (yolov8n instead of yolov8s)

3. **MPS Not Available (Mac)**
   - Update to macOS 12.3+ and Python 3.8+
   - Use `device: "cpu"` if MPS unavailable

4. **Path Not Found Errors**
   - Ensure all paths in configs are relative to project root
   - Check data.yaml uses relative paths

5. **Empty Dataset Statistics**
   - Verify dataset structure matches expected format
   - Check image and label file extensions
   - Ensure YOLO format: `class_id x_center y_center width height`

### Platform-Specific Notes:

**Mac (Apple Silicon):**
- Use `device: "mps"` for GPU acceleration
- Batch size may need to be smaller due to unified memory
- Training is generally slower than dedicated GPUs

**Windows (RTX 5060 Laptop - 8GB VRAM):**
- Install CUDA-specific PyTorch version
- Use `device: "0"` for first GPU
- **显存优化**: 优先使用 `*_low_vram.yaml` 配置文件
- **批量大小**: 从batch=8开始，OOM则降至4或2
- **图片尺寸**: 640不够用则降至512
- **混合精度**: 务必开启 `amp: true` 节省显存
- **数据缓存**: 设置 `cache: false` 避免显存占用

**CPU-Only:**
- Expect significantly longer training times
- Reduce batch_size to avoid memory issues
- Consider using smaller models (yolov8n)

## 📝 Citation

If you use this framework in your research, please cite:

```bibtex
@article{your_paper_2024,
  title={Research on Multi-scale Visual Detection Method for Fiberboard Surface Based on Improved YOLOv8},
  author={Your Name},
  journal={Your Journal},
  year={2024}
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📞 Support

For issues and questions:
1. Check the troubleshooting section above
2. Search existing GitHub issues
3. Create a new issue with detailed description and logs

---

**Note**: This framework is designed for research purposes. For production deployment, additional optimizations and testing may be required.