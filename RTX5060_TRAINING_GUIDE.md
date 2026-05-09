# RTX 5060 Laptop 训练优化指南

**目标硬件**: 蛟龙旷世X 笔记本 (i7-14650HX + RTX 5060 Laptop GPU 8GB VRAM)

## 🎯 快速开始

### 1. 推荐训练顺序
```bash
# 1. 先跑baseline验证环境
python scripts/train.py --config configs/baseline_low_vram.yaml --epochs 5

# 2. 如果成功，跑完整baseline
python scripts/train.py --config configs/baseline_low_vram.yaml --epochs 100

# 3. 再尝试增强模型
python scripts/train.py --config configs/bifpn_eca_low_vram.yaml --epochs 100
```

### 2. 显存不足时的降级策略
```bash
# 策略1: 降低批量大小
python scripts/train.py --config configs/baseline_low_vram.yaml --batch_size 4

# 策略2: 降低图片尺寸
python scripts/train.py --config configs/baseline_low_vram.yaml --batch_size 4 --imgsz 512

# 策略3: 最保守设置
python scripts/train.py --config configs/baseline_low_vram.yaml --batch_size 2 --imgsz 512 --amp
```

## 📊 配置文件对比

| 配置文件 | 批量大小 | 图片尺寸 | AMP | 缓存 | 适用场景 |
|---------|---------|---------|-----|------|---------|
| `baseline_low_vram.yaml` | 8→4→2 | 640→512 | ✅ | ❌ | 基础模型，推荐起点 |
| `bifpn_eca_low_vram.yaml` | 4→2→1 | 640→512→416 | ✅ | ❌ | 增强模型，更保守 |

## 🔧 关键优化参数

### 显存优化 (按重要性排序)
1. **AMP混合精度**: `amp: true` - **最重要，节省50%显存**
2. **批量大小**: `batch_size: 8→4→2` - 线性影响显存
3. **图片尺寸**: `imgsz: 640→512` - 显著影响显存
4. **数据缓存**: `cache: false` - 避免额外显存占用
5. **Workers数量**: `workers: 4-6` - 笔记本CPU优化

### 训练稳定性
- **Early Stopping**: `patience: 10-15` - 避免过拟合
- **Warmup**: `warmup_epochs: 3` - 稳定训练开始
- **学习率**: 保持默认，已优化

## ⚠️ 常见问题与解决方案

### CUDA Out of Memory
**症状**: `RuntimeError: CUDA out of memory`
**解决方案**:
1. 立即降低 `batch_size` 到一半
2. 如果仍然OOM，降低 `imgsz` 到512
3. 确认 `amp: true` 和 `cache: false`
4. 最后尝试 `workers: 2`

### 训练速度慢
**症状**: 每个epoch耗时过长
**解决方案**:
1. 检查 `workers` 设置 (推荐4-6)
2. 确认 `amp: true` (提升速度)
3. 避免 `workers` 过高 (笔记本CPU限制)

### 系统卡顿
**症状**: 整个系统响应慢
**解决方案**:
1. 降低 `workers` 到2-4
2. 关闭其他占用GPU的程序
3. 监控系统温度，必要时降频

## 📈 性能预期

### RTX 5060 Laptop 预期性能
- **Baseline (YOLOv8n)**: ~15-25 FPS推理
- **BiFPN+ECA**: ~10-18 FPS推理 (精度提升)
- **训练速度**: 每epoch约5-15分钟 (取决于配置)

### 显存使用预期
- **Baseline**: 4-6GB VRAM
- **BiFPN+ECA**: 6-8GB VRAM
- **安全余量**: 保留1-2GB给系统

## 🚀 批量实验运行

### 消融实验 (低显存版)
```bash
# 运行所有低显存配置
python scripts/ablation_run_all.py \
  --configs baseline_low_vram.yaml bifpn_eca_low_vram.yaml \
  --epochs 50 \
  --device 0

# 如果某个实验OOM，单独运行更保守参数
python scripts/train.py --config configs/baseline_low_vram.yaml --batch_size 4 --epochs 100
```

### 夜间长时间训练
```bash
# 设置较长的patience避免早停
python scripts/train.py \
  --config configs/baseline_low_vram.yaml \
  --epochs 200 \
  --batch_size 8 \
  > training_log.txt 2>&1 &
```

## 💡 高级优化技巧

### 1. 梯度累积模拟大批量
如果需要模拟更大的批量大小，可以修改配置：
```yaml
# 在low_vram配置中
low_vram:
  gradient_accumulation: 2  # 模拟batch_size翻倍效果
```

### 2. 动态批量大小
训练脚本会自动检测OOM并给出降级建议，按提示操作即可。

### 3. 温度监控
```bash
# Windows下监控GPU温度
nvidia-smi -l 1

# 如果温度过高(>85°C)，考虑降低batch_size
```

## 📋 检查清单

### 训练前检查
- [ ] 确认CUDA驱动版本 (推荐>=12.0)
- [ ] 关闭不必要的GPU占用程序
- [ ] 检查磁盘空间 (至少20GB可用)
- [ ] 确认数据集路径正确

### 配置文件检查
- [ ] `amp: true` (必须开启)
- [ ] `cache: false` (必须关闭)
- [ ] `batch_size <= 8` (起始值)
- [ ] `workers: 4-6` (笔记本优化)

### 训练过程监控
- [ ] GPU利用率 80-95% (nvidia-smi)
- [ ] GPU温度 <85°C
- [ ] 系统内存使用 <80%
- [ ] 训练loss正常下降

## 🎯 成功标准

### 基础验证
- [ ] Baseline模型能完成5个epoch无OOM
- [ ] 训练loss持续下降
- [ ] 验证mAP > 0.1 (基础检查)

### 完整实验
- [ ] 至少完成baseline和一个增强模型
- [ ] 生成完整的训练曲线
- [ ] 保存最佳权重文件
- [ ] 生成评估报告

---

**记住**: RTX 5060 Laptop是性能与功耗平衡的GPU，通过合理配置完全可以完成YOLOv8训练。遇到问题时优先调整batch_size和imgsz，这两个参数对显存影响最大。
