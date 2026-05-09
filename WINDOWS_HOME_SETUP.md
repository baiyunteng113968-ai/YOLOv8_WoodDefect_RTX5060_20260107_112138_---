# Windows 回家后操作指南

这份文档用于你回家后在 Windows 电脑上继续训练当前项目。

## 1. 准备内容

你需要两部分东西：

- 代码：通过 GitHub 拉下来
- 数据集：单独从当前电脑拷过去

当前 Git 仓库里不包含大图片和标签数据，所以数据集不能只靠 `git clone` 获取。

## 2. Windows 上拉代码

先打开 `PowerShell` 或 `CMD`，进入你想放项目的目录，然后执行：

```bash
git clone https://github.com/baiyunteng113968-ai/YOLOv8_WoodDefect_RTX5060_20260107_112138_---.git
cd YOLOv8_WoodDefect_RTX5060_20260107_112138_---
```

## 3. 从当前电脑拷数据集

你需要把下面这个目录整体拷到 Windows：

```text
datasets/fiberboard_defects_yolo_v2_aug/
```

最简单做法：

- 用 U 盘 / 移动硬盘拷贝
- 或者用网盘上传后在 Windows 下载

拷到 Windows 后，放到项目里的 `datasets/` 目录下，最终结构要像这样：

```text
YOLOv8_WoodDefect_RTX5060_20260107_112138_---/
├── configs/
├── scripts/
├── src/
├── datasets/
│   └── fiberboard_defects_yolo_v2_aug/
│       ├── data.yaml
│       ├── LABELING_GUIDE.md
│       ├── second_batch_manifest.json
│       ├── second_batch_summary.json
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       └── labels/
│           ├── train/
│           ├── val/
│           └── test/
```

## 4. 创建 Python 环境

推荐使用 Python 3.10。

在项目根目录执行：

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果你需要单独安装带 CUDA 的 PyTorch，可以先执行：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

然后再执行：

```bash
pip install -r requirements.txt
```

## 5. 检查 CUDA

执行下面两条命令确认显卡可用：

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA')"
```

如果输出里有 `True`，说明 CUDA 可以正常训练。

## 6. 开始训练

当前推荐直接使用这个配置：

```text
configs/yolov8s_rtx5060_v2_aug.yaml
```

训练命令：

```bash
python scripts\train.py --config configs\yolov8s_rtx5060_v2_aug.yaml --device 0
```

## 7. 如果显存不够

按下面顺序逐步降低：

### 方案 1：先降 batch

```bash
python scripts\train.py --config configs\yolov8s_rtx5060_v2_aug.yaml --device 0 --batch_size 2
```

### 方案 2：再降图片尺寸

```bash
python scripts\train.py --config configs\yolov8s_rtx5060_v2_aug.yaml --device 0 --batch_size 2 --imgsz 768
```

### 方案 3：更保守设置

```bash
python scripts\train.py --config configs\yolov8s_rtx5060_v2_aug.yaml --device 0 --batch_size 1 --imgsz 640
```

## 8. 训练完成后看什么

训练结果一般会出现在：

```text
runs/
```

重点看这些文件：

- `results.csv`
- `confusion_matrix.png`
- `BoxPR_curve.png`
- `weights/best.pt`

## 9. 训练后怎么找我继续分析

你训练完成后，把下面这些内容发我即可：

- `runs/.../results.csv`
- `runs/.../confusion_matrix.png`
- `runs/.../BoxPR_curve.png`
- 如果有报错，也把终端报错一起发我

我可以继续帮你判断：

- 指标有没有提升
- 是数据增强有效还是模型升级有效
- 下一步该继续调模型还是补数据

## 10. 最短执行版

如果你回家后只想按最短步骤跑起来，就按下面做：

```bash
git clone https://github.com/baiyunteng113968-ai/YOLOv8_WoodDefect_RTX5060_20260107_112138_---.git
cd YOLOv8_WoodDefect_RTX5060_20260107_112138_---
python -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

然后把 `datasets/fiberboard_defects_yolo_v2_aug/` 整个拷进项目的 `datasets/` 目录，再执行：

```bash
python scripts\train.py --config configs\yolov8s_rtx5060_v2_aug.yaml --device 0
```

