import os
import sys
import torch
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True

def setup_logging():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = 'training_logs'
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f'training_{timestamp}.log')
    return log_file

log_file = setup_logging()

def log(message):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log_message = f"[{timestamp}] {message}"
    print(log_message)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(log_message + '\n')

log("=" * 80)
log("开始训练 - 纤维板缺陷检测")
log("=" * 80)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
log(f"当前运行设备: {device}")
if device.type == 'cuda':
    log(f"显卡型号: {torch.cuda.get_device_name(0)}")
    log(f"显卡显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    log(f"CUDA是否可用: {torch.cuda.is_available()}")
    torch.cuda.empty_cache()
elif torch.backends.mps.is_available():
    device = torch.device('mps')
    log(f"检测到 Apple Silicon，使用 MPS 加速")

from ultralytics import YOLO

project_name = 'wood_defect_train'
experiment_name = 'exp'

checkpoint_path = os.path.join(project_name, experiment_name, 'weights', 'last.pt')

is_resume = False

if os.path.exists(checkpoint_path):
    log(f"发现之前的训练 checkpoint: {checkpoint_path}")
    log("将从上次中断的地方继续训练...")
    model = YOLO(checkpoint_path)
    is_resume = True
else:
    log("没有找到之前的训练记录，将从头开始训练...")
    log("使用 YOLOv8n 预训练模型")
    model = YOLO('yolov8n.pt')

model = model.to(device)

model_device = next(model.parameters()).device
log(f"模型实际运行设备: {model_device}")

if device.type == 'cuda':
    assert model_device.type == 'cuda', "模型未绑定到GPU！"

log("=" * 80)
log("训练配置:")
log(f"  - 数据集: datasets/fiberboard_defects_yolo/data.yaml")
log(f"  - 总轮数: 100")
log(f"  - Batch size: 4")
log(f"  - Image size: 640")
log(f"  - 日志文件: {log_file}")
log(f"  - Checkpoint: {checkpoint_path}")
log(f"  - 续训模式: {is_resume}")
log("=" * 80)

try:
    if device.type == 'cuda':
        train_device = 0
    else:
        train_device = device
    
    model.train(
        data='datasets/fiberboard_defects_yolo/data.yaml',
        epochs=100,
        batch=4,
        device=train_device,
        half=False,
        workers=4,
        imgsz=640,
        project=project_name,
        name=experiment_name,
        exist_ok=True,
        resume=is_resume
    )
    
    log("=" * 80)
    log("🎉 训练完成！")
    log(f"最佳模型保存在: {os.path.join(project_name, experiment_name, 'weights', 'best.pt')}")
    log(f"训练日志保存在: {log_file}")
    log("=" * 80)
    
except KeyboardInterrupt:
    log("=" * 80)
    log("⚠️  训练被手动中断")
    log(f"Checkpoint 已自动保存到: {checkpoint_path}")
    log(f"下次运行 'python3 train.py' 将自动继续训练")
    log(f"训练日志保存在: {log_file}")
    log("=" * 80)
    sys.exit(0)
except Exception as e:
    log("=" * 80)
    log(f"❌ 训练出错: {str(e)}")
    log(f"训练日志保存在: {log_file}")
    log("=" * 80)
    raise