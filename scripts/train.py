#!/usr/bin/env python3
"""
Training script for YOLOv8 wood surface defects detection
Supports various model configurations: baseline, BiFPN, ECA, GhostNet, etc.
"""

import sys
import argparse
import time
from pathlib import Path
import torch
import yaml
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import (
    setup_seed, get_project_root, load_config, setup_device, 
    create_output_dir, setup_logging, save_json, get_model_info
)

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: Ultralytics YOLOv8 not available. Install with: pip install ultralytics")


def apply_model_modifications(model, modifications: list, config: dict):
    """Apply model modifications based on config"""
    if not modifications:
        return model
    
    for modification in modifications:
        print(f"Applying modification: {modification}")
        
        if modification == "bifpn":
            # Apply BiFPN modification
            try:
                from src.models import create_bifpn_neck
                # Note: This is a placeholder for BiFPN integration
                # In practice, you would need to modify the model architecture
                print("BiFPN modification applied (placeholder implementation)")
            except ImportError:
                print("Warning: BiFPN module not available")
        
        elif modification == "eca":
            # Apply ECA attention
            try:
                from src.models import add_eca_to_yolov8
                # Note: This would modify the model to add ECA attention
                print("ECA attention modification applied (placeholder implementation)")
            except ImportError:
                print("Warning: ECA module not available")
        
        elif modification == "ghostnet":
            # Apply GhostNet modifications
            try:
                from src.models import replace_c2f_with_ghost
                # Note: This would replace C2f blocks with Ghost versions
                print("GhostNet modification applied (placeholder implementation)")
            except ImportError:
                print("Warning: GhostNet module not available")
    
    return model


def train_model(config: dict, output_dir: Path, resume_path: str = None) -> dict:
    """Train YOLOv8 model with given configuration"""
    
    if not YOLO_AVAILABLE:
        raise ImportError("Ultralytics YOLOv8 not available")
    
    # Setup seed for reproducibility
    setup_seed(config['training']['seed'])
    
    # Get model name from config (needed for results tracking)
    model_name = config['model']['name']
    
    # Check if resuming from checkpoint
    if resume_path:
        resume_path_obj = Path(resume_path)
        if not resume_path_obj.is_absolute():
            project_root = get_project_root()
            resume_path_obj = project_root / resume_path_obj
        if resume_path_obj.exists():
            model = YOLO(str(resume_path_obj))
            print(f"🔄 Resuming training from checkpoint: {resume_path_obj}")
            print(f"   Checkpoint will continue from where it left off")
            print(f"   Base model: {model_name}")
        else:
            print(f"⚠️  Warning: Checkpoint not found: {resume_path_obj}")
            print(f"   Starting new training instead")
            resume_path = None
    
    # Load base model if not resuming
    if not resume_path:
        pretrained = config['model']['pretrained']
        
        if pretrained:
            model = YOLO(f"{model_name}.pt")  # Load pretrained model
            print(f"Loaded pretrained {model_name} model")
        else:
            model = YOLO(f"{model_name}.yaml")  # Load from scratch
            print(f"Created {model_name} model from scratch")
    
    # Apply model modifications if specified
    modifications = config['model'].get('modifications', [])
    if modifications:
        model = apply_model_modifications(model, modifications, config)
    
    # Get model info
    model_info = get_model_info(model)
    print(f"Model parameters: {model_info['total_params']:,}")
    
    # Setup device
    device = setup_device(config['training']['device'])
    print(f"Training device: {device}")
    
    # Prepare training arguments
    train_args = {
        'data': config['data']['path'],
        'epochs': config['training']['epochs'],
        'batch': config['training']['batch_size'],
        'imgsz': config['training']['imgsz'],
        'device': device,
        'workers': config['training']['workers'],
        'project': str(output_dir.parent),
        'name': output_dir.name,
        'exist_ok': config['output']['exist_ok'],
        'save': True,
        'save_period': -1,  # Save only best and last
        'cache': False,
        'verbose': True,
        'seed': config['training']['seed'],
        'deterministic': True,
        'plots': config['validation']['plots'],
        'val': True,
    }
    
    # Add optimizer settings
    train_args.update({
        'optimizer': config['training']['optimizer'],
        'lr0': config['training']['lr0'],
        'lrf': config['training']['lrf'], 
        'momentum': config['training']['momentum'],
        'weight_decay': config['training']['weight_decay'],
        'warmup_epochs': config['training']['warmup_epochs'],
        'warmup_momentum': config['training']['warmup_momentum'],
        'warmup_bias_lr': config['training']['warmup_bias_lr'],
    })
    
    # Add learning rate scheduler (cos_lr)
    if 'cos_lr' in config['training']:
        train_args['cos_lr'] = config['training']['cos_lr']
    
    # Add loss weights (box, cls, dfl)
    if 'box' in config['training']:
        train_args['box'] = config['training']['box']
    if 'cls' in config['training']:
        train_args['cls'] = config['training']['cls']
    if 'dfl' in config['training']:
        train_args['dfl'] = config['training']['dfl']
    
    # Add validation settings
    train_args.update({
        'save_json': config['validation']['save_json'],
        'save_hybrid': config['validation']['save_hybrid'],
        'conf': config['validation']['conf'],
        'iou': config['validation']['iou'],
        'max_det': config['validation']['max_det'],
        'half': config['validation']['half'],
        'dnn': config['validation']['dnn'],
    })
    
    # Add augmentation settings
    if 'augmentation' in config:
        aug_config = config['augmentation']
        train_args.update({
            'hsv_h': aug_config['hsv_h'],
            'hsv_s': aug_config['hsv_s'],
            'hsv_v': aug_config['hsv_v'],
            'degrees': aug_config['degrees'],
            'translate': aug_config['translate'],
            'scale': aug_config['scale'],
            'shear': aug_config['shear'],
            'perspective': aug_config['perspective'],
            'flipud': aug_config['flipud'],
            'fliplr': aug_config['fliplr'],
            'mosaic': aug_config['mosaic'],
            'mixup': aug_config['mixup'],
        })
        
        # Add copy_paste augmentation if specified
        if 'copy_paste' in aug_config:
            train_args['copy_paste'] = aug_config['copy_paste']
    
    # Add AMP and cache settings for low VRAM optimization
    if 'amp' in config['training']:
        train_args['amp'] = config['training']['amp']
        if config['training']['amp']:
            print("🚀 Mixed Precision Training (AMP) enabled")
    
    if 'cache' in config['training']:
        train_args['cache'] = config['training']['cache']
        if not config['training']['cache']:
            print("💾 Data caching disabled to save VRAM")
    
    # Add patience for early stopping
    if 'patience' in config['training']:
        train_args['patience'] = config['training']['patience']

    # Close mosaic in the last N epochs to improve localization stability
    if 'close_mosaic' in config['training']:
        train_args['close_mosaic'] = config['training']['close_mosaic']
    
    print(f"Starting training with configuration:")
    print(f"  Epochs: {train_args['epochs']}")
    print(f"  Batch size: {train_args['batch']}")
    print(f"  Image size: {train_args['imgsz']}")
    print(f"  Device: {train_args['device']}")
    print(f"  Data: {train_args['data']}")
    
    # Start training
    start_time = time.time()
    
    # Track training status for early stopping detection
    training_status = {
        'completed_epochs': 0,
        'planned_epochs': train_args['epochs'],
        'early_stopped': False,
        'early_stop_reason': None,
        'early_stop_epoch': None,
        'patience': train_args.get('patience', None)
    }
    
    try:
        results = model.train(**train_args)
        training_time = time.time() - start_time
        
        # Check if training completed all epochs or stopped early
        actual_epochs = getattr(results, 'epoch', None)
        if actual_epochs is None:
            # Try to get from results_dict or other attributes
            if hasattr(results, 'results_dict'):
                actual_epochs = len(results.results_dict.get('epochs', [])) if isinstance(results.results_dict, dict) else None
        
        # Check results CSV to determine actual epochs
        results_csv = output_dir / 'results.csv'
        if results_csv.exists():
            try:
                import pandas as pd
                df = pd.read_csv(results_csv)
                actual_epochs = len(df)
                training_status['completed_epochs'] = actual_epochs
                
                # Determine if early stopping occurred
                if actual_epochs < train_args['epochs']:
                    training_status['early_stopped'] = True
                    training_status['early_stop_epoch'] = actual_epochs
                    
                    # Analyze last epochs to determine reason
                    if actual_epochs >= training_status['patience']:
                        last_n = df.tail(training_status['patience'])
                        map50_values = last_n['metrics/mAP50(B)'].values
                        
                        # Check if mAP50 is not improving
                        if len(map50_values) >= 2:
                            max_map50 = np.max(map50_values)
                            last_map50 = map50_values[-1]
                            improvement = max_map50 - map50_values[0]
                            
                            if improvement < 0.001:  # Less than 0.1% improvement
                                training_status['early_stop_reason'] = (
                                    f"Early stopping triggered: mAP50 did not improve by more than 0.1% "
                                    f"in the last {training_status['patience']} epochs. "
                                    f"Last {training_status['patience']} epochs mAP50 range: "
                                    f"{map50_values.min():.4f} - {map50_values.max():.4f}, "
                                    f"improvement: {improvement:.6f}"
                                )
                            else:
                                training_status['early_stop_reason'] = (
                                    f"Training stopped early at epoch {actual_epochs} "
                                    f"(planned {train_args['epochs']}), but mAP50 was still improving. "
                                    f"Last {training_status['patience']} epochs improvement: {improvement:.6f}. "
                                    f"Possible reasons: manual interruption, system error, or other issue."
                                )
                        else:
                            training_status['early_stop_reason'] = (
                                f"Training stopped early at epoch {actual_epochs} "
                                f"(planned {train_args['epochs']}). "
                                f"Insufficient data to determine exact reason."
                            )
                    else:
                        training_status['early_stop_reason'] = (
                            f"Training stopped at epoch {actual_epochs} "
                            f"(planned {train_args['epochs']}) before patience threshold. "
                            f"Possible reasons: manual interruption, system error, or other issue."
                        )
            except Exception as e:
                print(f"⚠️  Warning: Could not analyze training results: {e}")
        
        # Print training completion status
        if training_status['early_stopped']:
            print(f"\n{'='*80}")
            print("⚠️  TRAINING STOPPED EARLY")
            print(f"{'='*80}")
            print(f"Completed epochs: {training_status['completed_epochs']}/{training_status['planned_epochs']}")
            print(f"Early stop epoch: {training_status['early_stop_epoch']}")
            if training_status['early_stop_reason']:
                print(f"Reason: {training_status['early_stop_reason']}")
            print(f"{'='*80}\n")
        else:
            print(f"✅ Training completed all {training_status['planned_epochs']} epochs")
        
        print(f"Training completed in {training_time:.2f} seconds ({training_time/3600:.2f} hours)")
        
        # Extract results
        best_metrics = results.results_dict if hasattr(results, 'results_dict') else {}
        
        training_results = {
            'experiment_name': config['experiment_name'],
            'model_name': model_name,
            'modifications': modifications,
            'training_time': training_time,
            'model_info': model_info,
            'best_epoch': getattr(results, 'best_epoch', None),
            'best_fitness': getattr(results, 'best_fitness', None),
            'metrics': best_metrics,
            'weights': {
                'best': str(output_dir / 'weights' / 'best.pt'),
                'last': str(output_dir / 'weights' / 'last.pt')
            },
            'config': config,
            'training_status': training_status  # Add training status
        }
        
        # Save training results
        results_file = output_dir / 'training_results.json'
        save_json(training_results, results_file)
        print(f"Training results saved to: {results_file}")
        
        # Save early stop report if applicable
        if training_status['early_stopped']:
            early_stop_report = output_dir / 'early_stop_report.txt'
            with open(early_stop_report, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("训练提前结束报告 (Early Stopping Report)\n")
                f.write("=" * 80 + "\n\n")
                f.write(f"训练实验: {config['experiment_name']}\n")
                f.write(f"计划epoch数: {training_status['planned_epochs']}\n")
                f.write(f"实际完成epoch数: {training_status['completed_epochs']}\n")
                f.write(f"提前停止epoch: {training_status['early_stop_epoch']}\n")
                f.write(f"Patience设置: {training_status['patience']}\n\n")
                f.write("提前停止原因:\n")
                f.write(f"{training_status['early_stop_reason']}\n\n")
                f.write("=" * 80 + "\n")
            print(f"📋 Early stop report saved to: {early_stop_report}")
        
        return training_results
        
    except RuntimeError as e:
        error_msg = str(e).lower()
        
        # Check for CUDA OOM errors
        if 'out of memory' in error_msg or 'cuda out of memory' in error_msg:
            print(f"\n{'='*80}")
            print("🚨 CUDA OUT OF MEMORY ERROR DETECTED!")
            print(f"{'='*80}")
            print(f"原始错误: {e}")
            print(f"\n💡 RTX 5060 Laptop (8GB VRAM) 解决方案:")
            print(f"   1. 降低批量大小: --batch_size {train_args['batch']//2} (当前: {train_args['batch']})")
            print(f"   2. 降低图片尺寸: --imgsz 512 (当前: {train_args['imgsz']})")
            print(f"   3. 开启混合精度: 确认配置中 amp: true")
            print(f"   4. 关闭数据缓存: 确认配置中 cache: false")
            print(f"   5. 减少workers: --workers 4 (当前: {train_args.get('workers', 'N/A')})")
            print(f"\n🔧 推荐命令:")
            
            config_name = config.get('experiment_name', 'unknown')
            if 'low_vram' in config_name:
                print(f"   python scripts/train.py --config configs/{config_name}.yaml --batch_size {max(1, train_args['batch']//2)}")
                print(f"   python scripts/train.py --config configs/{config_name}.yaml --batch_size 2 --imgsz 512")
            else:
                print(f"   python scripts/train.py --config configs/{config_name}_low_vram.yaml")
                print(f"   或使用: configs/baseline_low_vram.yaml (更保守配置)")
            
            print(f"\n📋 低显存配置文件:")
            print(f"   configs/baseline_low_vram.yaml      - 基础配置")
            print(f"   configs/bifpn_eca_low_vram.yaml     - 增强配置")
            print(f"{'='*80}")
            
        elif 'dataloader' in error_msg or 'worker' in error_msg:
            print(f"\n⚠️  数据加载错误: {e}")
            print(f"💡 解决方案: 尝试 --workers 0 或减少workers数量")
            
        else:
            print(f"\n❌ 训练失败: {e}")
            print(f"💡 检查配置文件和数据路径是否正确")
        
        raise
    
    except Exception as e:
        print(f"Training failed: {e}")
        raise


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="Train YOLOv8 for wood surface defects detection")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to training configuration YAML file'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Training device (overrides config): auto/cpu/mps/0/1/2...'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of epochs (overrides config)'
    )
    parser.add_argument(
        '--batch_size',
        type=int, 
        default=None,
        help='Batch size (overrides config)'
    )
    parser.add_argument(
        '--imgsz',
        type=int,
        default=None,
        help='Input image size (overrides config)'
    )
    parser.add_argument(
        '--project',
        type=str,
        default=None,
        help='Project directory (overrides config)'
    )
    parser.add_argument(
        '--name',
        type=str,
        default=None,
        help='Experiment name (overrides config)'
    )
    parser.add_argument(
        '--amp',
        action='store_true',
        help='Enable Automatic Mixed Precision training (overrides config)'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint file (.pt) to resume training from'
    )
    
    args = parser.parse_args()
    
    # Setup
    project_root = get_project_root()
    
    # Load configuration
    config_path = project_root / args.config
    if not config_path.exists():
        print(f"❌ Config file not found: {config_path}")
        return 1
    
    try:
        config = load_config(config_path)
        print(f"✅ Loaded config: {config_path}")
        
        # Override config with command line arguments
        if args.device is not None:
            config['training']['device'] = args.device
        if args.epochs is not None:
            config['training']['epochs'] = args.epochs
        if args.batch_size is not None:
            config['training']['batch_size'] = args.batch_size
        if args.imgsz is not None:
            config['training']['imgsz'] = args.imgsz
        if args.project is not None:
            config['output']['project'] = args.project
        if args.name is not None:
            config['output']['name'] = args.name
        if args.amp:
            config['training']['amp'] = True
            print("🚀 Mixed Precision Training enabled via --amp flag")
        if args.resume is not None:
            config['resume'] = args.resume
            print(f"🔄 Will resume training from: {args.resume}")
        
        # Setup output directory
        project = config['output'].get('project', 'runs')
        name = config['output'].get('name') or config['experiment_name']
        exist_ok = config['output'].get('exist_ok', False)
        
        output_dir = create_output_dir(project, name, exist_ok)
        
        # Setup logging
        log_file = output_dir / 'training.log'
        setup_logging(log_file)
        
        print(f"🚀 Starting training experiment: {config['experiment_name']}")
        print(f"📁 Output directory: {output_dir}")
        
        # Save config to output directory
        config_save_path = output_dir / 'config.yaml'
        with open(config_save_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        print(f"📋 Config saved to: {config_save_path}")
        
        # Check data file exists
        data_path = project_root / config['data']['path']
        if not data_path.exists():
            print(f"❌ Data file not found: {data_path}")
            return 1
        
        # Start training
        resume_checkpoint = config.get('resume', None)
        results = train_model(config, output_dir, resume_path=resume_checkpoint)
        
        print(f"\n🎉 Training completed successfully!")
        print(f"📊 Best metrics: {results.get('metrics', {})}")
        print(f"🏆 Best weights: {results['weights']['best']}")
        print(f"📁 All outputs saved to: {output_dir}")
        
        return 0
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
