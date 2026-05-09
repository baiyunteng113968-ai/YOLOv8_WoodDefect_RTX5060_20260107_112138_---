#!/usr/bin/env python3
"""
Evaluation script for YOLOv8 wood surface defects detection
Evaluates trained models and generates comprehensive metrics
"""

import sys
import argparse
import time
from pathlib import Path
import torch
import yaml
import pandas as pd
import json
from collections import defaultdict

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import (
    get_project_root, setup_device, setup_logging, save_json, load_json, get_model_info
)

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: Ultralytics YOLOv8 not available. Install with: pip install ultralytics")


def evaluate_model(model_path: Path, data_yaml: Path, device: str = "auto", 
                  save_json: bool = True, conf: float = 0.25, 
                  iou: float = 0.7, max_det: int = 300) -> dict:
    """Evaluate YOLOv8 model and return metrics"""
    
    if not YOLO_AVAILABLE:
        raise ImportError("Ultralytics YOLOv8 not available")
    
    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path))
    
    # Get model information
    model_info = get_model_info(model)
    
    # Setup device
    device = setup_device(device)
    print(f"Evaluation device: {device}")
    
    # Run validation
    print(f"Running validation on: {data_yaml}")
    start_time = time.time()
    
    results = model.val(
        data=str(data_yaml),
        device=device,
        save_json=save_json,
        conf=conf,
        iou=iou,
        max_det=max_det,
        plots=True,
        verbose=True
    )
    
    inference_time = time.time() - start_time
    
    # Extract metrics
    metrics = {
        'model_path': str(model_path),
        'data_yaml': str(data_yaml),
        'device': device,
        'evaluation_time': inference_time,
        'model_info': model_info,
        'validation_settings': {
            'conf_threshold': conf,
            'iou_threshold': iou,
            'max_detections': max_det
        }
    }
    
    # Extract key metrics from results
    if hasattr(results, 'box'):
        box_metrics = results.box
        
        # Overall metrics
        metrics['overall'] = {
            'mAP@0.5': float(box_metrics.map50) if hasattr(box_metrics, 'map50') else 0.0,
            'mAP@0.5:0.95': float(box_metrics.map) if hasattr(box_metrics, 'map') else 0.0,
            'precision': float(box_metrics.mp) if hasattr(box_metrics, 'mp') else 0.0,
            'recall': float(box_metrics.mr) if hasattr(box_metrics, 'mr') else 0.0,
            'f1_score': 0.0  # Will calculate below
        }
        
        # Calculate F1 score
        precision = metrics['overall']['precision']
        recall = metrics['overall']['recall']
        if precision + recall > 0:
            metrics['overall']['f1_score'] = 2 * (precision * recall) / (precision + recall)
        
        # Per-class metrics
        if hasattr(box_metrics, 'ap_class_index') and hasattr(box_metrics, 'ap'):
            class_indices = box_metrics.ap_class_index
            ap_scores = box_metrics.ap
            
            # Load class names from data yaml
            with open(data_yaml, 'r') as f:
                data_config = yaml.safe_load(f)
            class_names = data_config.get('names', [])
            
            metrics['per_class'] = {}
            
            if len(ap_scores.shape) > 1:  # Multi-IoU AP scores
                # mAP@0.5:0.95 (average over IoU thresholds)
                for i, class_idx in enumerate(class_indices):
                    if class_idx < len(class_names):
                        class_name = class_names[class_idx]
                        metrics['per_class'][class_name] = {
                            'class_id': int(class_idx),
                            'mAP@0.5:0.95': float(ap_scores[i].mean()),
                            'mAP@0.5': float(ap_scores[i, 0]) if ap_scores.shape[1] > 0 else 0.0
                        }
    
    # Speed metrics (approximate)
    if hasattr(results, 'speed'):
        speed_info = results.speed
        metrics['speed'] = {
            'preprocess_ms': float(speed_info.get('preprocess', 0)),
            'inference_ms': float(speed_info.get('inference', 0)),
            'postprocess_ms': float(speed_info.get('postprocess', 0)),
            'total_ms': float(speed_info.get('preprocess', 0) + speed_info.get('inference', 0) + speed_info.get('postprocess', 0))
        }
        
        # Calculate FPS (approximate)
        if metrics['speed']['total_ms'] > 0:
            metrics['speed']['fps'] = 1000.0 / metrics['speed']['total_ms']
        else:
            metrics['speed']['fps'] = 0.0
    else:
        # Fallback speed calculation
        if hasattr(results, 'seen') and results.seen > 0:
            fps = results.seen / inference_time
        else:
            fps = 0.0
        
        metrics['speed'] = {
            'fps': fps,
            'total_inference_time': inference_time
        }
    
    return metrics


def create_metrics_summary(metrics: dict) -> dict:
    """Create a summary of key metrics for comparison"""
    summary = {
        'experiment': Path(metrics['model_path']).parent.name,
        'model_path': metrics['model_path'],
        'mAP@0.5': metrics['overall']['mAP@0.5'],
        'mAP@0.5:0.95': metrics['overall']['mAP@0.5:0.95'],
        'precision': metrics['overall']['precision'],
        'recall': metrics['overall']['recall'],
        'f1_score': metrics['overall']['f1_score'],
        'fps': metrics['speed']['fps'],
        'total_params': metrics['model_info']['total_params'],
        'model_size_mb': metrics['model_info']['model_size_mb'],
        'evaluation_time': metrics['evaluation_time']
    }
    
    return summary


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 model")
    parser.add_argument(
        '--weights',
        type=str,
        required=True,
        help='Path to model weights (.pt file)'
    )
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to data.yaml file'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        help='Evaluation device: auto/cpu/mps/0/1/2...'
    )
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold for predictions'
    )
    parser.add_argument(
        '--iou',
        type=float,
        default=0.7,
        help='IoU threshold for NMS'
    )
    parser.add_argument(
        '--max_det',
        type=int,
        default=300,
        help='Maximum detections per image'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory for results (default: same as model directory)'
    )
    parser.add_argument(
        '--save_json',
        action='store_true',
        help='Save detailed results in COCO JSON format'
    )
    
    args = parser.parse_args()
    
    # Setup
    project_root = get_project_root()
    
    # Resolve paths
    weights_path = project_root / args.weights
    data_path = project_root / args.data
    
    if not weights_path.exists():
        print(f"❌ Model weights not found: {weights_path}")
        return 1
    
    if not data_path.exists():
        print(f"❌ Data YAML not found: {data_path}")
        return 1
    
    # Setup output directory
    if args.output:
        output_dir = project_root / args.output
    else:
        output_dir = weights_path.parent
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    log_file = output_dir / 'evaluation.log'
    setup_logging(log_file)
    
    try:
        print(f"🚀 Starting evaluation")
        print(f"📦 Model: {weights_path}")
        print(f"📊 Data: {data_path}")
        print(f"📁 Output: {output_dir}")
        
        # Run evaluation
        metrics = evaluate_model(
            weights_path, data_path, args.device,
            args.save_json, args.conf, args.iou, args.max_det
        )
        
        # Save detailed metrics
        metrics_file = output_dir / 'metrics.json'
        save_json(metrics, metrics_file)
        print(f"📊 Detailed metrics saved to: {metrics_file}")
        
        # Create and save summary
        summary = create_metrics_summary(metrics)
        summary_file = output_dir / 'metrics_summary.json'
        save_json(summary, summary_file)
        
        # Save summary as CSV for easy comparison
        csv_file = output_dir / 'metrics.csv'
        df = pd.DataFrame([summary])
        df.to_csv(csv_file, index=False)
        print(f"📊 Summary CSV saved to: {csv_file}")
        
        # Print results
        print(f"\n🎯 EVALUATION RESULTS")
        print(f"{'='*50}")
        print(f"mAP@0.5:      {metrics['overall']['mAP@0.5:0.95']:.4f}")
        print(f"mAP@0.5:      {metrics['overall']['mAP@0.5']:.4f}")
        print(f"Precision:    {metrics['overall']['precision']:.4f}")
        print(f"Recall:       {metrics['overall']['recall']:.4f}")
        print(f"F1 Score:     {metrics['overall']['f1_score']:.4f}")
        print(f"FPS:          {metrics['speed']['fps']:.2f}")
        print(f"Parameters:   {metrics['model_info']['total_params']:,}")
        print(f"Model Size:   {metrics['model_info']['model_size_mb']:.2f} MB")
        
        if 'per_class' in metrics:
            print(f"\n📋 PER-CLASS RESULTS")
            print(f"{'='*50}")
            for class_name, class_metrics in metrics['per_class'].items():
                print(f"{class_name:15s}: mAP@0.5:0.95={class_metrics['mAP@0.5:0.95']:.4f}, mAP@0.5={class_metrics['mAP@0.5']:.4f}")
        
        print(f"\n✅ Evaluation completed successfully!")
        return 0
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
