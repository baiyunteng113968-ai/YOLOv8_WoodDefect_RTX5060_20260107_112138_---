#!/usr/bin/env python3
"""
Dataset statistics and validation script for Wood Surface Defects
"""

import sys
import argparse
from pathlib import Path
import cv2
import numpy as np
from collections import defaultdict, Counter
import yaml
import json

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import get_project_root, setup_logging, save_json


def validate_yolo_format(label_file: Path, img_shape: tuple = None) -> dict:
    """Validate YOLO format label file"""
    issues = []
    objects = []
    
    if not label_file.exists():
        return {'valid': False, 'issues': ['Label file not found'], 'objects': []}
    
    try:
        with open(label_file, 'r') as f:
            lines = f.readlines()
            
        for i, line in enumerate(lines, 1):
            line = line.strip()
            if not line:  # Skip empty lines
                continue
                
            parts = line.split()
            
            # Check format: class_id x_center y_center width height
            if len(parts) != 5:
                issues.append(f"Line {i}: Expected 5 values, got {len(parts)}")
                continue
                
            try:
                class_id = int(parts[0])
                x_center, y_center, width, height = map(float, parts[1:])
                
                # Validate class ID (should be >= 0)
                if class_id < 0:
                    issues.append(f"Line {i}: Invalid class ID {class_id}")
                
                # Validate coordinates (should be 0-1)
                coords = [x_center, y_center, width, height]
                if not all(0 <= coord <= 1 for coord in coords):
                    issues.append(f"Line {i}: Coordinates out of range [0,1]")
                
                # Check if bounding box is valid
                if width <= 0 or height <= 0:
                    issues.append(f"Line {i}: Invalid width or height")
                
                objects.append({
                    'class_id': class_id,
                    'x_center': x_center,
                    'y_center': y_center,
                    'width': width,
                    'height': height
                })
                
            except ValueError as e:
                issues.append(f"Line {i}: Invalid number format - {e}")
                
    except Exception as e:
        issues.append(f"Error reading file: {e}")
    
    return {
        'valid': len(issues) == 0,
        'issues': issues,
        'objects': objects
    }


def analyze_dataset(data_yaml_path: Path) -> dict:
    """Analyze complete dataset"""
    project_root = get_project_root()
    
    # Load data configuration
    with open(data_yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    dataset_path = project_root / data_config['path']
    class_names = data_config['names']
    num_classes = data_config['nc']
    
    print(f"Analyzing dataset at: {dataset_path}")
    print(f"Classes ({num_classes}): {class_names}")
    
    stats = {
        'dataset_path': str(dataset_path),
        'num_classes': num_classes,
        'class_names': class_names,
        'splits': {},
        'overall': {
            'total_images': 0,
            'total_objects': 0,
            'empty_annotations': 0,
            'class_distribution': defaultdict(int),
            'bbox_sizes': [],
            'image_sizes': [],
            'validation_issues': []
        }
    }
    
    # Analyze each split
    splits = ['train', 'val', 'test']
    
    for split in splits:
        if split not in data_config:
            continue
            
        print(f"\nAnalyzing {split} split...")
        
        images_dir = dataset_path / data_config[split]
        labels_dir = dataset_path / 'labels' / split
        
        split_stats = {
            'images_dir': str(images_dir),
            'labels_dir': str(labels_dir),
            'num_images': 0,
            'num_objects': 0,
            'empty_annotations': 0,
            'class_distribution': defaultdict(int),
            'bbox_sizes': [],
            'image_sizes': [],
            'validation_issues': []
        }
        
        # Get image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(images_dir.glob(ext))
        
        split_stats['num_images'] = len(image_files)
        
        # Analyze each image and its annotation
        for img_file in image_files:
            # Load image to get dimensions
            try:
                img = cv2.imread(str(img_file))
                if img is not None:
                    h, w = img.shape[:2]
                    split_stats['image_sizes'].append((w, h))
                    stats['overall']['image_sizes'].append((w, h))
                else:
                    split_stats['validation_issues'].append(f"Could not load image: {img_file.name}")
            except Exception as e:
                split_stats['validation_issues'].append(f"Error loading {img_file.name}: {e}")
                continue
            
            # Check corresponding label file
            label_file = labels_dir / f"{img_file.stem}.txt"
            
            if not label_file.exists():
                split_stats['validation_issues'].append(f"Missing label file: {label_file.name}")
                continue
            
            # Validate label format
            validation_result = validate_yolo_format(label_file, (w, h))
            
            if not validation_result['valid']:
                split_stats['validation_issues'].extend([
                    f"{label_file.name}: {issue}" for issue in validation_result['issues']
                ])
            
            objects = validation_result['objects']
            
            if len(objects) == 0:
                split_stats['empty_annotations'] += 1
                stats['overall']['empty_annotations'] += 1
            else:
                split_stats['num_objects'] += len(objects)
                stats['overall']['total_objects'] += len(objects)
                
                # Analyze objects
                for obj in objects:
                    class_id = obj['class_id']
                    
                    # Count class distribution
                    if class_id < len(class_names):
                        class_name = class_names[class_id]
                        split_stats['class_distribution'][class_name] += 1
                        stats['overall']['class_distribution'][class_name] += 1
                    
                    # Collect bbox sizes (in normalized coordinates)
                    bbox_size = (obj['width'], obj['height'])
                    split_stats['bbox_sizes'].append(bbox_size)
                    stats['overall']['bbox_sizes'].append(bbox_size)
        
        # Convert defaultdict to regular dict for JSON serialization
        split_stats['class_distribution'] = dict(split_stats['class_distribution'])
        stats['splits'][split] = split_stats
        stats['overall']['total_images'] += split_stats['num_images']
        
        # Print split summary
        print(f"  Images: {split_stats['num_images']}")
        print(f"  Objects: {split_stats['num_objects']}")
        print(f"  Empty annotations: {split_stats['empty_annotations']}")
        print(f"  Validation issues: {len(split_stats['validation_issues'])}")
        if split_stats['validation_issues']:
            print(f"    First 5 issues: {split_stats['validation_issues'][:5]}")
    
    # Convert overall defaultdict to dict
    stats['overall']['class_distribution'] = dict(stats['overall']['class_distribution'])
    
    # Calculate statistics
    if stats['overall']['bbox_sizes']:
        bbox_widths = [bbox[0] for bbox in stats['overall']['bbox_sizes']]
        bbox_heights = [bbox[1] for bbox in stats['overall']['bbox_sizes']]
        
        stats['overall']['bbox_stats'] = {
            'width': {
                'mean': np.mean(bbox_widths),
                'std': np.std(bbox_widths), 
                'min': np.min(bbox_widths),
                'max': np.max(bbox_widths)
            },
            'height': {
                'mean': np.mean(bbox_heights),
                'std': np.std(bbox_heights),
                'min': np.min(bbox_heights), 
                'max': np.max(bbox_heights)
            }
        }
    
    if stats['overall']['image_sizes']:
        img_widths = [size[0] for size in stats['overall']['image_sizes']]
        img_heights = [size[1] for size in stats['overall']['image_sizes']]
        
        stats['overall']['image_stats'] = {
            'width': {
                'mean': np.mean(img_widths),
                'std': np.std(img_widths),
                'min': np.min(img_widths),
                'max': np.max(img_widths)
            },
            'height': {
                'mean': np.mean(img_heights),
                'std': np.std(img_heights),
                'min': np.min(img_heights),
                'max': np.max(img_heights)
            }
        }
    
    return stats


def print_summary(stats: dict):
    """Print dataset summary"""
    overall = stats['overall']
    
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    
    print(f"Dataset path: {stats['dataset_path']}")
    print(f"Number of classes: {stats['num_classes']}")
    print(f"Classes: {', '.join(stats['class_names'])}")
    
    print(f"\nOverall statistics:")
    print(f"  Total images: {overall['total_images']:,}")
    print(f"  Total objects: {overall['total_objects']:,}")
    print(f"  Empty annotations: {overall['empty_annotations']:,} ({overall['empty_annotations']/overall['total_images']*100:.1f}%)")
    
    print(f"\nSplit distribution:")
    for split, split_stats in stats['splits'].items():
        pct = split_stats['num_images'] / overall['total_images'] * 100
        print(f"  {split}: {split_stats['num_images']:,} images ({pct:.1f}%)")
    
    print(f"\nClass distribution:")
    for class_name, count in overall['class_distribution'].items():
        pct = count / overall['total_objects'] * 100 if overall['total_objects'] > 0 else 0
        print(f"  {class_name}: {count:,} objects ({pct:.1f}%)")
    
    if 'bbox_stats' in overall:
        bbox_stats = overall['bbox_stats']
        print(f"\nBounding box size statistics (normalized):")
        print(f"  Width - Mean: {bbox_stats['width']['mean']:.3f}, Std: {bbox_stats['width']['std']:.3f}")
        print(f"  Height - Mean: {bbox_stats['height']['mean']:.3f}, Std: {bbox_stats['height']['std']:.3f}")
    
    if 'image_stats' in overall:
        img_stats = overall['image_stats']
        print(f"\nImage size statistics:")
        print(f"  Width - Mean: {img_stats['width']['mean']:.0f}, Range: [{img_stats['width']['min']:.0f}, {img_stats['width']['max']:.0f}]")
        print(f"  Height - Mean: {img_stats['height']['mean']:.0f}, Range: [{img_stats['height']['min']:.0f}, {img_stats['height']['max']:.0f}]")
    
    # Print validation issues summary
    total_issues = sum(len(split_stats['validation_issues']) for split_stats in stats['splits'].values())
    if total_issues > 0:
        print(f"\n⚠️  Total validation issues: {total_issues}")
        print("Run with --verbose to see detailed issues")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Analyze Wood Surface Defects dataset")
    parser.add_argument(
        '--data', 
        type=str, 
        default='datasets/wood_surface_defects_yolo/data.yaml',
        help='Path to data.yaml file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='runs/dataset_stats.json',
        help='Output JSON file for statistics'
    )
    parser.add_argument('--verbose', action='store_true', help='Show detailed validation issues')
    
    args = parser.parse_args()
    
    # Setup
    project_root = get_project_root()
    setup_logging()
    
    data_yaml_path = project_root / args.data
    output_path = project_root / args.output
    
    if not data_yaml_path.exists():
        print(f"❌ Data YAML file not found: {data_yaml_path}")
        return 1
    
    try:
        # Analyze dataset
        print("Starting dataset analysis...")
        stats = analyze_dataset(data_yaml_path)
        
        # Save results
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(stats, output_path)
        print(f"\n📊 Statistics saved to: {output_path}")
        
        # Print summary
        print_summary(stats)
        
        # Show detailed issues if requested
        if args.verbose:
            print("\n" + "="*60)
            print("DETAILED VALIDATION ISSUES")
            print("="*60)
            
            for split, split_stats in stats['splits'].items():
                if split_stats['validation_issues']:
                    print(f"\n{split.upper()} split issues:")
                    for issue in split_stats['validation_issues'][:20]:  # Show first 20
                        print(f"  - {issue}")
                    if len(split_stats['validation_issues']) > 20:
                        print(f"  ... and {len(split_stats['validation_issues']) - 20} more")
        
        print(f"\n✅ Dataset analysis completed successfully!")
        return 0
        
    except Exception as e:
        print(f"❌ Error analyzing dataset: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
