#!/usr/bin/env python3
"""
Visualize dataset samples with bounding boxes
"""

import sys
import argparse
import random
from pathlib import Path
import cv2
import numpy as np
import yaml
import json

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import get_project_root, setup_logging


def load_yolo_annotation(label_file: Path, img_width: int, img_height: int) -> list:
    """Load YOLO format annotation and convert to pixel coordinates"""
    objects = []
    
    if not label_file.exists():
        return objects
    
    try:
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) != 5:
                continue
            
            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:])
            
            # Convert normalized coordinates to pixel coordinates
            x_center_px = x_center * img_width
            y_center_px = y_center * img_height
            width_px = width * img_width  
            height_px = height * img_height
            
            # Calculate bounding box corners
            x1 = int(x_center_px - width_px / 2)
            y1 = int(y_center_px - height_px / 2)
            x2 = int(x_center_px + width_px / 2)
            y2 = int(y_center_px + height_px / 2)
            
            objects.append({
                'class_id': class_id,
                'bbox': (x1, y1, x2, y2),
                'center': (int(x_center_px), int(y_center_px)),
                'size': (int(width_px), int(height_px))
            })
    
    except Exception as e:
        print(f"Error loading annotation {label_file}: {e}")
    
    return objects


def draw_bounding_boxes(image: np.ndarray, objects: list, class_names: list, 
                       colors: list = None) -> np.ndarray:
    """Draw bounding boxes on image"""
    if colors is None:
        # Generate distinct colors for each class
        np.random.seed(42)  # For consistent colors
        colors = np.random.randint(0, 255, size=(len(class_names), 3), dtype=np.uint8)
        colors = [tuple(map(int, color)) for color in colors]
    
    img_vis = image.copy()
    
    for obj in objects:
        class_id = obj['class_id']
        x1, y1, x2, y2 = obj['bbox']
        
        # Get class name and color
        if class_id < len(class_names):
            class_name = class_names[class_id]
            color = colors[class_id % len(colors)]
        else:
            class_name = f"Class_{class_id}"
            color = (128, 128, 128)  # Gray for unknown classes
        
        # Draw bounding box
        cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 2)
        
        # Draw center point
        center = obj['center']
        cv2.circle(img_vis, center, 3, color, -1)
        
        # Draw label
        label = f"{class_name}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        
        # Label background
        cv2.rectangle(img_vis, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        # Label text
        cv2.putText(img_vis, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return img_vis


def visualize_samples(data_yaml_path: Path, output_dir: Path, 
                     num_samples: int = 20, seed: int = 42) -> dict:
    """Visualize random samples from dataset"""
    project_root = get_project_root()
    
    # Load data configuration
    with open(data_yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    dataset_path = project_root / data_config['path']
    class_names = data_config['names']
    
    print(f"Visualizing samples from: {dataset_path}")
    print(f"Classes: {class_names}")
    
    # Generate colors for classes
    np.random.seed(seed)
    colors = []
    for i in range(len(class_names)):
        # Generate distinct colors
        hue = int((i * 137.508) % 180)  # OpenCV hue range is 0-179
        color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
        colors.append(tuple(map(int, color)))
    
    results = {
        'dataset_path': str(dataset_path),
        'class_names': class_names,
        'colors': colors,
        'samples': []
    }
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample from each split
    splits = ['train', 'val', 'test']
    samples_per_split = num_samples // len(splits)
    
    random.seed(seed)
    
    for split in splits:
        if split not in data_config:
            continue
        
        print(f"\nProcessing {split} split...")
        
        images_dir = dataset_path / data_config[split] 
        labels_dir = dataset_path / 'labels' / split
        
        # Get all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(images_dir.glob(ext))
        
        if not image_files:
            print(f"No images found in {images_dir}")
            continue
        
        # Randomly sample images
        sample_files = random.sample(image_files, min(samples_per_split, len(image_files)))
        
        for i, img_file in enumerate(sample_files):
            try:
                # Load image
                img = cv2.imread(str(img_file))
                if img is None:
                    print(f"Could not load image: {img_file}")
                    continue
                
                h, w = img.shape[:2]
                
                # Load annotation
                label_file = labels_dir / f"{img_file.stem}.txt"
                objects = load_yolo_annotation(label_file, w, h)
                
                # Draw bounding boxes
                img_vis = draw_bounding_boxes(img, objects, class_names, colors)
                
                # Add info text
                info_text = [
                    f"Split: {split}",
                    f"Image: {img_file.name}",
                    f"Size: {w}x{h}",
                    f"Objects: {len(objects)}"
                ]
                
                # Draw info text on image
                for j, text in enumerate(info_text):
                    y_pos = 30 + j * 25
                    cv2.rectangle(img_vis, (10, y_pos - 20), (300, y_pos + 5), (0, 0, 0), -1)
                    cv2.putText(img_vis, text, (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.6, (255, 255, 255), 2)
                
                # Save visualization
                output_filename = f"{split}_{i+1:03d}_{img_file.stem}.jpg"
                output_path = output_dir / output_filename
                cv2.imwrite(str(output_path), img_vis)
                
                # Record sample info
                sample_info = {
                    'split': split,
                    'original_file': str(img_file),
                    'output_file': str(output_path),
                    'image_size': (w, h),
                    'num_objects': len(objects),
                    'class_distribution': {}
                }
                
                # Count classes in this sample
                for obj in objects:
                    class_id = obj['class_id']
                    if class_id < len(class_names):
                        class_name = class_names[class_id]
                        sample_info['class_distribution'][class_name] = \
                            sample_info['class_distribution'].get(class_name, 0) + 1
                
                results['samples'].append(sample_info)
                
                print(f"  Saved: {output_filename} ({len(objects)} objects)")
                
            except Exception as e:
                print(f"Error processing {img_file}: {e}")
                continue
    
    # Save class color legend
    legend_img = np.zeros((len(class_names) * 40 + 20, 400, 3), dtype=np.uint8)
    
    for i, (class_name, color) in enumerate(zip(class_names, colors)):
        y_pos = 20 + i * 40
        
        # Draw color box
        cv2.rectangle(legend_img, (10, y_pos), (40, y_pos + 25), color, -1)
        cv2.rectangle(legend_img, (10, y_pos), (40, y_pos + 25), (255, 255, 255), 1)
        
        # Draw class name
        cv2.putText(legend_img, class_name, (50, y_pos + 18), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    legend_path = output_dir / "class_legend.jpg"
    cv2.imwrite(str(legend_path), legend_img)
    
    print(f"\n📊 Class legend saved: {legend_path}")
    
    return results


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Visualize dataset samples")
    parser.add_argument(
        '--data',
        type=str, 
        default='datasets/wood_surface_defects_yolo/data.yaml',
        help='Path to data.yaml file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='runs/vis',
        help='Output directory for visualizations'
    )
    parser.add_argument(
        '--num_samples', 
        type=int,
        default=20,
        help='Total number of samples to visualize'
    )
    parser.add_argument(
        '--seed',
        type=int, 
        default=42,
        help='Random seed for sampling'
    )
    
    args = parser.parse_args()
    
    # Setup
    project_root = get_project_root()
    setup_logging()
    
    data_yaml_path = project_root / args.data
    output_dir = project_root / args.output
    
    if not data_yaml_path.exists():
        print(f"❌ Data YAML file not found: {data_yaml_path}")
        return 1
    
    try:
        print("Starting sample visualization...")
        
        results = visualize_samples(
            data_yaml_path, output_dir, 
            args.num_samples, args.seed
        )
        
        # Save results info
        results_file = output_dir / "visualization_info.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Visualization completed!")
        print(f"📁 Output directory: {output_dir}")
        print(f"📊 Generated {len(results['samples'])} sample visualizations")
        print(f"📋 Results info: {results_file}")
        
        return 0
        
    except Exception as e:
        print(f"❌ Error during visualization: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
