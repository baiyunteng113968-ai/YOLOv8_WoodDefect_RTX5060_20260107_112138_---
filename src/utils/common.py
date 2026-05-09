"""
Common utilities for cross-platform compatibility
"""

import os
import sys
import random
import numpy as np
import yaml
import json
from pathlib import Path
from typing import Dict, Any, Union, Optional
import logging

# Optional torch import
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

def setup_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_project_root() -> Path:
    """Get project root directory"""
    current_file = Path(__file__).resolve()
    # Navigate up from src/utils/common.py to project root
    return current_file.parent.parent.parent

def resolve_path(path: Union[str, Path], relative_to_root: bool = True) -> Path:
    """Resolve path relative to project root"""
    path = Path(path)
    
    if path.is_absolute():
        return path
    
    if relative_to_root:
        return get_project_root() / path
    else:
        return path.resolve()

def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load YAML configuration file"""
    config_path = resolve_path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Resolve data path
    if 'data' in config and 'path' in config['data']:
        data_path = resolve_path(config['data']['path'])
        config['data']['path'] = str(data_path)
    
    return config

def setup_device(device: str = "auto") -> str:
    """Setup device for training/inference"""
    if device == "auto":
        if TORCH_AVAILABLE:
            if torch.cuda.is_available():
                device = "0"  # CUDA GPU 0
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"  # Apple Silicon
            else:
                device = "cpu"
        else:
            device = "cpu"
    
    return device

def create_output_dir(project: str, name: str, exist_ok: bool = False) -> Path:
    """Create output directory for experiments"""
    project_root = get_project_root()
    output_dir = project_root / project / name
    
    if output_dir.exists() and not exist_ok:
        # Add suffix to make unique
        counter = 1
        while (project_root / project / f"{name}{counter}").exists():
            counter += 1
        output_dir = project_root / project / f"{name}{counter}"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir

def setup_logging(log_file: Optional[Path] = None, level: str = "INFO"):
    """Setup logging configuration"""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=log_format,
        handlers=handlers,
        force=True
    )

def save_json(data: Dict, file_path: Union[str, Path]):
    """Save data to JSON file"""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to Python native types for JSON serialization
    def convert_numpy_types(obj):
        if hasattr(obj, 'item'):  # numpy scalars
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(convert_numpy_types(item) for item in obj)
        return obj
    
    converted_data = convert_numpy_types(data)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(converted_data, f, indent=2, ensure_ascii=False)

def load_json(file_path: Union[str, Path]) -> Dict:
    """Load data from JSON file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_model_info(model) -> Dict[str, Any]:
    """Get model information (parameters, FLOPs, etc.)"""
    try:
        if hasattr(model, 'model'):
            model = model.model
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        info = {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024)  # Assuming fp32
        }
        
        return info
        
    except Exception as e:
        logging.warning(f"Could not get model info: {e}")
        return {'total_params': 0, 'trainable_params': 0, 'model_size_mb': 0}
