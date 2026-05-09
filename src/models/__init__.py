"""
Models package for YOLOv8 enhancements
"""

from .bifpn import BiFPN, create_bifpn_neck
from .eca import ECAAttention, ECABlock, add_eca_to_yolov8, create_eca_module
from .ghostnet import (
    GhostNet, GhostModule, GhostBottleneck, GhostBottleneckYOLO,
    create_ghostnet_backbone, replace_c2f_with_ghost
)

__all__ = [
    'BiFPN', 'create_bifpn_neck',
    'ECAAttention', 'ECABlock', 'add_eca_to_yolov8', 'create_eca_module', 
    'GhostNet', 'GhostModule', 'GhostBottleneck', 'GhostBottleneckYOLO',
    'create_ghostnet_backbone', 'replace_c2f_with_ghost'
]
