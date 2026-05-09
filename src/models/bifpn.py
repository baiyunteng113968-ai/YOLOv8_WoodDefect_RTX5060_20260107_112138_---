"""
BiFPN (Bidirectional Feature Pyramid Network) implementation
Reference: EfficientDet paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class DepthwiseConvBlock(nn.Module):
    """Depthwise separable convolution block"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, 
                 stride: int = 1, padding: int = 1, bias: bool = False):
        super().__init__()
        
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.swish = nn.SiLU()
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.swish(x)


class BiFPNLayer(nn.Module):
    """Single BiFPN layer"""
    
    def __init__(self, channels: int, num_levels: int = 5, epsilon: float = 1e-4):
        super().__init__()
        self.channels = channels
        self.num_levels = num_levels
        self.epsilon = epsilon
        
        # Top-down pathway weights
        self.w1 = nn.Parameter(torch.ones(num_levels - 1))
        self.w2 = nn.Parameter(torch.ones(num_levels - 1))
        
        # Bottom-up pathway weights  
        self.w3 = nn.Parameter(torch.ones(num_levels - 1))
        self.w4 = nn.Parameter(torch.ones(num_levels - 1))
        
        # Convolution layers for feature fusion
        self.conv_up = nn.ModuleList([
            DepthwiseConvBlock(channels, channels)
            for _ in range(num_levels - 1)
        ])
        
        self.conv_down = nn.ModuleList([
            DepthwiseConvBlock(channels, channels)
            for _ in range(num_levels - 1)
        ])
        
    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            features: List of feature maps from different levels [P3, P4, P5, P6, P7]
        """
        assert len(features) == self.num_levels
        
        # Initialize output features
        p_out = [None] * self.num_levels
        
        # Top-down pathway
        p_out[-1] = features[-1]  # P7 unchanged
        
        for i in range(self.num_levels - 2, -1, -1):  # P6 -> P3
            # Weighted fusion
            w1 = F.relu(self.w1[i])
            w2 = F.relu(self.w2[i])
            weight_sum = w1 + w2 + self.epsilon
            
            # Upsample higher level feature
            upsampled = F.interpolate(
                p_out[i + 1], size=features[i].shape[2:], 
                mode='nearest'
            )
            
            # Weighted fusion and convolution
            fused = (w1 * features[i] + w2 * upsampled) / weight_sum
            p_out[i] = self.conv_up[i](fused)
        
        # Bottom-up pathway
        temp = p_out.copy()
        
        for i in range(1, self.num_levels):  # P4 -> P7
            # Weighted fusion
            w3 = F.relu(self.w3[i - 1])
            w4 = F.relu(self.w4[i - 1])
            weight_sum = w3 + w4 + self.epsilon
            
            # Downsample lower level feature
            downsampled = F.interpolate(
                temp[i - 1], size=features[i].shape[2:],
                mode='nearest'
            )
            
            # Weighted fusion and convolution
            fused = (w3 * features[i] + w4 * downsampled) / weight_sum
            p_out[i] = self.conv_down[i - 1](fused)
        
        return p_out


class BiFPN(nn.Module):
    """BiFPN Network"""
    
    def __init__(self, in_channels_list: List[int], out_channels: int = 256, 
                 num_layers: int = 2, num_levels: int = 5):
        super().__init__()
        self.num_layers = num_layers
        self.num_levels = num_levels
        
        # Input projection layers to unify channel dimensions
        self.input_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, kernel_size=1, bias=False)
            for in_ch in in_channels_list
        ])
        
        self.input_bns = nn.ModuleList([
            nn.BatchNorm2d(out_channels)
            for _ in in_channels_list
        ])
        
        # BiFPN layers
        self.bifpn_layers = nn.ModuleList([
            BiFPNLayer(out_channels, num_levels)
            for _ in range(num_layers)
        ])
        
    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            features: List of feature maps from backbone [C3, C4, C5]
        """
        # Project input features to same channel dimension
        projected = []
        for i, feat in enumerate(features):
            proj = self.input_convs[i](feat)
            proj = self.input_bns[i](proj)
            projected.append(proj)
        
        # Add extra levels if needed (P6, P7)
        while len(projected) < self.num_levels:
            # Use last feature map to generate higher level
            extra_feat = F.max_pool2d(projected[-1], kernel_size=2, stride=2)
            projected.append(extra_feat)
        
        # Apply BiFPN layers
        current_features = projected
        for bifpn_layer in self.bifpn_layers:
            current_features = bifpn_layer(current_features)
        
        return current_features


# Integration function for YOLOv8
def create_bifpn_neck(in_channels_list: List[int] = [256, 512, 1024], 
                      out_channels: int = 256, num_layers: int = 2) -> BiFPN:
    """Create BiFPN neck for integration with YOLOv8"""
    return BiFPN(
        in_channels_list=in_channels_list,
        out_channels=out_channels,
        num_layers=num_layers,
        num_levels=len(in_channels_list)
    )


if __name__ == "__main__":
    # Test BiFPN
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy input features (C3, C4, C5)
    features = [
        torch.randn(1, 256, 80, 80).to(device),   # C3
        torch.randn(1, 512, 40, 40).to(device),   # C4  
        torch.randn(1, 1024, 20, 20).to(device),  # C5
    ]
    
    # Create BiFPN
    bifpn = create_bifpn_neck([256, 512, 1024], 256, 2).to(device)
    
    # Forward pass
    output_features = bifpn(features)
    
    print("BiFPN Test Results:")
    for i, feat in enumerate(output_features):
        print(f"P{i+3}: {feat.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in bifpn.parameters())
    print(f"Total parameters: {total_params:,}")
