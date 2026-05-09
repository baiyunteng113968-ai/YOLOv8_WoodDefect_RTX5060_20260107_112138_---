"""
ECA (Efficient Channel Attention) implementation
Reference: ECA-Net paper
"""

import torch
import torch.nn as nn
import math


class ECAAttention(nn.Module):
    """Efficient Channel Attention module"""
    
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        
        # Adaptive kernel size calculation  
        if kernel_size is None:
            kernel_size = int(abs((math.log(channels, 2) + 1) / 2))
            kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
            
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size, 
            padding=(kernel_size - 1) // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # Global average pooling
        y = self.avg_pool(x)  # [B, C, 1, 1]
        
        # Remove spatial dimensions and transpose for 1D conv
        y = y.squeeze(-1).transpose(-1, -2)  # [B, 1, C]
        
        # 1D convolution
        y = self.conv(y)  # [B, 1, C]
        
        # Transpose back and add spatial dimensions
        y = y.transpose(-1, -2).unsqueeze(-1)  # [B, C, 1, 1]
        
        # Sigmoid activation
        y = self.sigmoid(y)
        
        # Apply attention
        return x * y.expand_as(x)


class ECABlock(nn.Module):
    """ECA Block that can be inserted into existing architectures"""
    
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.eca = ECAAttention(channels, kernel_size)
        
    def forward(self, x):
        return self.eca(x)


class ECABottleneck(nn.Module):
    """Bottleneck block with ECA attention"""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, 
                 expansion: int = 4, kernel_size: int = 3):
        super().__init__()
        
        hidden_channels = out_channels // expansion
        
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, 
                              stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # ECA attention
        self.eca = ECAAttention(out_channels, kernel_size)
        
        self.relu = nn.ReLU(inplace=True)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        residual = self.shortcut(x)
        
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        
        # Apply ECA attention
        out = self.eca(out)
        
        out += residual
        out = self.relu(out)
        
        return out


def add_eca_to_yolov8(model, target_layers: list = None):
    """
    Add ECA attention to YOLOv8 model
    
    Args:
        model: YOLOv8 model
        target_layers: List of layer names to add ECA attention
                      If None, adds to backbone bottleneck blocks
    """
    if target_layers is None:
        # Default: add to backbone C2f blocks
        target_layers = ['model.0', 'model.2', 'model.4', 'model.6', 'model.8']
    
    for name, module in model.named_modules():
        # Add ECA to bottleneck blocks in backbone
        if hasattr(module, 'cv2') and hasattr(module, 'cv3'):  # C2f block
            # Get output channels
            out_channels = module.cv3.conv.out_channels
            
            # Create ECA module and insert
            eca_module = ECAAttention(out_channels)
            
            # Wrap the original forward with ECA
            original_forward = module.forward
            
            def eca_forward(self, x):
                out = original_forward(x)
                return eca_module(out)
            
            # Replace forward method
            import types
            module.forward = types.MethodType(eca_forward, module)
    
    return model


# Integration function for YOLOv8
def create_eca_module(channels: int, kernel_size: int = 3) -> ECAAttention:
    """Create ECA attention module for integration"""
    return ECAAttention(channels, kernel_size)


if __name__ == "__main__":
    # Test ECA attention
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test different channel sizes
    test_channels = [64, 128, 256, 512, 1024]
    
    print("ECA Attention Test Results:")
    
    for channels in test_channels:
        # Create input tensor
        x = torch.randn(2, channels, 32, 32).to(device)
        
        # Create ECA module
        eca = ECAAttention(channels).to(device)
        
        # Forward pass
        output = eca(x)
        
        # Verify shapes
        assert output.shape == x.shape, f"Shape mismatch for {channels} channels"
        
        # Count parameters
        params = sum(p.numel() for p in eca.parameters())
        
        print(f"Channels: {channels:4d}, Output shape: {output.shape}, Params: {params}")
    
    print("\nECA Bottleneck Test:")
    
    # Test ECA bottleneck
    bottleneck = ECABottleneck(256, 512, stride=2).to(device)
    x = torch.randn(2, 256, 32, 32).to(device)
    output = bottleneck(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Bottleneck params: {sum(p.numel() for p in bottleneck.parameters()):,}")
