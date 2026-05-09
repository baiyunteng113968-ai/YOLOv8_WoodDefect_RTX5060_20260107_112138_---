"""
GhostNet implementation for lightweight backbone
Reference: GhostNet paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def _make_divisible(v, divisor, min_value=None):
    """
    This function is taken from the original tf repo.
    It ensures that all layers have a channel number that is divisible by 8
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class SEModule(nn.Module):
    """Squeeze-and-Excitation module"""
    
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, _make_divisible(channel // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(_make_divisible(channel // reduction, 8), channel),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class GhostModule(nn.Module):
    """Ghost module for generating feature maps efficiently"""
    
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1, relu=True):
        super().__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)

        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size//2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True) if relu else nn.Sequential(),
        )

        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size//2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True) if relu else nn.Sequential(),
        )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, :self.oup, :, :]


class GhostBottleneck(nn.Module):
    """Ghost bottleneck block"""
    
    def __init__(self, inp, hidden_dim, oup, kernel_size, stride, use_se):
        super().__init__()
        assert stride in [1, 2]

        self.conv = nn.Sequential(
            # First ghost module
            GhostModule(inp, hidden_dim, kernel_size=1, relu=True),
            
            # Depth-wise convolution
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, 
                     kernel_size//2, groups=hidden_dim, bias=False) if stride == 2 else nn.Sequential(),
            nn.BatchNorm2d(hidden_dim) if stride == 2 else nn.Sequential(),
            
            # Squeeze-and-excite
            SEModule(hidden_dim) if use_se else nn.Sequential(),
            
            # Second ghost module
            GhostModule(hidden_dim, oup, kernel_size=1, relu=False),
        )

        if stride == 1 and inp == oup:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inp, inp, kernel_size, stride, kernel_size//2, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


class GhostNet(nn.Module):
    """GhostNet backbone"""
    
    def __init__(self, width_mult=1.0, num_classes=1000):
        super().__init__()
        
        # Setting of inverted residual blocks
        self.cfgs = [
            # k, t, c, SE, s 
            # kernel_size, expansion, output_channels, use_SE, stride
            [3,  16,  16, 0, 1],
            [3,  48,  24, 0, 2],
            [3,  72,  24, 0, 1],
            [5,  72,  40, 1, 2],
            [5, 120,  40, 1, 1],
            [3, 240,  80, 0, 2],
            [3, 200,  80, 0, 1],
            [3, 184,  80, 0, 1],
            [3, 184,  80, 0, 1],
            [3, 480, 112, 1, 1],
            [3, 672, 112, 1, 1],
            [5, 672, 160, 1, 2],
            [5, 960, 160, 0, 1],
            [5, 960, 160, 1, 1],
            [5, 960, 160, 0, 1],
            [5, 960, 160, 1, 1]
        ]

        # Building first layer
        output_channel = _make_divisible(16 * width_mult, 4)
        self.conv_stem = nn.Conv2d(3, output_channel, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(output_channel)
        self.act1 = nn.ReLU(inplace=True)
        input_channel = output_channel

        # Building inverted residual blocks
        stages = []
        block = GhostBottleneck
        
        for k, exp_size, c, use_se, s in self.cfgs:
            output_channel = _make_divisible(c * width_mult, 4)
            hidden_channel = _make_divisible(exp_size * width_mult, 4)
            stages.append(block(input_channel, hidden_channel, output_channel, k, s, use_se))
            input_channel = output_channel
            
        self.blocks = nn.Sequential(*stages)

        # Building last several layers
        output_channel = _make_divisible(exp_size * width_mult, 4)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv_head = nn.Conv2d(input_channel, output_channel, 1, 1, 0, bias=True)
        self.act2 = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(output_channel, num_classes)

    def forward(self, x):
        x = self.act1(self.bn1(self.conv_stem(x)))
        x = self.blocks(x)
        x = self.act2(self.conv_head(x))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def forward_features(self, x):
        """Forward pass for feature extraction (without classifier)"""
        features = []
        
        x = self.act1(self.bn1(self.conv_stem(x)))
        
        # Extract multi-scale features
        for i, block in enumerate(self.blocks):
            x = block(x)
            # Collect features at different stages
            if i in [1, 4, 10, 15]:  # Adjust indices based on desired feature levels
                features.append(x)
        
        return features


def create_ghostnet_backbone(width_mult=1.0, pretrained=False):
    """Create GhostNet backbone for YOLOv8 integration"""
    model = GhostNet(width_mult=width_mult)
    
    if pretrained:
        # Load pretrained weights if available
        # Note: This is a placeholder - actual pretrained weights would need to be loaded
        print("Warning: Pretrained GhostNet weights not implemented yet")
    
    return model


class GhostBottleneckYOLO(nn.Module):
    """Ghost bottleneck adapted for YOLOv8 C2f block replacement"""
    
    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        
        self.cv1 = GhostModule(c1, c_, kernel_size=1)
        self.cv2 = GhostModule(c_, c2, kernel_size=1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


def replace_c2f_with_ghost(model):
    """Replace C2f blocks in YOLOv8 with Ghost versions"""
    for name, module in model.named_modules():
        if hasattr(module, 'cv1') and hasattr(module, 'cv2') and hasattr(module, 'm'):
            # This is likely a C2f block
            c1 = module.cv1.conv.in_channels
            c2 = module.cv2.conv.out_channels
            
            # Replace bottleneck blocks with Ghost versions
            if hasattr(module, 'm') and len(module.m) > 0:
                ghost_blocks = nn.ModuleList([
                    GhostBottleneckYOLO(c2//2, c2//2, shortcut=True)
                    for _ in range(len(module.m))
                ])
                module.m = ghost_blocks
    
    return model


if __name__ == "__main__":
    # Test GhostNet
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test GhostModule
    print("Testing GhostModule:")
    ghost_module = GhostModule(64, 128).to(device)
    x = torch.randn(1, 64, 56, 56).to(device)
    out = ghost_module(x)
    print(f"GhostModule - Input: {x.shape}, Output: {out.shape}")
    
    # Test GhostNet backbone
    print("\nTesting GhostNet backbone:")
    ghostnet = create_ghostnet_backbone(width_mult=1.0).to(device)
    x = torch.randn(1, 3, 224, 224).to(device)
    features = ghostnet.forward_features(x)
    
    print(f"GhostNet features:")
    for i, feat in enumerate(features):
        print(f"  Level {i}: {feat.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in ghostnet.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Test Ghost bottleneck for YOLO
    print(f"\nTesting GhostBottleneckYOLO:")
    ghost_bottleneck = GhostBottleneckYOLO(256, 256).to(device)
    x = torch.randn(1, 256, 32, 32).to(device)
    out = ghost_bottleneck(x)
    print(f"Input: {x.shape}, Output: {out.shape}")
    
    ghost_params = sum(p.numel() for p in ghost_bottleneck.parameters())
    print(f"Ghost bottleneck parameters: {ghost_params:,}")
