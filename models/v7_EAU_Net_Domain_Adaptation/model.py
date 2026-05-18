import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block for channel attention"""
    def __init__(self, channel, reduction=16):
        super().__init__()
        # A workaround for when channel//reduction is 0
        reduced_dim = max(1, channel // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, reduced_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_dim, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class AWAREContextBlock(nn.Module):
    """AWARE Context Block (Bottleneck)
    Multi-scale Dilated Convolutions + Global Context + Channel Attention
    """
    def __init__(self, in_channels):
        super().__init__()
        # Parallel Multi-scale Dilated Convolutions (rates 1, 6, 12)
        # Using in_channels // 3 to maintain the aggregate feature size approximately
        reduced_c = max(1, in_channels // 3)
        self.conv1 = nn.Conv2d(in_channels, reduced_c, kernel_size=3, padding=1, dilation=1, bias=False)
        self.conv2 = nn.Conv2d(in_channels, reduced_c, kernel_size=3, padding=6, dilation=6, bias=False)
        self.conv3 = nn.Conv2d(in_channels, reduced_c, kernel_size=3, padding=12, dilation=12, bias=False)
        
        concat_channels = reduced_c * 3
        
        self.bn = nn.BatchNorm2d(concat_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Channel Attention Mechanism capturing Global and Local dependencies
        self.se = SEBlock(concat_channels)
        
        # Fusion down to the original bottleneck dimension
        self.fusion = nn.Conv2d(concat_channels, in_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        
        out = torch.cat([x1, x2, x3], dim=1)
        out = self.bn(out)
        out = self.relu(out)
        
        out = self.se(out)
        out = self.fusion(out)
        return out

class AttentionGate(nn.Module):
    """Attention Gate for filtering features between Encoder and Decoder"""
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        """
        g: gating signal (from decoder)
        x: features extracted (from encoder)
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        
        # In case the spatial dimensions don't match, match them
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=True)
            
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        # multiply feature map with attention filter
        return x * psi

class EAUNet(nn.Module):
    """Edge-Aware Attention U-Net
    Semantic segmentation of Blood Smear cells into 4 classes
    0 -> Background
    1 -> RBC
    2 -> WBC
    3 -> Platelet
    """
    def __init__(self, in_channels=3, num_classes=4):
        super().__init__()
        
        # --- Encoder ---
        self.enc1 = DoubleConv(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2)
        
        self.enc4 = DoubleConv(128, 256)
        self.pool4 = nn.MaxPool2d(2)
        
        # --- Bottleneck ---
        self.enc5 = DoubleConv(256, 512)
        self.aware = AWAREContextBlock(512)
        
        # --- Decoder ---
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.ag4 = AttentionGate(F_g=256, F_l=256, F_int=128)
        self.dec4 = DoubleConv(512, 256) # 256 + 256
        
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.ag3 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.dec3 = DoubleConv(256, 128)
        
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.ag2 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.dec2 = DoubleConv(128, 64)
        
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.ag1 = AttentionGate(F_g=32, F_l=32, F_int=16)
        self.dec1 = DoubleConv(64, 32)
        
        # --- Outputs ---
        # Final segmentation mask: 4 channels
        self.final_seg = nn.Conv2d(32, num_classes, kernel_size=1)
        
        # Edge-Aware Branch: Predicts edge map from original RGB image
        self.edge_branch = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            # Model predicts probabilities of edge pixels
            nn.Sigmoid() 
        )

    def forward(self, x):
        # 1. Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        
        # 2. Bottleneck + AWARE Block
        e5 = self.enc5(self.pool4(e4))
        e5_aware = self.aware(e5)
        
        # 3. Decoder with Attention Gates
        d4 = self.up4(e5_aware)
        x4 = self.ag4(g=d4, x=e4)
        d4 = torch.cat([x4, d4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        x3 = self.ag3(g=d3, x=e3)
        d3 = torch.cat([x3, d3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        x2 = self.ag2(g=d2, x=e2)
        d2 = torch.cat([x2, d2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        x1 = self.ag1(g=d1, x=e1)
        d1 = torch.cat([x1, d1], dim=1)
        d1 = self.dec1(d1)
        
        # 4. Outputs
        seg_out = self.final_seg(d1)
        edge_out = self.edge_branch(x)
        
        return seg_out, edge_out
