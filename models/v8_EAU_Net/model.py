import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(3x3 conv => BN => ReLU) * 2  -- Eq. 3.4"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel recalibration -- Eq. 3.11-3.13"""
    def __init__(self, channel, reduction=16):
        super().__init__()
        reduced_dim = max(1, channel // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, reduced_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_dim, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * y


class AWAREContextBlock(nn.Module):
    """AWARE bottleneck: parallel atrous branches (r = 1, 6, 12, 18) -> concat -> 1x1 fusion -> SE.
    Matches Eq. 3.10-3.13 (v6 only had rates 1, 6, 12 and applied SE before fusion).
    """
    def __init__(self, in_channels, rates=(1, 6, 12, 18)):
        super().__init__()
        branch_c = in_channels // len(rates)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, branch_c, kernel_size=3, padding=r, dilation=r, bias=False),
                nn.BatchNorm2d(branch_c),
                nn.ReLU(inplace=True),
            )
            for r in rates
        ])
        self.fusion = nn.Sequential(
            nn.Conv2d(branch_c * len(rates), in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(in_channels)

    def forward(self, x):
        out = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.se(self.fusion(out))


class AttentionGate(nn.Module):
    """Spatial Attention Gate on a skip connection -- Eq. 3.14-3.15"""
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, kernel_size=1, bias=True), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, kernel_size=1, bias=True), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, kernel_size=1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=True)
        return x * self.psi(self.relu(g1 + x1))


class EAUNet(nn.Module):
    """Edge-Aware Attention U-Net (v8, thesis-faithful).

    Classes: 0 Background, 1 RBC, 2 WBC, 3 Platelet.

    Differences from v6:
      * The edge branch reads the final decoder features D1 (Eq. 3.16) instead of the raw RGB
        image, so the edge loss actually shapes the shared encoder/decoder.
      * AWARE uses rates {1, 6, 12, 18} and fuses before SE recalibration.
      * Channel widths follow the thesis (base=64 -> 1024 at the bottleneck); pass base=32 to
        match v6's capacity.
      * Both heads return logits; apply softmax / sigmoid outside (needed for BCEWithLogits).
    """
    def __init__(self, in_channels=3, num_classes=4, base=64, aware_rates=(1, 6, 12, 18),
                 use_aware=True, use_attention=True, centre_head=False):
        """use_aware / use_attention = False give the ablation baselines (plain U-Net bottleneck /
        plain skip connections). Train without the edge branch with --edge-weight 0.
        centre_head = True adds a third head predicting cell-centre heatmaps (centres.py, Phase 3);
        forward() then returns (seg, edge, centre) logits."""
        super().__init__()
        self.use_attention = use_attention
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16

        # --- Encoder ---
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(2)

        # --- Bottleneck ---
        self.enc5 = DoubleConv(c4, c5)
        self.aware = AWAREContextBlock(c5, rates=aware_rates) if use_aware else nn.Identity()

        # --- Decoder ---
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.ag4 = AttentionGate(F_g=c4, F_l=c4, F_int=c4 // 2)
        self.dec4 = DoubleConv(c4 * 2, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.ag3 = AttentionGate(F_g=c3, F_l=c3, F_int=c3 // 2)
        self.dec3 = DoubleConv(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.ag2 = AttentionGate(F_g=c2, F_l=c2, F_int=c2 // 2)
        self.dec2 = DoubleConv(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.ag1 = AttentionGate(F_g=c1, F_l=c1, F_int=c1 // 2)
        self.dec1 = DoubleConv(c1 * 2, c1)

        # --- Output heads (both read D1) ---
        self.final_seg = nn.Conv2d(c1, num_classes, kernel_size=1)
        self.edge_branch = nn.Sequential(
            nn.Conv2d(c1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        if centre_head:
            from .centres import CentreHead
            self.centre_branch = CentreHead(c1)
        else:
            self.centre_branch = None

    def _up(self, up, ag, dec, d, skip):
        d = up(d)
        return dec(torch.cat([ag(g=d, x=skip) if self.use_attention else skip, d], dim=1))

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.aware(self.enc5(self.pool(e4)))

        d4 = self._up(self.up4, self.ag4, self.dec4, b, e4)
        d3 = self._up(self.up3, self.ag3, self.dec3, d4, e3)
        d2 = self._up(self.up2, self.ag2, self.dec2, d3, e2)
        d1 = self._up(self.up1, self.ag1, self.dec1, d2, e1)

        if self.centre_branch is None:
            return self.final_seg(d1), self.edge_branch(d1)
        return self.final_seg(d1), self.edge_branch(d1), self.centre_branch(d1)
