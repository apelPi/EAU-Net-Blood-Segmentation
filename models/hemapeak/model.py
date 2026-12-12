"""HemaPeak: a lightweight centre-based network for counting and sizing blood cells.

Design (each choice is backed by an experiment; see experiments/proposal_queue.py and the report):

  * Plain U-Net encoder-decoder at half width (32 -> 512 channels). No atrous-pyramid bottleneck and no
    attention gates: at 256x256 input the bottleneck is 16x16, so large dilation rates see mostly padding,
    and neither block lowered the count error in the ablations.
  * Three output heads on the last decoder layer:
      - class head  (background / RBC / WBC / platelet)  -> masks and the class of each cell
      - centre head (one heatmap per class)               -> the count: one peak per cell
      - size head   (log cell diameter per class)         -> the diameter of every counted cell
  * An auxiliary edge head is used only during training, when it helps (set by edge_weight); it is
    dropped from the deployed model.
  * Counting is peak finding on the centre heatmap; no watershed, edge threshold, fragment filter or
    lens merge is needed. Instance masks for display come from a centre-seeded watershed of the class mask.
"""
import numpy as np
import torch
import torch.nn as nn

CENTRE_CLASSES = ('RBC', 'WBC', 'Platelet')


class ConvBlock(nn.Module):
    """(3x3 conv -> BN -> ReLU) x 2."""
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.body(x)


def head(cin, cout, mid=32, bias=0.0):
    """3x3 conv -> BN -> ReLU -> 1x1 conv; the last bias sets the starting output."""
    h = nn.Sequential(nn.Conv2d(cin, mid, 3, padding=1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
                      nn.Conv2d(mid, cout, 1))
    nn.init.constant_(h[-1].bias, bias)
    return h


class HemaPeak(nn.Module):
    """forward(x) -> (class logits, edge logits, centre logits, log-diameter), each at input resolution.

    The tuple order keeps the first three outputs compatible with the shared evaluation code. Without the
    auxiliary edge head the edge output is a constant zero map (it is not used for counting).
    deploy() returns only what the phone needs: class logits, centre logits and log-diameter."""
    def __init__(self, width=32, num_classes=4, aux_edge=True, centre_prior=0.01, init_log_size=3.7):
        super().__init__()
        c = [width * 2 ** i for i in range(5)]          # 32, 64, 128, 256, 512
        self.enc = nn.ModuleList([ConvBlock(3, c[0])] + [ConvBlock(c[i - 1], c[i]) for i in range(1, 5)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i], c[i - 1], 2, stride=2) for i in range(4, 0, -1)])
        self.dec = nn.ModuleList([ConvBlock(2 * c[i - 1], c[i - 1]) for i in range(4, 0, -1)])
        self.class_head = nn.Conv2d(c[0], num_classes, 1)
        self.centre_head = head(c[0], len(CENTRE_CLASSES), bias=float(-np.log((1 - centre_prior) / centre_prior)))
        self.size_head = head(c[0], len(CENTRE_CLASSES), bias=init_log_size)
        self.edge_head = head(c[0], 1) if aux_edge else None

    def features(self, x):
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([skips.pop(), up(x)], 1))
        return x

    def forward(self, x):
        f = self.features(x)
        seg = self.class_head(f)
        edge = self.edge_head(f) if self.edge_head is not None else seg.new_zeros(seg.shape[0], 1, *seg.shape[2:])
        return seg, edge, self.centre_head(f), self.size_head(f)

    def deploy(self, x):
        f = self.features(x)
        return self.class_head(f), self.centre_head(f), self.size_head(f)


def build(args, device='cpu'):
    """Rebuilds a HemaPeak model from a checkpoint's training args."""
    return HemaPeak(width=args.get('width', 32), aux_edge=args.get('edge_weight', 1.0) > 0).to(device)


def load(weights, device='cpu'):
    ck = torch.load(weights, map_location=device, weights_only=False)
    model = build(ck.get('args', {}), device)
    model.load_state_dict(ck['model'])
    return model.eval(), ck
