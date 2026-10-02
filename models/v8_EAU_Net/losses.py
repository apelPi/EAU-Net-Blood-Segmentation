import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice over the foreground classes (Eq. 3.20), accumulated over the whole batch so
    images without a class (e.g. no WBC) do not produce a spurious 0/0 term."""
    def __init__(self, num_classes=4, ignore_background=True, eps=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.start = 1 if ignore_background else 0
        self.eps = eps

    def forward(self, logits, target):
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dims)
        card = probs.sum(dims) + one_hot.sum(dims)
        dice = (2 * inter + self.eps) / (card + self.eps)
        return 1 - dice[self.start:].mean()


class EAULoss(nn.Module):
    """L_total = l1 * CE + l2 * Dice + l3 * weighted-BCE(edge), Eq. 3.18.
    CE is the multi-class form of the thesis' BCE term (4 mutually exclusive classes)."""
    def __init__(self, l_ce=1.0, l_dice=1.0, l_edge=1.0, edge_pos_weight=10.0):
        super().__init__()
        self.l_ce, self.l_dice, self.l_edge = l_ce, l_dice, l_edge
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss()
        self.register_buffer('pos_weight', torch.tensor([edge_pos_weight]))

    def forward(self, seg_logits, edge_logits, sem, edge):
        ce = self.ce(seg_logits, sem)
        dice = self.dice(seg_logits, sem)
        edge_loss = F.binary_cross_entropy_with_logits(edge_logits, edge, pos_weight=self.pos_weight)
        total = self.l_ce * ce + self.l_dice * dice + self.l_edge * edge_loss
        return total, {'ce': ce.item(), 'dice': dice.item(), 'edge': edge_loss.item()}
