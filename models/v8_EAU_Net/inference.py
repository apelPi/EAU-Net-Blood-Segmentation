import torch
import torch.nn.functional as F


def _d4_ops(n):
    """Dihedral-group test-time transforms. n=1 identity, n=3 v6 flips, n=8 full D4 group."""
    ident = (lambda t: t, lambda t: t)
    hflip = (lambda t: torch.flip(t, [3]), lambda t: torch.flip(t, [3]))
    vflip = (lambda t: torch.flip(t, [2]), lambda t: torch.flip(t, [2]))
    if n == 1:
        return [ident]
    if n == 3:
        return [ident, hflip, vflip]
    if n == 8:
        ops = []
        for k in range(4):
            ops.append((lambda t, k=k: torch.rot90(t, k, [2, 3]),
                        lambda t, k=k: torch.rot90(t, -k, [2, 3])))
            ops.append((lambda t, k=k: torch.rot90(torch.flip(t, [3]), k, [2, 3]),
                        lambda t, k=k: torch.flip(torch.rot90(t, -k, [2, 3]), [3])))
        return ops
    raise ValueError("tta must be 1, 3 or 8")


@torch.no_grad()
def predict(model, images, tta=8, edge_is_logit=True):
    """Returns (seg_prob (B,C,H,W), edge_prob (B,1,H,W)) averaged over the TTA transforms."""
    seg_acc, edge_acc = 0, 0
    ops = _d4_ops(tta)
    for fwd, inv in ops:
        seg, edge = model(fwd(images))
        seg_acc = seg_acc + inv(F.softmax(seg, dim=1))
        edge = torch.sigmoid(edge) if edge_is_logit else edge
        edge_acc = edge_acc + inv(edge)
    return seg_acc / len(ops), edge_acc / len(ops)
