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
def predict(model, images, tta=8, edge_is_logit=True, with_centres=False):
    """Returns (seg_prob (B,C,H,W), edge_prob (B,1,H,W)) averaged over the TTA transforms.

    with_centres=True also returns the centre-heatmap probabilities (B,3,H,W) of a model built with
    centre_head=True (None for other models)."""
    seg_acc, edge_acc, cen_acc = 0, 0, 0
    ops = _d4_ops(tta)
    has_centres = False
    for fwd, inv in ops:
        out = model(fwd(images))
        seg, edge = out[0], out[1]
        seg_acc = seg_acc + inv(F.softmax(seg, dim=1))
        edge = torch.sigmoid(edge) if edge_is_logit else edge
        edge_acc = edge_acc + inv(edge)
        if len(out) > 2:
            has_centres = True
            cen_acc = cen_acc + inv(torch.sigmoid(out[2]))
    seg_acc, edge_acc = seg_acc / len(ops), edge_acc / len(ops)
    if with_centres:
        return seg_acc, edge_acc, (cen_acc / len(ops) if has_centres else None)
    return seg_acc, edge_acc
