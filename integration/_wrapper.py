
# ----------------------------------------------------------------------------------------------
# CBC_Integration interface: BloodCellInference(weights).predict(rgb) -> counts + class mask
# ----------------------------------------------------------------------------------------------
import cv2

_MEAN = np.array((0.485, 0.456, 0.406), np.float32)
_STD = np.array((0.229, 0.224, 0.225), np.float32)
_CLASSES = (('RBC', 1), ('WBC', 2), ('Platelet', 3))


def _d4(x, k, flip):
    """k quarter-turns after an optional horizontal flip (and its inverse below)."""
    if flip:
        x = torch.flip(x, [3])
    return torch.rot90(x, k, [2, 3])


def _d4_inv(x, k, flip):
    x = torch.rot90(x, -k, [2, 3])
    return torch.flip(x, [3]) if flip else x


def _pick_device(device):
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


class BloodCellInference:
    """EAU-Net v8 with learned cell centres (Aditya Bharadwaj, MTP 2026-27, ABV-IIITM Gwalior).

    Trained on TXL-PBC (BCCD, BCDD, PBC, Raabin-WBC; 882 training images). Each image is resized to
    256x256; the class head gives the per-pixel mask and the centre head one heatmap peak per cell.
    Counts are the number of centre peaks, with the per-class settings tuned on the TXL-PBC validation
    split and stored in the weights file. Those settings were tuned with 8-fold test-time augmentation,
    so use_tta=True (default) reproduces the reported accuracy.

        predictor = BloodCellInference('EAUNet_v8_centres.pth')
        result = predictor.predict(rgb_uint8)       # H x W x 3, RGB
        result['counts']   -> {'RBC': n, 'WBC': n, 'Platelet': n}
        result['mask']     -> H x W uint8 (0 background, 1 RBC, 2 WBC, 3 platelet), original size
        result['centres']  -> {'RBC': [(x, y), ...], ...} in original-image pixels
    """

    def __init__(self, weights_path, device=None):
        self.device = _pick_device(device)
        ckpt = torch.load(weights_path, map_location='cpu', weights_only=False)
        a = ckpt.get('args', {})
        self.img_size = int(a.get('img_size', 256))
        self.model = EAUNet(in_channels=3, num_classes=4, base=a.get('base', 64),
                            use_aware=not a.get('no_aware', False), use_attention=not a.get('no_attention', False),
                            centre_head=True)
        self.model.load_state_dict(ckpt['model'])
        self.model.to(self.device).eval()
        self.params = ckpt['count_params']
        self.info = ckpt.get('info', {})

    @torch.no_grad()
    def _forward(self, x, use_tta):
        ops = [(k, f) for f in (False, True) for k in range(4)] if use_tta else [(0, False)]
        seg_acc, cen_acc = 0, 0
        for k, f in ops:
            seg, _, cen = self.model(_d4(x, k, f))
            seg_acc = seg_acc + _d4_inv(torch.softmax(seg, 1), k, f)
            cen_acc = cen_acc + _d4_inv(torch.sigmoid(cen), k, f)
        return (seg_acc / len(ops))[0].float().cpu().numpy(), (cen_acc / len(ops))[0].float().cpu().numpy()

    def predict(self, rgb, use_tta=True):
        rgb = np.asarray(rgb)
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, -1)
        rgb = rgb[..., :3]
        h, w = rgb.shape[:2]
        s = self.img_size
        x = cv2.resize(rgb, (s, s), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        x = torch.from_numpy(x.transpose(2, 0, 1).copy())[None].to(self.device)
        seg, cen = self._forward(x, use_tta)
        cls = seg.argmax(0).astype(np.uint8)
        counts, centres = {}, {}
        for name, cid in _CLASSES:
            p = self.params[name]
            yx = find_peaks(cen[cid - 1], p['thresh'], p['kernel'], (cls == cid) if p['in_mask'] else None)
            counts[name] = int(len(yx))
            centres[name] = [(float((xx + 0.5) * w / s), float((yy + 0.5) * h / s)) for yy, xx in yx]
        mask = cv2.resize(cls, (w, h), interpolation=cv2.INTER_NEAREST)
        return {'counts': counts, 'mask': mask, 'centres': centres}
