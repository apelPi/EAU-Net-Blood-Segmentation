"""Colour (stain) normalisation for cross-source robustness (objective 5).

Reinhard et al. (2001): convert to Lab, shift each channel's per-image mean and standard deviation
to a reference computed on the training images, convert back. No retraining is needed for a new
lab: only its images are mapped to the reference appearance.
"""
import json

import cv2
import numpy as np


def lab_stats(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    return lab.mean(0), lab.std(0) + 1e-6


class Reinhard:
    """Callable on a uint8 RGB image; returns the normalised uint8 RGB image."""

    def __init__(self, mean, std):
        self.mean = np.asarray(mean, np.float64)
        self.std = np.asarray(std, np.float64)

    @classmethod
    def fit(cls, image_paths):
        """Reference = average per-image Lab mean and std over the given (training) images."""
        ms, ss = [], []
        for p in image_paths:
            m, s = lab_stats(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
            ms.append(m)
            ss.append(s)
        return cls(np.mean(ms, 0), np.mean(ss, 0))

    def __call__(self, rgb):
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
        m, s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
        lab = (lab - m) / s * self.std + self.mean
        return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    def to_dict(self):
        return {'method': 'reinhard', 'mean': self.mean.tolist(), 'std': self.std.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d['mean'], d['std'])


def build(spec):
    """spec = None or a dict saved in a checkpoint's args."""
    if not spec:
        return None
    if spec.get('method') == 'reinhard':
        return Reinhard.from_dict(spec)
    raise ValueError(f"unknown stain method {spec.get('method')}")


def save(spec, path):
    with open(path, 'w') as f:
        json.dump(spec, f, indent=2)
