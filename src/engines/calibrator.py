"""INT8 entropy calibration from real in-domain images.

Calibration data choice is itself an experiment: the same network calibrated on
in-domain frames and on out-of-domain frames gives different accuracy, which is why
the image source is a parameter rather than a hard-coded folder.
"""
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import torch

MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


def letterbox(im, size, color=114):
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    out = np.full((size, size, 3), color, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = im
    return out


def preprocess(path, size):
    im = cv2.imread(str(path))
    if im is None:
        return None
    lb = letterbox(im, size)
    x = lb[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return (x - MEAN) / STD


class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, image_dir, n_images, imgsz, cache_file, batch=8):
        super().__init__()
        self.cache_file = Path(cache_file)
        self.imgsz = imgsz
        self.batch = batch
        exts = (".jpg", ".jpeg", ".png")
        files = [p for p in sorted(Path(image_dir).rglob("*"))
                 if p.suffix.lower() in exts and not p.name.startswith("._")]
        if not files:
            raise SystemExit(f"no calibration images under {image_dir}")
        self.files = files[:n_images]
        self.idx = 0
        # one reusable device buffer, allocated through torch so no pycuda is needed
        self.device_input = torch.empty((batch, 3, imgsz, imgsz),
                                        dtype=torch.float32, device="cuda")
        print(f"calibrating on {len(self.files)} images from {image_dir}")

    def get_batch_size(self):
        return self.batch

    def get_batch(self, names):
        if self.idx >= len(self.files):
            return None
        chunk = self.files[self.idx:self.idx + self.batch]
        self.idx += self.batch
        arrs = [preprocess(p, self.imgsz) for p in chunk]
        arrs = [a for a in arrs if a is not None]
        if not arrs:
            return None
        while len(arrs) < self.batch:          # pad the final partial batch
            arrs.append(arrs[-1])
        host = np.ascontiguousarray(np.stack(arrs))
        self.device_input.copy_(torch.from_numpy(host).cuda())
        return [int(self.device_input.data_ptr())]

    def read_calibration_cache(self):
        if self.cache_file.exists():
            return self.cache_file.read_bytes()
        return None

    def write_calibration_cache(self, cache):
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_bytes(cache)
