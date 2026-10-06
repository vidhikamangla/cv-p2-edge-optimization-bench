"""INT8 entropy calibration from real in-domain images (TensorRT <= 10 API).

TensorRT 11 removed `IInt8EntropyCalibrator2` along with the whole implicit-quantization
path, so this class only exists on older runtimes. On TRT 11+ use
`src/engines/quantize_onnx.py`, which bakes explicit Q/DQ nodes into the graph instead.
The module stays importable either way.
"""
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

from .preprocess import letterbox, preprocess  # noqa: F401  (re-exported for callers)

HAS_LEGACY_CALIBRATOR = hasattr(trt, "IInt8EntropyCalibrator2")
_Base = trt.IInt8EntropyCalibrator2 if HAS_LEGACY_CALIBRATOR else object


class EntropyCalibrator(_Base):
    def __init__(self, image_dir, n_images, imgsz, cache_file, batch=8):
        if not HAS_LEGACY_CALIBRATOR:
            raise SystemExit(
                'This TensorRT build removed IInt8EntropyCalibrator2. Quantise the '
                'ONNX with src/engines/quantize_onnx.py and build the Q/DQ graph instead.')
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
