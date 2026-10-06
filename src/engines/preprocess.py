"""Image preprocessing shared by calibration paths.

Kept separate from `calibrator.py` because that module touches the pre-TensorRT-11
calibrator API, which does not exist on newer runtimes - importing it must not be a
prerequisite for merely preprocessing an image.
"""
import cv2
import numpy as np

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
    """-> CHW float32, ImageNet-normalised, or None if the file will not decode."""
    im = cv2.imread(str(path))
    if im is None:
        return None
    lb = letterbox(im, size)
    x = lb[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return (x - MEAN) / STD
