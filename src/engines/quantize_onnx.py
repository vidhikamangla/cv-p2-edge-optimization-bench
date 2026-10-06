"""Produce an explicitly-quantised (Q/DQ) INT8 ONNX graph.

Why this file exists: TensorRT <= 10 let you hand the builder an FP32 network plus an
`IInt8EntropyCalibrator2` and it inserted quantisation internally ("implicit"
quantisation). **TensorRT 11 removed that path entirely** - networks are strongly typed,
so INT8 has to be expressed in the graph as explicit QuantizeLinear / DequantizeLinear
pairs before the engine is built. That is what this does, using onnxruntime's static
quantiser with a calibration reader over real in-domain images.

The calibration image source is a parameter, not a constant, because *which* images you
calibrate on is itself an experiment: in-domain and out-of-domain calibration give
measurably different accuracy at identical speed.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from .preprocess import preprocess


class ImageFolderReader(CalibrationDataReader):
    """Feeds preprocessed images to the ORT calibrator, one batch at a time."""

    def __init__(self, image_dir, n_images, imgsz, input_name="images", batch=1):
        exts = (".jpg", ".jpeg", ".png")
        files = [p for p in sorted(Path(image_dir).rglob("*"))
                 if p.suffix.lower() in exts and not p.name.startswith("._")]
        if not files:
            raise SystemExit(f"no calibration images under {image_dir}")
        self.files = files[:n_images]
        self.imgsz = imgsz
        self.input_name = input_name
        self.batch = batch
        self._iter = None
        print(f"calibration set: {len(self.files)} images from {image_dir}")

    def _generate(self):
        buf = []
        for p in self.files:
            arr = preprocess(p, self.imgsz)
            if arr is None:
                continue
            buf.append(arr)
            if len(buf) == self.batch:
                yield {self.input_name: np.ascontiguousarray(np.stack(buf))}
                buf = []
        if buf:
            yield {self.input_name: np.ascontiguousarray(np.stack(buf))}

    def get_next(self):
        if self._iter is None:
            self._iter = self._generate()
        return next(self._iter, None)

    def rewind(self):
        self._iter = None


def main():
    ap = argparse.ArgumentParser(description="FP32 ONNX -> INT8 Q/DQ ONNX")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--calib-n", type=int, default=512)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--method", default="entropy", choices=["entropy", "minmax", "percentile"])
    ap.add_argument("--per-channel", action="store_true", default=True)
    ap.add_argument("--keep-io-fp", action="store_true", default=True,
                    help="leave the graph's own inputs/outputs in float")
    ap.add_argument("--exclude-nodes", nargs="*", default=None,
                    help="ONNX node names to leave in float")
    ap.add_argument("--exclude-first-conv", action="store_true", default=False,
                    help="leave the stem convolution in float. TensorRT has no INT8 "
                         "tactic for a 3-channel input convolution, so quantising the "
                         "stem makes the whole engine unbuildable; keeping the first "
                         "(and often last) layer at higher precision is standard anyway, "
                         "because the stem sees raw pixels and is the most "
                         "quantisation-sensitive layer in the network.")
    a = ap.parse_args()

    src = Path(a.onnx)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # ORT's quantiser wants inferred shapes and folded constants first
    prepped = out.with_name(out.stem + "_prepped.onnx")
    print("pre-processing graph (shape inference + constant folding)...")
    try:
        quant_pre_process(str(src), str(prepped), skip_symbolic_shape=False)
    except Exception as e:
        # ORT's symbolic shape inference trips over some dynamo-exported graphs; the
        # static pass is enough here because the quantiser only needs concrete shapes.
        print(f"  symbolic shape inference failed ({type(e).__name__}); "
              f"retrying with skip_symbolic_shape=True")
        quant_pre_process(str(src), str(prepped), skip_symbolic_shape=True)

    pre_graph = onnx.load(str(prepped), load_external_data=False).graph
    name = pre_graph.input[0].name

    exclude = list(a.exclude_nodes or [])
    if a.exclude_first_conv:
        convs = [n.name for n in pre_graph.node if n.op_type == "Conv"]
        if convs:
            exclude.append(convs[0])
            print(f"leaving the stem convolution {convs[0]!r} in float")
    reader = ImageFolderReader(a.calib_dir, a.calib_n, a.imgsz, name, a.batch)
    method = {"entropy": CalibrationMethod.Entropy,
              "minmax": CalibrationMethod.MinMax,
              "percentile": CalibrationMethod.Percentile}[a.method]

    print(f"quantising with {a.method} calibration, per_channel={a.per_channel}...")
    quantize_static(
        model_input=str(prepped),
        model_output=str(out),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=a.per_channel,
        calibrate_method=method,
        nodes_to_exclude=exclude or None,
        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            # onnxruntime quantises conv bias to INT32 by default. TensorRT 11 rejects an
            # INT32 DequantizeLinear outright ("must have type FP8, FP4, Int4, Int8 or
            # UInt8"), so the bias stays in float and only weights/activations are
            # quantised - which is what TensorRT expects from a Q/DQ graph anyway.
            "QuantizeBias": False,
        },
    )
    m = onnx.load(str(out), load_external_data=False)
    n_q = sum(1 for n in m.graph.node if n.op_type == "QuantizeLinear")
    n_dq = sum(1 for n in m.graph.node if n.op_type == "DequantizeLinear")
    size = out.stat().st_size / 1e6
    print(f"wrote {out} ({size:.1f} MB) with {n_q} QuantizeLinear / {n_dq} DequantizeLinear nodes")
    if n_q == 0:
        raise SystemExit("no Q/DQ nodes were inserted - TensorRT 11 would build this as FP32")


if __name__ == "__main__":
    main()
