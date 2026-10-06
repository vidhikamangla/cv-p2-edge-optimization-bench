"""Build TensorRT engines from ONNX at a chosen precision.

Uses the TensorRT Python API rather than `trtexec`, because the pip wheels do not ship
`trtexec` at all - a detail worth knowing before planning a deployment pipeline around it.
"""
import argparse
import json
import time
from pathlib import Path

import tensorrt as trt


def _has_precision_flags():
    """TensorRT 11 removed BuilderFlag.FP16/INT8.

    Up to TRT 10 you built an FP32 network and asked the builder to use FP16/INT8
    kernels where it saw fit ("implicit" precision). TRT 11 switched to STRONGLY_TYPED
    networks: the precision is whatever the ONNX graph says it is, and the builder
    honours it exactly. So on 11.x the way to get an FP16 engine is to hand it an FP16
    ONNX, and INT8 requires explicit Q/DQ nodes in the graph rather than a calibrator.
    """
    return hasattr(trt.BuilderFlag, "FP16")


def _network_flags(strongly_typed=False):
    """TRT >= 10 dropped EXPLICIT_BATCH; networks are always explicit-batch."""
    f = trt.NetworkDefinitionCreationFlag
    flags = (1 << int(f.EXPLICIT_BATCH)) if hasattr(f, "EXPLICIT_BATCH") else 0
    if strongly_typed and hasattr(f, "STRONGLY_TYPED"):
        flags |= 1 << int(f.STRONGLY_TYPED)
    return flags


def build(onnx_path, out_path, precision="fp16", min_bs=1, opt_bs=8, max_bs=16,
          imgsz=640, workspace_gb=4, calibrator=None, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # On TRT 11 there are no precision flags: build strongly typed and let the ONNX
    # dtypes decide. The caller is responsible for supplying an FP16/QDQ ONNX.
    strongly_typed = not _has_precision_flags() and precision != "fp32"
    network = builder.create_network(_network_flags(strongly_typed))
    parser = trt.OnnxParser(network, logger)
    data = Path(onnx_path).read_bytes()
    if not parser.parse(data):
        msgs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise SystemExit("ONNX parse failed:\n" + "\n".join(msgs))

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb) << 30)

    if precision == "fp16":
        if _has_precision_flags():
            cfg.set_flag(trt.BuilderFlag.FP16)
        # else: strongly typed - the ONNX is already fp16
    elif precision == "int8":
        if _has_precision_flags():
            cfg.set_flag(trt.BuilderFlag.INT8)
            cfg.set_flag(trt.BuilderFlag.FP16)    # fp16 fallback for unquantised layers
            if calibrator is not None:
                cfg.int8_calibrator = calibrator
        elif calibrator is not None:
            raise SystemExit(
                "TensorRT >= 11 removed the implicit INT8 calibrator path. "
                "Quantise the ONNX to explicit Q/DQ first (e.g. onnxruntime static "
                "quantization), then build it here as a strongly typed network.")
    elif precision != "fp32":
        raise ValueError(precision)

    inp = network.get_input(0)
    profile = builder.create_optimization_profile()
    profile.set_shape(inp.name, (min_bs, 3, imgsz, imgsz),
                      (opt_bs, 3, imgsz, imgsz), (max_bs, 3, imgsz, imgsz))
    cfg.add_optimization_profile(profile)
    if calibrator is not None and precision == "int8":
        cfg.set_calibration_profile(profile)

    # A timing cache makes repeated builds comparable and much faster
    cache_path = Path(out_path).with_suffix(".timing")
    if cache_path.exists():
        cache = cfg.create_timing_cache(cache_path.read_bytes())
    else:
        cache = cfg.create_timing_cache(b"")
    cfg.set_timing_cache(cache, ignore_mismatch=False)

    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, cfg)
    build_s = time.perf_counter() - t0
    if plan is None:
        raise SystemExit(f"engine build failed for precision={precision}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(plan))
    cache_path.write_bytes(bytes(cfg.get_timing_cache().serialize()))
    meta = {"onnx": str(onnx_path), "engine": str(out), "precision": precision,
            "strongly_typed": strongly_typed, "trt": trt.__version__,
            "imgsz": imgsz, "min_bs": min_bs, "opt_bs": opt_bs, "max_bs": max_bs,
            "build_seconds": round(build_s, 1), "engine_mb": round(out.stat().st_size / 1e6, 2)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return meta


def main():
    ap = argparse.ArgumentParser(description="ONNX -> TensorRT engine")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "int8"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--min-bs", type=int, default=1)
    ap.add_argument("--opt-bs", type=int, default=8)
    ap.add_argument("--max-bs", type=int, default=16)
    ap.add_argument("--calib-dir", default=None, help="images for INT8 calibration")
    ap.add_argument("--calib-n", type=int, default=512)
    ap.add_argument("--calib-cache", default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    calib = None
    if a.precision == "int8":
        # An explicitly quantised graph carries its scales in QuantizeLinear nodes and
        # needs no calibrator; only the legacy implicit path does.
        import onnx
        g = onnx.load(a.onnx, load_external_data=False).graph
        n_q = sum(1 for n in g.node if n.op_type == "QuantizeLinear")
        if n_q:
            print(f"ONNX already carries {n_q} QuantizeLinear nodes - building the "
                  f"explicitly quantised graph, no calibrator needed")
        elif not a.calib_dir:
            raise SystemExit(
                "INT8 needs either an already-quantised Q/DQ ONNX (see "
                "src/engines/quantize_onnx.py) or --calib-dir for the legacy "
                "TensorRT<=10 calibrator path")
        else:
            from .calibrator import EntropyCalibrator
            calib = EntropyCalibrator(a.calib_dir, a.calib_n, a.imgsz,
                                      a.calib_cache or str(Path(a.out).with_suffix(".calib")))
    build(a.onnx, a.out, a.precision, a.min_bs, a.opt_bs, a.max_bs, a.imgsz,
          calibrator=calib, verbose=a.verbose)


if __name__ == "__main__":
    main()
