"""Latency and throughput, measured with CUDA events.

Rules this file enforces, because getting them wrong is how most published speedups
become fiction:
  * warm up before timing (first iterations include autotuning and allocation)
  * time with CUDA events, not wall clock around an async launch
  * synchronise before reading the clock
  * report p50/p95/p99, not just a mean - tail latency is what a video pipeline feels
  * record the GPU's clocks and whether anything else was resident, because a shared
    GPU makes any number meaningless
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch


def gpu_state(index=0):
    try:
        q = ("clocks.sm,clocks.max.sm,temperature.gpu,"
             "utilization.gpu,memory.used,memory.total")
        out = subprocess.run(
            ["nvidia-smi", f"--id={index}", f"--query-gpu={q}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip().split(", ")
        keys = ["sm_clock_mhz", "sm_clock_max_mhz", "temp_c",
                "util_pct", "mem_used_mb", "mem_total_mb"]
        return {k: int(float(v)) for k, v in zip(keys, out)}
    except Exception:
        return {}


@torch.no_grad()
def measure(run_fn, shape, device, warmup=100, iters=500, dtype=torch.float32):
    x = torch.randn(*shape, device=device, dtype=dtype)
    for _ in range(warmup):
        run_fn(x)
    torch.cuda.synchronize(device)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        run_fn(x)
        ends[i].record()
    torch.cuda.synchronize(device)

    ms = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)], dtype=np.float64)
    bs = shape[0]
    return {
        "batch": bs,
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "mean_ms": float(ms.mean()),
        "std_ms": float(ms.std()),
        "img_per_s": float(bs * 1000.0 / np.percentile(ms, 50)),
        "ms_per_img": float(np.percentile(ms, 50) / bs),
        "iters": iters,
        "vram_mb": round(torch.cuda.max_memory_allocated(device) / 1e6, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="latency/throughput of an engine or checkpoint")
    ap.add_argument("--engine", default=None, help="TensorRT .engine")
    ap.add_argument("--torch-ckpt", default=None, help="TinyDet checkpoint (eager baseline)")
    ap.add_argument("--onnx", default=None, help="ONNX for onnxruntime baseline")
    ap.add_argument("--detector-repo", default="../cv-tiny-object-detector")
    ap.add_argument("--config", default="../cv-tiny-object-detector/configs/base.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batches", nargs="*", type=int, default=[1, 8])
    ap.add_argument("--half", action="store_true", help="eager fp16 baseline")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda:0")
    torch.cuda.init()          # reset_peak_memory_stats needs a live context first
    label, run_fn, dtype, extra = None, None, torch.float32, {}

    if a.engine:
        from ..engines.trt_runtime import TRTModule
        m = TRTModule(a.engine, device=str(device))
        meta_path = Path(a.engine).with_suffix(".json")
        if meta_path.exists():
            extra = json.loads(meta_path.read_text())
        label = f"TRT-{extra.get('precision', '?')}"
        run_fn = lambda x: m(x)
    elif a.torch_ckpt:
        # Both repos name their package `src`, so importing the detector's modules
        # needs the edge repo's `src.*` evicted from sys.modules first. Everything this
        # function still needs (measure, gpu_state) lives in THIS module and is already
        # bound, so the swap is safe.
        import sys
        for mod in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
            del sys.modules[mod]
        sys.path.insert(0, str(Path(a.detector_repo).resolve()))
        from src import config as C
        from src.train import build_model
        cfg = C.load(a.config)
        model = build_model(cfg, device).eval()
        ck = torch.load(a.torch_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("ema") or ck["model"]
        model.load_state_dict(sd, strict=False)
        if a.half:
            model = model.half(); dtype = torch.float16
        label = "PyTorch-fp16" if a.half else "PyTorch-fp32"
        run_fn = lambda x: model(x)
        extra = {"params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
    elif a.onnx:
        import onnxruntime as ort
        so = ort.SessionOptions()
        sess = ort.InferenceSession(a.onnx, so, providers=["CUDAExecutionProvider"])
        used = sess.get_providers()
        if "CUDAExecutionProvider" not in used:
            # onnxruntime silently falls back to CPU when its CUDA provider cannot load.
            # Reporting that as a GPU number would be a lie, so refuse instead.
            raise SystemExit(
                f"onnxruntime fell back to {used}; CUDAExecutionProvider did not load. "
                "Install an onnxruntime-gpu built against this CUDA major version, or "
                "skip the ORT row rather than publishing a CPU number as GPU.")
        name = sess.get_inputs()[0].name
        label = "ORT-CUDA-fp32"
        run_fn = lambda x: sess.run(None, {name: x.cpu().numpy()})
    else:
        raise SystemExit("need --engine, --torch-ckpt or --onnx")

    try:
        torch.cuda.reset_peak_memory_stats(device)
    except RuntimeError:
        pass

    rows = []
    for bs in a.batches:
        r = measure(run_fn, (bs, 3, a.imgsz, a.imgsz), device,
                    warmup=a.warmup, iters=a.iters, dtype=dtype)
        r.update(tag=a.tag, label=label, imgsz=a.imgsz, **{f"meta_{k}": v for k, v in extra.items()})
        r["gpu"] = gpu_state(0)
        r["gpu_name"] = torch.cuda.get_device_name(0)
        rows.append(r)
        print(f"{label:16s} bs={bs:<3d} p50 {r['p50_ms']:7.2f} ms  p95 {r['p95_ms']:7.2f}  "
              f"{r['img_per_s']:8.1f} img/s  {r['vram_mb']:7.1f} MB")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
