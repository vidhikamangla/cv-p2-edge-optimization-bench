"""Concurrency: N independent streams against one engine, versus one batch of N.

This is the question a deployment actually asks. You do not get to batch 8 cameras
together unless you are willing to wait for all 8 frames, so the honest comparison is:

  * **batched**  - one context, one batch of N. Best throughput, worst per-stream latency,
                   and it only works if the frames arrive together.
  * **concurrent** - N threads, N execution contexts, N CUDA streams, one engine. Each
                   stream keeps its own latency, and the GPU interleaves them.

An execution *context* is per-thread state (it owns the shape bindings), so each thread
gets its own; the *engine* - the weights and the plan - is shared, which is why N streams
do not cost N times the memory.
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

from ..engines.trt_runtime import TRT_TO_TORCH


class StreamWorker(threading.Thread):
    def __init__(self, engine, device, imgsz, iters, warmup, barrier, results, idx):
        super().__init__(daemon=True)
        self.engine = engine
        self.device = device
        self.imgsz = imgsz
        self.iters = iters
        self.warmup = warmup
        self.barrier = barrier
        self.results = results
        self.idx = idx

    def run(self):
        torch.cuda.set_device(self.device)
        context = self.engine.create_execution_context()
        stream = torch.cuda.Stream(device=self.device)
        names_in, names_out = [], []
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            (names_in if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
             else names_out).append(n)

        dtype_in = TRT_TO_TORCH[self.engine.get_tensor_dtype(names_in[0])]
        x = torch.randn(1, 3, self.imgsz, self.imgsz, device=self.device, dtype=dtype_in)
        context.set_input_shape(names_in[0], tuple(x.shape))
        context.set_tensor_address(names_in[0], int(x.data_ptr()))
        bufs = {}
        for n in names_out:
            shape = tuple(context.get_tensor_shape(n))
            bufs[n] = torch.empty(shape, dtype=TRT_TO_TORCH[self.engine.get_tensor_dtype(n)],
                                  device=self.device)
            context.set_tensor_address(n, int(bufs[n].data_ptr()))

        def one():
            with torch.cuda.stream(stream):
                context.execute_async_v3(stream.cuda_stream)
            stream.synchronize()

        for _ in range(self.warmup):
            one()
        self.barrier.wait()                      # start all threads together
        t0 = time.perf_counter()
        lat = np.empty(self.iters)
        for i in range(self.iters):
            s = time.perf_counter()
            one()
            lat[i] = (time.perf_counter() - s) * 1000.0
        total = time.perf_counter() - t0
        self.results[self.idx] = {
            "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)),
            "img_per_s": self.iters / total,
        }


def main():
    ap = argparse.ArgumentParser(description="concurrent streams vs batching")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--streams", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--fps-per-stream", type=float, default=30.0,
                    help="frame rate a single camera needs, for the headline number")
    ap.add_argument("--out", default="outputs/results/multistream.jsonl")
    a = ap.parse_args()

    device = torch.device("cuda:0")
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(Path(a.engine).read_bytes())
    if engine is None:
        raise SystemExit(f"could not deserialize {a.engine}")

    rows = []
    for n in a.streams:
        results = [None] * n
        barrier = threading.Barrier(n)
        workers = [StreamWorker(engine, device, a.imgsz, a.iters, a.warmup, barrier, results, i)
                   for i in range(n)]
        t0 = time.perf_counter()
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        wall = time.perf_counter() - t0
        agg = sum(r["img_per_s"] for r in results)
        row = {"mode": "concurrent", "streams": n,
               "total_img_per_s": agg,
               "per_stream_img_per_s": agg / n,
               "per_stream_p50_ms": float(np.mean([r["p50_ms"] for r in results])),
               "per_stream_p95_ms": float(np.mean([r["p95_ms"] for r in results])),
               "wall_s": wall,
               "streams_at_fps": agg / a.fps_per_stream,
               "engine": a.engine}
        rows.append(row)
        print(f"concurrent x{n:<2d}  total {agg:8.1f} img/s   per-stream p50 "
              f"{row['per_stream_p50_ms']:6.2f} ms   -> {row['streams_at_fps']:.1f} "
              f"cameras @ {a.fps_per_stream:g} fps")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
