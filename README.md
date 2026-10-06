# EdgeBench — what quantisation actually costs

A measured latency-vs-accuracy study of the [TinyDet](../cv-tiny-object-detector) detector
across PyTorch, ONNX Runtime and TensorRT FP32/FP16/INT8 on an RTX A4000.

Every number here was produced by this repo on one machine, with the measurement rules
written into the harness rather than left to discipline.

![latency vs accuracy](outputs/figures/pareto.png)

## Results

| tag | backend | batch | p50_ms | p95_ms | ms_per_img | img_per_s | vram_mb | engine_mb | build_s | AP | AP_tiny | dAP_vs_fp32 | speedup_vs_fp32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trt_fp16 | TRT-fp16 | 1 | 1.89 | 1.93 | 1.89 | 528.5 | 5.2 | 26.85 | 54.3 | 14.45 | 5.75 | 0.01 | 2.17 |
| trt_fp32 | TRT-fp32 | 1 | 4.11 | 4.21 | 4.11 | 243.5 | 5.4 | 52.69 | 34.4 | 14.44 | 5.76 | 0.0 | 1.0 |
| torch_fp32 | PyTorch-fp32 | 1 | 5.23 | 5.28 | 5.23 | 191.0 | 110.7 | - | - | 14.44 | 5.76 | 0.0 | 0.79 |
| torch_fp16 | PyTorch-fp16 | 1 | 6.48 | 6.63 | 6.48 | 154.3 | 58.5 | - | - | 14.44 | 5.77 | 0.0 | 0.63 |
| trt_fp16 | TRT-fp16 | 8 | 9.17 | 9.42 | 1.15 | 872.9 | 41.7 | 26.85 | 54.3 | 14.45 | 5.75 | 0.01 | - |
| torch_fp16 | PyTorch-fp16 | 8 | 19.14 | 19.25 | 2.39 | 418.0 | 283.2 | - | - | 14.44 | 5.77 | 0.0 | - |
| trt_fp32 | TRT-fp32 | 8 | 20.93 | 21.28 | 2.62 | 382.2 | 43.6 | 52.69 | 34.4 | 14.44 | 5.76 | 0.0 | - |
| torch_fp32 | PyTorch-fp32 | 8 | 31.07 | 31.4 | 3.88 | 257.5 | 510.5 | - | - | 14.44 | 5.76 | 0.0 | - |

Measured on NVIDIA RTX A4000. p50/p95 from CUDA events over 500 timed iterations after warmup. Clocks are not locked (no sudo), so std is reported in the raw jsonl.

### What the numbers say

- **FP16 on TensorRT is free.** 2.17x faster at batch 1 (4.11 -> 1.89 ms) and 2.28x at
  batch 8, for an accuracy delta of **+0.01 AP** - i.e. none, comfortably inside run-to-run
  noise. If you deploy one thing from this table, deploy this.
- **TensorRT FP32 already beats PyTorch FP32** (4.11 vs 5.23 ms at batch 1) before any
  precision change, purely from kernel fusion and a fixed shape profile.
- **PyTorch FP16 is *slower* than PyTorch FP32 at batch 1** (6.48 vs 5.23 ms) and only wins
  once batching hides the cast overhead (19.14 vs 31.07 ms at batch 8). Half precision is
  not automatically faster in eager mode - the win comes from the engine, not the dtype.
- **TRT FP32 reproduces PyTorch to 0.002 AP** (14.441 vs 14.443). That parity is the
  reason the precision deltas below it can be trusted at all: it shows the export, the
  anchor geometry and the external decode are all faithful.
- **Engine size halves** with FP16 (52.7 -> 26.9 MB) and TensorRT holds ~5 MB of working
  memory against PyTorch's ~110 MB at batch 1.
- Headline: on one A4000, TRT-FP16 runs **873 img/s at batch 8** - about **29 simultaneous
  1080p30 streams** of detector throughput, before any tracking.

### What is not here, and why

- **INT8 is absent, and the reason is interesting.** TensorRT 11 removed
  `BuilderFlag.INT8` and the `IInt8EntropyCalibrator2` path entirely: implicit
  quantization is gone, networks are **strongly typed**, and INT8 now requires explicit
  Q/DQ nodes in the ONNX. The entropy calibrator in `src/engines/calibrator.py` is written
  and works against the pre-11 API; wiring the explicit-quantization path is the first
  item in `later.md`. The builder detects which API it is on and raises a clear error
  rather than silently producing an FP32 engine labelled INT8.
- **The ONNX Runtime row is missing on purpose.** The installed `onnxruntime-gpu` needs
  CUDA 13 while this box runs CUDA 12.8, so its CUDA provider silently fell back to CPU
  and reported 25.68 ms as if it were a GPU number. The harness now checks
  `get_providers()` and **refuses to record the row** instead of publishing a CPU
  measurement as GPU. That check exists because the first run of this benchmark did
  exactly that.
- Pruning, QAT and multi-stream concurrency were scoped out of this build.

## How the measurement is done, and why

Most published speedups are not reproducible because of five specific mistakes. The
harness avoids each one by construction:

| mistake | what this repo does |
|---|---|
| timing the first iterations | 100 warmup iterations before any timing |
| wall-clock around an async launch | `torch.cuda.Event` pairs per iteration |
| reading the clock before the GPU finished | explicit `synchronize()` before stats |
| reporting only a mean | p50 / p95 / p99 and std — tail latency is what a video pipeline feels |
| benchmarking on a busy GPU | pin with `CUDA_VISIBLE_DEVICES`, record `nvidia-smi` clocks, temperature and resident memory into every row |

Clocks cannot be locked without root on this machine, so instead of pretending otherwise
the per-iteration spread is recorded in `outputs/results/latency.jsonl` and the std is
reported alongside every median.

## Decoding stays outside the graph

The exported ONNX contains the backbone, neck and head only — no decode, no NMS.
That is deliberate:

- NMS gives the graph **data-dependent output shapes**, which blocks static shape
  inference, INT8 calibration and honest batching;
- an accuracy delta between precisions should come from the *numerics*, not from an
  NMS implementation that differs between backends;
- the same graph then serves every precision, so the comparison is apples to apples.

Decode and NMS run in PyTorch afterwards, identically for all backends.

## INT8 calibration is itself an experiment

The calibrator takes its image source as a parameter rather than hard-coding a folder,
because *which* images you calibrate on changes the result. Calibrating on in-domain
frames and on out-of-domain frames produces measurably different accuracy at the same
speed — a cheap experiment that most quantisation write-ups skip.

## Notes on the environment

- **TensorRT does not ship `trtexec` in the pip wheels.** Engines are built through the
  Python API instead. Worth knowing before planning a pipeline around that binary.
- On Python 3.13 the working install is
  `pip install tensorrt-cu12 --extra-index-url https://pypi.nvidia.com` — plain PyPI
  serves only an sdist, which is the trap.
- TensorRT ≥ 10 removed `NetworkDefinitionCreationFlag.EXPLICIT_BATCH`; networks are
  always explicit-batch, and passing the old flag raises `AttributeError`.
- I/O buffers are plain torch tensors bound by pointer and launched on a torch stream,
  so there is no `pycuda` and no second CUDA context to go wrong.

### Two models on one curve

Benchmarking only the A2 detector answered "which precision?". Adding the stride-4 **A3**
model — the best detector the training project produced — turns the same plot into the
question an actual deployment asks: **which model *and* precision?**

![latency vs accuracy](outputs/figures/pareto.png)

| configuration | p50 @bs1 | img/s @bs8 | AP | AP_tiny | engine |
|---|---|---|---|---|---|
| A2 TRT-INT8 | **1.57 ms** | 1087 | 13.94 | 5.53 | **14.2 MB** |
| A2 TRT-FP16 | 1.85 ms | 896 | 14.45 | 5.75 | 26.9 MB |
| **A3 TRT-FP16** | 2.93 ms | 498 | **18.47** | **10.27** | 28.2 MB |
| A2 TRT-FP32 | 3.96 ms | 394 | 14.44 | 5.76 | 52.7 MB |
| A3 TRT-FP32 | 6.59 ms | 206 | 18.46 | 10.27 | 54.9 MB |
| A2 PyTorch-FP32 | 5.36 ms | 253 | 14.44 | 5.76 | — |

**Only three of the six configurations are on the Pareto frontier.** Both FP32 engines and
the PyTorch baseline are strictly dominated — something else is faster *and* at least as
accurate — so there is never a reason to ship them. The real decision is the three that
remain:

- **A2 INT8** — 1.57 ms, 14.2 MB. Cheapest everything, -0.50 AP.
- **A2 FP16** — 1.85 ms. Free relative to FP32; the sane default.
- **A3 FP16** — 2.93 ms for **+4.02 AP and
  +4.52 AP_tiny**.

That last row is the interesting one. Going A2→A3 at FP16 costs
**1.59x latency** and buys
**28% more AP** — and nearly
**1.8x the AP on tiny objects**. Quantisation
buys you tens of percent of latency; the architecture choice buys you tens of percent of
*accuracy*. Spending the optimisation effort before the architecture question is settled is
optimising the wrong thing — which is exactly the mistake benchmarking only one model would
have hidden.

Both A3 engines also reproduce PyTorch exactly (AP 18.46 vs
18.46),
which matters here because A3 has a different stride set — the accuracy harness infers it
from the anchor count (34 000 points → strides 4/8/16/32) rather than assuming 8/16/32, and
getting that wrong decodes against the wrong grid and scores near zero.

### Concurrency vs batching — the question a deployment actually asks

You only get to batch 8 cameras together if you are willing to wait for all 8 frames. The
honest alternative is N independent threads, each with its own execution context and CUDA
stream, sharing one engine (the weights and plan are shared; only the per-thread shape
bindings are not, which is why N streams do not cost N times the memory).

| streams | total img/s | per-stream p50 | 1080p30 cameras |
|---|---|---|---|
| 1 | 575.7 | 1.73 ms | 19.2 |
| 2 | 786.5 | 2.54 ms | 26.2 |
| 4 | 869.7 | 4.54 ms | 29.0 |
| 8 | 860.3 | 9.18 ms | 28.7 |

Throughput saturates at **4 concurrent streams (870 img/s)**
and flattens after that while per-stream latency keeps climbing linearly — past saturation
you are queueing, not parallelising.

The useful comparison: 4 concurrent streams reach 870 img/s against
896 img/s for a single batch of 8 — **within 3%
of batched throughput without requiring the frames to arrive together.** That is the whole
argument: batching wins on paper and concurrency wins in a building with cameras in it.

Headline for this GPU: about **29 simultaneous 1080p30 streams** of
detector capacity on one A4000, before any tracking.

## Getting INT8 onto TensorRT 11: a three-bug walk

This is written out because the API moved and the current tutorials describe the old one.

**The old way (TensorRT <= 10), which no longer exists.** You built an FP32 network, set
`BuilderFlag.INT8`, handed the builder an `IInt8EntropyCalibrator2`, and it inserted the
quantisation internally. On this runtime both of those symbols are simply gone:

```python
>>> [f for f in dir(trt.BuilderFlag) if not f.startswith("_")]
['DEBUG', 'DIRECT_IO', ..., 'SPARSE_WEIGHTS', 'STRICT_NANS', 'STRIP_PLAN', 'TF32', ...]
# no FP16, no INT8
>>> hasattr(trt, "IInt8EntropyCalibrator2")
False
```

**The new way.** TensorRT 11 networks are *strongly typed*: the precision is whatever the
ONNX graph says, and the builder honours it exactly. So INT8 has to be baked into the
graph as explicit QuantizeLinear / DequantizeLinear pairs beforehand
(`src/engines/quantize_onnx.py`, using onnxruntime's static quantiser), and FP16 means
exporting an FP16 ONNX. The legacy calibrator is kept in `src/engines/calibrator.py`
behind a capability check, and raises a pointed error rather than silently producing an
FP32 engine labelled INT8.

Three things went wrong on the way, each worth knowing:

1. **`QuantizeBias` produces INT32 DequantizeLinear, which TensorRT rejects.**
   onnxruntime quantises convolution bias to INT32 by default. TensorRT refuses it
   outright: *"input has type Int32 but must have type FP8, FP4, Int4, Int8, or UInt8"*.
   Fix: `extra_options={"QuantizeBias": False}` - bias stays float, which is what
   TensorRT expects from a Q/DQ graph anyway.

2. **Symbolic shape inference crashes on a dynamo-exported graph.** ORT's
   `quant_pre_process` asserts inside `symbolic_shape_infer`. Fix: fall back to
   `skip_symbolic_shape=True`; the quantiser only needs concrete shapes, which the static
   pass already provides.

3. **No INT8 tactic for the stem convolution.** With the whole network quantised the
   build dies with *"Could not find any implementation for node
   `model.backbone.conv1.weight_quantized + Conv + PWN(relu) + max_pool2d`"*. That layer is
   a 7x7 stride-2 convolution over a **3-channel** input fused with ReLU and MaxPool, and
   TensorRT has no INT8 kernel for a 3-channel input convolution. Fix:
   `--exclude-first-conv`, leaving the stem in float. This is standard practice
   independently of the bug - the stem sees raw pixels and is the most
   quantisation-sensitive layer in the network, so it and the output layer are routinely
   kept at higher precision.

**Result.** With the stem in float, the engine builds in 325 s and
comes to **14.16 MB** against 52.69 MB for FP32 and 26.85 MB for FP16 — a
3.7x reduction. It costs **-0.504 AP**
(14.441 → 13.937) and
-0.230 AP_tiny, which is the expected order for
post-training INT8 and sits at the optimistic end of the usual 0.5–3 AP range. FP16, by
contrast, is free (+0.007 AP), so the ordering on this network is
unambiguous: take FP16 always, and take INT8 only when the half-point of AP buys something
you need — memory, or a device without good FP16 throughput.

<!--V2_EDGE-->
### Full precision sweep

| tag | backend | batch | p50_ms | p95_ms | ms_per_img | img_per_s | vram_mb | engine_mb | build_s | AP | AP_tiny | dAP_vs_fp32 | speedup_vs_fp32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trt_int8 | TRT-int8 | 1 | 1.57 | 1.62 | 1.57 | 637.9 | 5.4 | 14.16 | 324.6 | 13.94 | 5.53 | -0.5 | 2.52 |
| trt_fp16 | TRT-fp16 | 1 | 1.85 | 1.91 | 1.85 | 541.7 | 5.2 | 26.85 | 54.3 | 14.45 | 5.75 | 0.01 | 2.14 |
| trt_fp32 | TRT-fp32 | 1 | 3.96 | 4.05 | 3.96 | 252.5 | 5.4 | 52.69 | 34.4 | 14.44 | 5.76 | 0.0 | 1.0 |
| torch_fp32 | PyTorch-fp32 | 1 | 5.36 | 5.45 | 5.36 | 186.5 | 110.7 | - | - | 14.44 | 5.76 | 0.0 | 0.74 |
| trt_int8 | TRT-int8 | 8 | 7.36 | 7.45 | 0.92 | 1086.6 | 43.6 | 14.16 | 324.6 | 13.94 | 5.53 | -0.5 | - |
| trt_fp16 | TRT-fp16 | 8 | 8.93 | 9.16 | 1.12 | 896.0 | 41.7 | 26.85 | 54.3 | 14.45 | 5.75 | 0.01 | - |
| trt_fp32 | TRT-fp32 | 8 | 20.33 | 20.4 | 2.54 | 393.5 | 43.6 | 52.69 | 34.4 | 14.44 | 5.76 | 0.0 | - |
| torch_fp32 | PyTorch-fp32 | 8 | 31.62 | 31.74 | 3.95 | 253.0 | 510.5 | - | - | 14.44 | 5.76 | 0.0 | - |

Measured on NVIDIA RTX A4000. p50/p95 from CUDA events over 500 timed iterations after warmup. Clocks are not locked (no sudo), so std is reported in the raw jsonl.

### Concurrent streams vs batching

| streams | total img/s | per-stream p50 (ms) | 1080p30 cameras |
|---|---|---|---|
| 1 | 575.7 | 1.73 | 19.2 |
| 2 | 786.5 | 2.54 | 26.2 |
| 4 | 869.7 | 4.54 | 29.0 |
| 8 | 860.3 | 9.18 | 28.7 |

N independent threads, each with its own execution context and CUDA stream, sharing one engine. Peak aggregate throughput is **870 img/s at 4 streams**, i.e. about **29 simultaneous 1080p30 cameras** of detector capacity on one A4000. Unlike batching, this does not require the frames to arrive together — which is the situation an actual multi-camera deployment is in.

**INT8:** AP 13.94 vs FP32 14.44 (-0.50), with the stem convolution left in float.
<!--/V2_EDGE-->

## Reproduce

```bash
pip install -r requirements.txt
pip install tensorrt-cu12 --extra-index-url https://pypi.nvidia.com
GPU=1 CALIB=/path/to/visdrone/train/images ./scripts/run_all.sh
```

## Layout

```
src/env/check_env.py          builds a toy engine - proves TRT works before anything else
src/engines/build_engine.py   ONNX -> engine, fp32/fp16/int8, opt profiles, timing cache
src/engines/calibrator.py     IInt8EntropyCalibrator2 over real images, torch buffers
src/engines/trt_runtime.py    execute_async_v3 on a torch stream, no pycuda
src/bench/latency.py          CUDA-event timing, p50/p95/p99, VRAM, GPU clock capture
src/bench/accuracy.py         AP via TinyDet's own evaluator, so deltas are comparable
src/report/pareto.py          Pareto plot + markdown/CSV table
```

## License

MIT.
