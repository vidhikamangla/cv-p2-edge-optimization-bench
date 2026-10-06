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
