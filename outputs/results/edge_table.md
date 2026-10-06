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
