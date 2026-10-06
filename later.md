# later.md — deliberately not done, with the reason

- [ ] **Calibration-domain experiment.** Quantise with out-of-domain frames (SportsMOT)
      and compare against the in-domain VisDrone calibration at identical speed. The code
      takes `--calib-dir` precisely so this is a one-line experiment. Skipped tonight
      because onnxruntime's entropy calibration runs on CPU here (its CUDA provider needs
      CUDA 13, this box has 12.8) and took ~17 min at 128 images while two trainings were
      competing for cores.
- [ ] **Calibration-size sweep** (128 / 512 / 2048 images), same reason.
- [ ] **min-max vs entropy calibration.** A fallback path is written and was armed; the
      entropy run finished first, so min-max never ran.
- [ ] **QAT** via nvidia-modelopt.
- [ ] **Structured pruning + fine-tune** (`src/compress/prune.py` is stubbed in the plan,
      not written).
- [ ] **Layer-level profiling** with `IProfiler`, and `nsys` traces — `nsys` is not
      installed and needs a manual NVIDIA download.
- [ ] **End-to-end pipeline timing** (decode → preprocess → infer → NMS → track) with
      per-stage breakdown. `src/bench/multistream.py` covers the concurrency half.
- [ ] **Quantise the *tracking* detector** (yolo26n) and measure what it costs HOTA.
      `outputs/engines/yolo26n.onnx` exists in the tracker repo; the ultralytics engine
      export timed out at 600 s under GPU contention.
