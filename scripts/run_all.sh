#!/usr/bin/env bash
# Full edge benchmark: export -> engines -> latency -> accuracy -> Pareto.
# Pin to a GPU with nothing else on it; a shared GPU makes every number meaningless.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
GPU=${GPU:-1}
DET=${DET:-../cv-tiny-object-detector}
CKPT=${CKPT:-$DET/outputs/runs/a2_tal_ciou/last.pt}
IMGSZ=${IMGSZ:-640}
CALIB=${CALIB:-}            # directory of in-domain images for INT8
mkdir -p outputs/{engines,results,figures}

echo "== environment"
CUDA_VISIBLE_DEVICES=$GPU $PY -m src.env.check_env

echo "== export ONNX"
( cd "$DET" && CUDA_VISIBLE_DEVICES=$GPU $PY -m src.export_onnx \
    --config configs/base.yaml --ckpt "$(basename "$CKPT" | sed "s|^|outputs/runs/$(basename "$(dirname "$CKPT")")/|")" \
    --out ../cv-p2-edge-optimization-bench/outputs/engines/tinydet.onnx --imgsz "$IMGSZ" ) \
  || echo "export failed - run it manually"

ONNX=outputs/engines/tinydet.onnx

echo "== build engines"
for p in fp32 fp16; do
  CUDA_VISIBLE_DEVICES=$GPU $PY -m src.engines.build_engine --onnx $ONNX \
    --out outputs/engines/tinydet_$p.engine --precision $p --imgsz $IMGSZ
done
if [ -n "$CALIB" ]; then
  CUDA_VISIBLE_DEVICES=$GPU $PY -m src.engines.build_engine --onnx $ONNX \
    --out outputs/engines/tinydet_int8.engine --precision int8 --imgsz $IMGSZ \
    --calib-dir "$CALIB" --calib-n 512
fi

echo "== latency"
rm -f outputs/results/latency.jsonl
CUDA_VISIBLE_DEVICES=$GPU $PY -m src.bench.latency --torch-ckpt "$CKPT" --tag torch_fp32 \
  --detector-repo "$DET" --config "$DET/configs/base.yaml" --out outputs/results/latency.jsonl
CUDA_VISIBLE_DEVICES=$GPU $PY -m src.bench.latency --torch-ckpt "$CKPT" --half --tag torch_fp16 \
  --detector-repo "$DET" --config "$DET/configs/base.yaml" --out outputs/results/latency.jsonl
for p in fp32 fp16 int8; do
  [ -f outputs/engines/tinydet_$p.engine ] || continue
  CUDA_VISIBLE_DEVICES=$GPU $PY -m src.bench.latency --engine outputs/engines/tinydet_$p.engine \
    --tag trt_$p --out outputs/results/latency.jsonl
done

echo "== accuracy"
rm -f outputs/results/accuracy.json
CUDA_VISIBLE_DEVICES=$GPU $PY -m src.bench.accuracy --torch-ckpt "$CKPT" --tag torch_fp32 \
  --detector-repo "$DET" --config "$DET/configs/base.yaml"
for p in fp32 fp16 int8; do
  [ -f outputs/engines/tinydet_$p.engine ] || continue
  CUDA_VISIBLE_DEVICES=$GPU $PY -m src.bench.accuracy --engine outputs/engines/tinydet_$p.engine \
    --tag trt_$p --detector-repo "$DET" --config "$DET/configs/base.yaml"
done

echo "== report"
$PY -m src.report.pareto
