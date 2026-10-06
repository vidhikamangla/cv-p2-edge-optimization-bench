"""Accuracy of any backend, scored with the detector project's own evaluator.

Reusing TinyDet's COCO evaluation (rather than writing a second one) is deliberate:
an accuracy delta between FP32 and INT8 is only meaningful if both are scored by
exactly the same code, including the custom size bins.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description="AP of a TRT engine / checkpoint on VisDrone val")
    ap.add_argument("--engine", default=None)
    ap.add_argument("--torch-ckpt", default=None)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--detector-repo", default="../cv-tiny-object-detector")
    ap.add_argument("--config", default="../cv-tiny-object-detector/configs/base.yaml")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="outputs/results/accuracy.json")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    # Load the edge-side runtime BEFORE evicting this repo's `src` package, because
    # both repos name their package `src` and the detector's modules must win next.
    trt_mod = None
    if a.engine:
        from ..engines.trt_runtime import TRTModule

    repo = Path(a.detector_repo).resolve()
    for mod in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        del sys.modules[mod]
    sys.path.insert(0, str(repo))
    from src import config as C
    from src.data.dataset import VisDroneCache, collate
    from src.eval.coco_eval import build_gt, evaluate_coco
    from src.eval.evaluate import to_coco_dets
    from src.models.decode import decode
    from src.models.detector import make_points
    from src.train import IMAGENET_MEAN, IMAGENET_STD, build_model, normalise

    cfg = C.load(str(repo / "configs/base.yaml"))
    device = torch.device("cuda:0")
    ds = VisDroneCache(cfg.paths.val_cache, aug={}, train=False, subset=a.limit)
    gt_path = Path(cfg.paths.val_cache) / "coco_gt.json"
    if not gt_path.exists():
        build_gt(ds, gt_path)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False,
                                     num_workers=8, collate_fn=collate, pin_memory=True)
    mean, std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    model = None
    if a.engine:
        trt_mod = TRTModule(a.engine, device=str(device))
        engine_half = "fp16" in Path(a.engine).name
    else:
        model = build_model(cfg, device).eval()
        ck = torch.load(a.torch_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("ema") or ck["model"], strict=False)
        if a.half:
            model = model.half()

    # Anchor geometry is backend independent, so it is computed once here rather than
    # baked into the exported graph - that is what keeps the ONNX decode-free. The stride
    # set is INFERRED from the number of anchor points the graph emits, so a model with a
    # stride-4 level is handled without being told: at 640px, strides (8,16,32) give 8 400
    # points and (4,8,16,32) give 34 000. Hard-coding this is how a P2 model silently
    # decodes against the wrong grid and scores near zero.
    imgsz = a.imgsz
    def _probe_n():
        if trt_mod is not None:
            x = torch.zeros(1, 3, imgsz, imgsz, device=device,
                            dtype=torch.float16 if engine_half else torch.float32)
            return int(trt_mod(x)["cls"].shape[1])
        with torch.no_grad():
            return int(model(torch.zeros(1, 3, imgsz, imgsz, device=device,
                                         dtype=torch.float16 if a.half else torch.float32))["cls"].shape[1])
    n_points = _probe_n()
    candidates = [(8, 16, 32), (4, 8, 16, 32), (8, 16, 32, 64)]
    strides = next((c for c in candidates
                    if sum((imgsz // s) ** 2 for s in c) == n_points), None)
    if strides is None:
        raise SystemExit(f"cannot infer the stride set from {n_points} anchor points at {imgsz}px")
    print(f"{n_points} anchor points -> strides {strides}")
    shapes = [(imgsz // s, imgsz // s) for s in strides]
    points, stride_pp = make_points(shapes, strides, device)

    dets, n_img, t_total = [], 0, 0.0
    with torch.no_grad():
        for batch in dl:
            img = batch["img"].to(device, non_blocking=True)
            x = normalise(img, mean, std)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            if trt_mod is not None:
                out_t = trt_mod(x.half() if engine_half else x)
                cls = out_t["cls"].float()
                # the exported graph emits softplus(reg); scaling to pixels happens here,
                # exactly as TinyDet.forward does, so decode() sees identical inputs
                dist = out_t["dist"].float() * stride_pp[None, :, None]
                out = {"cls": cls, "dist": dist, "points": points, "stride": stride_pp}
            else:
                out = model(x.half() if a.half else x)
                out = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
            torch.cuda.synchronize(); t_total += time.perf_counter() - t0
            res = decode(out, conf=float(cfg.eval.conf), iou=float(cfg.eval.iou),
                         max_det=int(cfg.eval.max_det))
            dets += to_coco_dets(res, batch["index"].tolist())
            n_img += img.shape[0]

    metrics = evaluate_coco(str(gt_path), dets)
    metrics["ms_per_img"] = round(1000 * t_total / max(1, n_img), 2)
    metrics["n_images"] = n_img
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    allm = json.loads(out_path.read_text()) if out_path.exists() else {}
    allm[a.tag] = metrics
    out_path.write_text(json.dumps(allm, indent=2))
    print(a.tag, json.dumps({k: round(v, 4) if isinstance(v, float) else v
                             for k, v in metrics.items()}, indent=2))


if __name__ == "__main__":
    main()
