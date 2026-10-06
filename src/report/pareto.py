"""Turn the measured rows into the two artifacts that carry this project:
a latency-vs-accuracy Pareto plot and a markdown table."""
import argparse
import json
from pathlib import Path


def load(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser(description="build the Pareto plot + results table")
    ap.add_argument("--latency", default="outputs/results/latency.jsonl")
    ap.add_argument("--accuracy", default="outputs/results/accuracy.json")
    ap.add_argument("--out-md", default="outputs/results/edge_table.md")
    ap.add_argument("--out-csv", default="outputs/results/edge_table.csv")
    ap.add_argument("--plot", default="outputs/figures/pareto.png")
    ap.add_argument("--batch", type=int, default=1, help="batch size for the Pareto plot")
    a = ap.parse_args()

    lat = load(a.latency)
    acc = json.loads(Path(a.accuracy).read_text()) if Path(a.accuracy).exists() else {}

    rows = []
    for r in lat:
        tag = r["tag"]
        m = acc.get(tag, {})
        rows.append({
            "tag": tag, "backend": r["label"], "batch": r["batch"],
            "p50_ms": round(r["p50_ms"], 2), "p95_ms": round(r["p95_ms"], 2),
            "ms_per_img": round(r["ms_per_img"], 2),
            "img_per_s": round(r["img_per_s"], 1),
            "vram_mb": r.get("vram_mb"),
            "engine_mb": r.get("meta_engine_mb"),
            "build_s": r.get("meta_build_seconds"),
            "AP": round(100 * m["AP"], 2) if "AP" in m else None,
            "AP_tiny": round(100 * m["AP_tiny"], 2) if "AP_tiny" in m else None,
        })

    base = next((r for r in rows if r["backend"].startswith("TRT-fp32") and r["batch"] == a.batch), None)
    base_ap = base["AP"] if base else None
    base_ms = base["p50_ms"] if base else None
    for r in rows:
        r["dAP_vs_fp32"] = None if (base_ap is None or r["AP"] is None) else round(r["AP"] - base_ap, 2)
        r["speedup_vs_fp32"] = (None if (base_ms is None or r["batch"] != a.batch)
                                else round(base_ms / r["p50_ms"], 2))

    keys = ["tag", "backend", "batch", "p50_ms", "p95_ms", "ms_per_img", "img_per_s",
            "vram_mb", "engine_mb", "build_s", "AP", "AP_tiny", "dAP_vs_fp32", "speedup_vs_fp32"]
    import csv
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    fmt = lambda v: "-" if v is None else str(v)
    lines = ["| " + " | ".join(keys) + " |", "|" + "|".join(["---"] * len(keys)) + "|"]
    for r in sorted(rows, key=lambda r: (r["batch"], r["p50_ms"])):
        lines.append("| " + " | ".join(fmt(r.get(k)) for k in keys) + " |")
    gpu = lat[0].get("gpu_name", "?") if lat else "?"
    lines += ["", f"Measured on {gpu}. p50/p95 from CUDA events over "
                  f"{lat[0]['iters'] if lat else '?'} timed iterations after "
                  f"warmup. Clocks are not locked (no sudo), so std is reported in the raw jsonl."]
    Path(a.out_md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    pts = [r for r in rows if r["batch"] == a.batch and r["AP"] is not None]
    if len(pts) >= 2:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
            # annotate with the tag, not the backend: with two models in the plot
            # "TRT-fp16" appears twice and the labels become ambiguous
            for r in pts:
                ax.scatter(r["p50_ms"], r["AP"], s=90)
                ax.annotate(r["tag"], (r["p50_ms"], r["AP"]),
                            textcoords="offset points", xytext=(7, 4), fontsize=9)
            # mark the Pareto frontier (nothing is both faster and more accurate)
            front = [r for r in pts
                     if not any(o["p50_ms"] < r["p50_ms"] and o["AP"] > r["AP"] for o in pts)]
            front.sort(key=lambda r: r["p50_ms"])
            if len(front) > 1:
                ax.plot([r["p50_ms"] for r in front], [r["AP"] for r in front],
                        "--", color="0.4", lw=1, zorder=0, label="Pareto frontier")
                ax.legend(frameon=False, loc="lower right")
            ax.set_xlabel(f"p50 latency (ms, batch {a.batch})")
            ax.set_ylabel("AP (%) on VisDrone val")
            ax.set_title("Latency vs accuracy")
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(a.plot)
            print(f"plot -> {a.plot}")
        except ImportError:
            pass


if __name__ == "__main__":
    main()
