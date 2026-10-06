"""Prove TensorRT works here before anything else is attempted.

Builds a trivial engine end to end, because `import tensorrt` succeeding tells you
nothing about whether the builder can actually produce a plan on this driver.
"""
import json
import platform
from pathlib import Path


def main():
    info = {"python": platform.python_version()}
    import torch
    info["torch"] = torch.__version__
    info["cuda"] = torch.version.cuda
    info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    try:
        import tensorrt as trt
        info["tensorrt"] = trt.__version__
        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        # TensorRT >= 10 dropped EXPLICIT_BATCH: networks are always explicit-batch,
        # and passing the old flag raises AttributeError on 11.x.
        flags = 0
        if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(flags)
        inp = network.add_input("x", trt.float32, (1, 8))
        layer = network.add_activation(inp, trt.ActivationType.RELU)
        layer.get_output(0).name = "y"
        network.mark_output(layer.get_output(0))
        cfg = builder.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 24)
        plan = builder.build_serialized_network(network, cfg)
        info["toy_engine_bytes"] = int(plan.nbytes) if plan is not None else 0
        info["trt_ok"] = plan is not None
        # These moved/renamed across TRT majors; probe instead of assuming.
        for name, attr in (("fp16_supported", "platform_has_fast_fp16"),
                           ("int8_supported", "platform_has_fast_int8")):
            info[name] = bool(getattr(builder, attr)) if hasattr(builder, attr) else None
        for name, flag in (("fp16_supported", "FP16"), ("int8_supported", "INT8")):
            if info.get(name) is None and hasattr(trt, "BuilderFlag"):
                info[name] = hasattr(trt.BuilderFlag, flag)
    except Exception as e:                               # pragma: no cover
        info["trt_ok"] = False
        info["trt_error"] = f"{type(e).__name__}: {e}"
    print(json.dumps(info, indent=2))
    Path("outputs/results").mkdir(parents=True, exist_ok=True)
    Path("outputs/results/env.json").write_text(json.dumps(info, indent=2))
    return 0 if info.get("trt_ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
