"""Minimal TensorRT runtime wrapper using torch tensors as I/O buffers.

No pycuda: torch already owns a CUDA context and an allocator, and mixing the two is
a classic source of 'invalid resource handle'. Binding torch tensors directly and
launching on a torch stream keeps everything in one context.
"""
import numpy as np
import tensorrt as trt
import torch

TRT_TO_TORCH = {
    trt.float32: torch.float32,
    trt.float16: torch.float16,
    trt.int32: torch.int32,
    trt.int8: torch.int8,
}


class TRTModule:
    def __init__(self, engine_path, device="cuda:0"):
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise SystemExit(f"could not deserialize {engine_path}")
        self.context = self.engine.create_execution_context()
        self.device = torch.device(device)
        self.input_names, self.output_names = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

    def __call__(self, x):
        x = x.to(self.device).contiguous()
        name_in = self.input_names[0]
        self.context.set_input_shape(name_in, tuple(x.shape))
        self.context.set_tensor_address(name_in, int(x.data_ptr()))
        outs = {}
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = TRT_TO_TORCH[self.engine.get_tensor_dtype(name)]
            buf = torch.empty(shape, dtype=dtype, device=self.device)
            outs[name] = buf
            self.context.set_tensor_address(name, int(buf.data_ptr()))
        stream = torch.cuda.current_stream(self.device)
        self.context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return outs
