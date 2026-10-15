"""TensorRT fp16 backend for the inference server (--inference-backend trt).

A TensorRT engine has its weights compiled in, so every weight update builds a new engine. The build
runs in a child process (it holds the GIL for seconds) and reuses a timing cache saved on disk, so a
rebuild costs ~2-5 s instead of a full kernel search. The server keeps serving the old engine until
the new one arrives. Needs the `tensorrt-cu13` and `onnx` packages, which the default setup does not
install: `uv pip install tensorrt-cu13 onnx`.
"""
import io
import os
import time
from queue import Empty

import torch
import torch.nn as nn

from .neural_network import NUM_INPUT_PLANES, build_net


class _ProbabilityNet(nn.Module):
    """What the server computes: move probabilities and value."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x, output_policy_in_prob=True)


def _build(trt, log, onnx_bytes, cache, min_batch, opt_batch, max_batch):
    builder = trt.Builder(log)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse(onnx_bytes):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    cfg.set_timing_cache(cache, ignore_mismatch=False)
    profile = builder.create_optimization_profile()
    profile.set_shape("x", (min_batch, NUM_INPUT_PLANES, 8, 8), (opt_batch, NUM_INPUT_PLANES, 8, 8),
                      (max_batch, NUM_INPUT_PLANES, 8, 8))
    cfg.add_optimization_profile(profile)
    engine = builder.build_serialized_network(network, cfg)
    if engine is None:
        raise RuntimeError("TensorRT build failed")
    return bytes(engine)


def builder_process(config, request_queue, result_queue, cache_path):
    """Turns state dicts into serialized fp16 engines; always builds the newest one queued."""
    import tensorrt as trt
    torch.set_num_threads(2)
    log = trt.Logger(trt.Logger.ERROR)
    net = build_net(config).cuda().float().eval()
    wrapped = _ProbabilityNet(net)
    dummy = torch.zeros(16, NUM_INPUT_PLANES, 8, 8, device="cuda")
    gpa, actors = config["games_per_actor"], config["num_actors"]
    shapes = (gpa, max(1, actors // 2) * gpa, actors * gpa)
    cache = trt.Builder(log).create_builder_config().create_timing_cache(
        open(cache_path, "rb").read() if os.path.exists(cache_path) else b"")

    while True:
        state_dict = request_queue.get()
        try:
            while True:  # skip to the newest weights
                state_dict = request_queue.get_nowait()
        except Empty:
            pass
        if state_dict is None:
            return
        t0 = time.perf_counter()
        try:
            net.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in state_dict.items()})
            buf = io.BytesIO()
            with torch.no_grad():
                torch.onnx.export(wrapped, (dummy,), buf, input_names=["x"], output_names=["policy", "value"],
                                  dynamic_axes={"x": {0: "n"}, "policy": {0: "n"}, "value": {0: "n"}},
                                  opset_version=17, dynamo=False)
            engine = _build(trt, log, buf.getvalue(), cache, *shapes)
            with open(cache_path + ".tmp", "wb") as f:
                f.write(cache.serialize())
            os.replace(cache_path + ".tmp", cache_path)
            result_queue.put(("ok", engine, time.perf_counter() - t0))
        except Exception as e:  # keep serving the previous engine
            result_queue.put(("error", f"{type(e).__name__}: {e}", time.perf_counter() - t0))


class TrtRunner:
    """Runs a serialized engine on a given CUDA stream, writing into preallocated output buffers."""
    def __init__(self, engine_bytes, max_rows, device):
        import tensorrt as trt
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(engine_bytes)
        self.ctx = self.engine.create_execution_context()
        self.policy = torch.empty(max_rows, self.engine.get_tensor_shape("policy")[1], dtype=torch.float32, device=device)
        self.value = torch.empty(max_rows, 1, dtype=torch.float32, device=device)

    def __call__(self, x, stream):
        """x: (rows, planes, 8, 8) contiguous float32 on the GPU. Returns views of the output buffers."""
        rows = x.shape[0]
        self.ctx.set_input_shape("x", tuple(x.shape))
        self.ctx.set_tensor_address("x", x.data_ptr())
        self.ctx.set_tensor_address("policy", self.policy.data_ptr())
        self.ctx.set_tensor_address("value", self.value.data_ptr())
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return self.policy[:rows], self.value[:rows]
