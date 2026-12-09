"""TensorRT fp16 backend for the inference server (--inference-backend trt).

Builds a refittable fp16 engine once at startup (using a timing cache on disk), then updates
weights in-place via OnnxParserRefitter (~70 ms) from ONNX bytes exported on CPU in a background
process — avoiding multi-second GPU rebuild stalls during training.

Outputs raw fp16 policy logits (skipping the 4672-wide softmax on GPU; Rust computes softmax over
only the legal moves, which is mathematically identical and avoids fp16 underflow).
"""
import io
import os
import time
from queue import Empty

import torch
import torch.nn as nn

from .checkpoint_manager import clean_state_dict
from .neural_network import NUM_INPUT_PLANES, build_net


class _LogitsNet(nn.Module):
    """What the server computes: raw policy logits and value."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x, return_logits=True)


def compute_trt_opt_batch(config):
    """Choose the TensorRT optimization-profile batch size to stay L2-resident on the GPU."""
    gpa, actors = config["games_per_actor"], config["num_actors"]
    max_batch = actors * gpa
    override = config.get("trt_opt_batch")
    if override:
        return max(gpa, min(max_batch, int(override)))
    # Keep ~2 activation tensors (current + residual) inside L2 (~36 MB target on 72 MB RTX 4090 L2)
    width = config.get("tf_dim", 128) if config.get("arch") == "transformer" else config["num_filters"]
    bytes_per_pos = max(1, width * 64 * 2)  # fp16 activations
    target_actors = max(1, min(actors, (36_000_000 // bytes_per_pos) // max(1, gpa)))
    # With depth>=2 pipelining we never want opt_batch == max_batch when num_actors >= 2
    if actors >= 2:
        target_actors = min(target_actors, max(1, actors // 2))
    return target_actors * gpa


def _export_onnx(wrapped_cpu, dummy_cpu):
    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            wrapped_cpu,
            (dummy_cpu,),
            buf,
            input_names=["x"],
            output_names=["policy", "value"],
            dynamic_axes={"x": {0: "n"}, "policy": {0: "n"}, "value": {0: "n"}},
            opset_version=17,
            dynamo=False,
            do_constant_folding=False,
        )
    return buf.getvalue()


def _build(trt, log, onnx_bytes, cache, min_batch, opt_batch, max_batch, refit=True):
    builder = trt.Builder(log)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse(onnx_bytes):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    # FP16 I/O for features and policy logits (value remains FP32)
    network.get_input(0).dtype = trt.float16
    network.get_output(0).dtype = trt.float16
    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    if refit:
        cfg.set_flag(trt.BuilderFlag.REFIT)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    cfg.set_timing_cache(cache, ignore_mismatch=False)
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "x",
        (min_batch, NUM_INPUT_PLANES, 8, 8),
        (opt_batch, NUM_INPUT_PLANES, 8, 8),
        (max_batch, NUM_INPUT_PLANES, 8, 8),
    )
    cfg.add_optimization_profile(profile)
    engine = builder.build_serialized_network(network, cfg)
    if engine is None:
        raise RuntimeError("TensorRT build failed")
    return bytes(engine)


def builder_process(config, request_queue, result_queue, cache_path):
    """Builds the initial refittable fp16 engine once, then exports ONNX on CPU for fast refits."""
    import tensorrt as trt

    torch.set_num_threads(2)
    log = trt.Logger(trt.Logger.ERROR)
    net_cpu = build_net(config).cpu().float().eval()
    wrapped = _LogitsNet(net_cpu)
    dummy = torch.zeros(16, NUM_INPUT_PLANES, 8, 8, dtype=torch.float32)

    gpa, actors = config["games_per_actor"], config["num_actors"]
    opt_batch = compute_trt_opt_batch(config)
    shapes = (gpa, opt_batch, actors * gpa)
    cache = None
    built_once = False

    while True:
        req = request_queue.get()
        # Drain to newest request; preserve force_rebuild if any queued item asked for it
        force_rebuild = False
        while True:
            if req is None:
                return
            if isinstance(req, tuple) and req[0] == "rebuild":
                force_rebuild = True
                state_dict = req[1]
            else:
                state_dict = req
            try:
                req = request_queue.get_nowait()
            except Empty:
                break

        t0 = time.perf_counter()
        try:
            net_cpu.load_state_dict(clean_state_dict(state_dict))
            onnx_bytes = _export_onnx(wrapped, dummy)
            if not built_once or force_rebuild:
                if cache is None:
                    cache = trt.Builder(log).create_builder_config().create_timing_cache(
                        open(cache_path, "rb").read() if os.path.exists(cache_path) else b""
                    )
                engine = _build(trt, log, onnx_bytes, cache, *shapes, refit=True)
                os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
                with open(cache_path + ".tmp", "wb") as f:
                    f.write(cache.serialize())
                os.replace(cache_path + ".tmp", cache_path)
                built_once = True
                result_queue.put(("engine", engine, time.perf_counter() - t0))
            else:
                # Subsequent updates: pure CPU ONNX export (~250ms), zero GPU contention!
                result_queue.put(("refit", onnx_bytes, time.perf_counter() - t0))
        except Exception as e:
            result_queue.put(("error", f"{type(e).__name__}: {e}", time.perf_counter() - t0))


class TrtRunner:
    """Runs a refittable fp16 engine on a given CUDA stream, writing into preallocated output buffers."""
    def __init__(self, engine_bytes, max_rows, device):
        import tensorrt as trt

        self._trt = trt
        self._log = trt.Logger(trt.Logger.ERROR)
        self.engine = trt.Runtime(self._log).deserialize_cuda_engine(engine_bytes)
        self.ctx = self.engine.create_execution_context()
        self.input_dtype = torch.float16 if self.engine.get_tensor_dtype("x") == trt.DataType.HALF else torch.float32
        pol_dtype = torch.float16 if self.engine.get_tensor_dtype("policy") == trt.DataType.HALF else torch.float32
        self.policy = torch.empty(
            max_rows, self.engine.get_tensor_shape("policy")[1], dtype=pol_dtype, device=device
        )
        self.value = torch.empty(max_rows, 1, dtype=torch.float32, device=device)

    def refit(self, onnx_bytes):
        """Update all engine weights in place (~70 ms) from ONNX bytes."""
        refitter = self._trt.Refitter(self.engine, self._log)
        parser = self._trt.OnnxParserRefitter(refitter, self._log)
        if not parser.refit_from_bytes(onnx_bytes):
            return False
        if refitter.get_missing_weights():
            return False
        return bool(refitter.refit_cuda_engine())

    def __call__(self, x, stream):
        """x: (rows, planes, 8, 8) contiguous float16 on GPU. Returns views of the output buffers."""
        rows = x.shape[0]
        self.ctx.set_input_shape("x", tuple(x.shape))
        self.ctx.set_tensor_address("x", x.data_ptr())
        self.ctx.set_tensor_address("policy", self.policy.data_ptr())
        self.ctx.set_tensor_address("value", self.value.data_ptr())
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return self.policy[:rows], self.value[:rows]
