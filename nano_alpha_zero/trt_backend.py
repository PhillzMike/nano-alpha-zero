"""TensorRT fp16/fp8/int8 backend for the inference server (--inference-backend trt).

Builds a refittable engine once at startup (using a timing cache on disk), then updates
weights (and Q/DQ scales) in-place via OnnxParserRefitter (~70 ms) from ONNX bytes exported
on CPU in a background process — avoiding multi-second GPU rebuild stalls during training.

Supports optional FP8 E4M3FN / INT8 explicit Q/DQ quantization on residual convolutions,
1x1-conv SE export, variable batch sizes down to min_batch, and per-(slot, bucket) CUDA
Graph capture (automatically invalidated & lazily recaptured on refit).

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
from .neural_network import NUM_INPUT_PLANES, build_net, expand_bitboards_into
from .quantization import export_quantized_onnx, load_weights_compat


class _LogitsNet(nn.Module):
    """What the server computes: raw policy logits and value."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x, return_logits=True)


def compute_trt_min_batch(config):
    """Minimum batch size in the TRT optimization profile (small enough for dedup/playout-cap tails)."""
    max_batch = config["num_actors"] * config["games_per_actor"]
    return max(1, min(64, max_batch))


def compute_trt_opt_batch(config):
    """Choose the TensorRT optimization-profile batch size to stay L2-resident on the GPU."""
    gpa, actors = config["games_per_actor"], config["num_actors"]
    max_batch = actors * gpa
    min_batch = compute_trt_min_batch(config)
    override = config.get("trt_opt_batch")
    if override:
        return max(min_batch, min(max_batch, int(override)))
    # Keep ~2 activation tensors (current + residual) inside L2 (~36 MB target on 72 MB RTX 4090 L2)
    width = config.get("tf_dim", 128) if config.get("arch") == "transformer" else config["num_filters"]
    quant_mode = config.get("quant_mode", "none") or "none"
    # FP8/INT8 halves residual activation bytes, though SE/stem/heads stay FP16; keep L2-safe 2048 default
    elem_bytes = 2
    bytes_per_pos = max(1, width * 64 * elem_bytes)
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


def export_onnx_for_config(net_cpu, wrapped_cpu, dummy_cpu, config):
    """Export CPU network to ONNX bytes matching config's quant_mode and se_conv1x1."""
    quant_mode = config.get("quant_mode", "none") or "none"
    se_conv1x1 = bool(config.get("se_conv1x1", False))
    arch = config.get("arch", "resnet")
    if arch == "resnet":
        return export_quantized_onnx(
            net_cpu,
            dummy_cpu,
            quant_mode=quant_mode,
            se_conv1x1=se_conv1x1,
            weight_per_channel=config.get("quant_weight_per_channel"),
        )
    return _export_onnx(wrapped_cpu, dummy_cpu)


def _build(trt, log, onnx_bytes, cache, min_batch, opt_batch, max_batch, refit=True,
           quant_mode="none", opt_level=3):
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
    if quant_mode == "fp8":
        cfg.set_flag(trt.BuilderFlag.FP8)
    elif quant_mode == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
    if refit:
        cfg.set_flag(trt.BuilderFlag.REFIT)
    if hasattr(cfg, "builder_optimization_level") and opt_level is not None:
        cfg.builder_optimization_level = int(opt_level)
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
    """Builds the initial refittable engine once, then exports ONNX on CPU for fast refits."""
    import tensorrt as trt

    torch.set_num_threads(2)
    log = trt.Logger(trt.Logger.ERROR)
    net_cpu = build_net(config).cpu().float().eval()
    wrapped = _LogitsNet(net_cpu)
    dummy = torch.zeros(16, NUM_INPUT_PLANES, 8, 8, dtype=torch.float32)

    gpa, actors = config["games_per_actor"], config["num_actors"]
    min_batch = compute_trt_min_batch(config)
    opt_batch = compute_trt_opt_batch(config)
    shapes = (min_batch, opt_batch, actors * gpa)
    quant_mode = config.get("quant_mode", "none") or "none"
    opt_level = int(config.get("trt_opt_level", 3))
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
            load_weights_compat(net_cpu, clean_state_dict(state_dict))
            onnx_bytes = export_onnx_for_config(net_cpu, wrapped, dummy, config)
            if not built_once or force_rebuild:
                if cache is None:
                    cache = trt.Builder(log).create_builder_config().create_timing_cache(
                        open(cache_path, "rb").read() if os.path.exists(cache_path) else b""
                    )
                engine = _build(
                    trt,
                    log,
                    onnx_bytes,
                    cache,
                    *shapes,
                    refit=True,
                    quant_mode=quant_mode,
                    opt_level=opt_level,
                )
                os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
                with open(cache_path + ".tmp", "wb") as f:
                    f.write(cache.serialize())
                os.replace(cache_path + ".tmp", cache_path)
                built_once = True
                result_queue.put(("engine", engine, time.perf_counter() - t0))
            else:
                # Subsequent updates: pure CPU ONNX export (~200ms), zero GPU contention!
                result_queue.put(("refit", onnx_bytes, time.perf_counter() - t0))
        except Exception as e:
            result_queue.put(("error", f"{type(e).__name__}: {e}", time.perf_counter() - t0))


class TrtRunner:
    """Runs a refittable TRT engine on a given CUDA stream, with optional CUDA Graph capture."""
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
        self._graphs = {}
        self._graph_pool = torch.cuda.graph_pool_handle() if torch.cuda.is_available() else None
        self.cudagraph_disabled = False

    def invalidate_graphs(self):
        """Drop captured CUDA graphs (required after TensorRT engine refit)."""
        self._graphs.clear()

    def refit(self, onnx_bytes):
        """Update all engine weights (and Q/DQ scales) in place (~70 ms) from ONNX bytes."""
        refitter = self._trt.Refitter(self.engine, self._log)
        parser = self._trt.OnnxParserRefitter(refitter, self._log)
        if not parser.refit_from_bytes(onnx_bytes):
            return False
        if refitter.get_missing_weights():
            return False
        ok = bool(refitter.refit_cuda_engine())
        if ok:
            self.invalidate_graphs()
        return ok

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

    def run_slot_graph(self, slot_id, bucket_rows, gpu_bb, gpu_feats, gpu_idx, gpu_pol, gpu_val, stream,
                       capture_lock=None):
        """Execute (bitboard expand + TRT + legal-move gather + value copy) as a single CUDA graph.

        Lazily captures on first call per (slot_id, bucket_rows) after warmup, then replays in a
        single launch. Automatically falls back to eager execution if capture is unsupported.
        """
        if self.cudagraph_disabled:
            return False

        key = (slot_id, bucket_rows)
        graph = self._graphs.get(key)
        if graph is not None:
            with torch.cuda.stream(stream):
                graph.replay()
            return True

        from contextlib import nullcontext
        lock_ctx = capture_lock if capture_lock is not None else nullcontext()
        try:
            bb_s = gpu_bb[:bucket_rows]
            feats_s = gpu_feats[:bucket_rows]
            idx_s = gpu_idx[:bucket_rows]
            pol_s = gpu_pol[:bucket_rows]
            val_s = gpu_val[:bucket_rows]

            # Warmup eagerly so TRT finalizes shape setup and Triton/PyTorch allocate kernels before capture
            with torch.cuda.stream(stream):
                expand_bitboards_into(bb_s, feats_s)
                p, v = self(feats_s, stream)
                idx_l = idx_s.long()
                if p.dtype == torch.float16:
                    torch.gather(p, 1, idx_l, out=pol_s)
                else:
                    pol_s.copy_(torch.gather(p, 1, idx_l).half())
                val_s.copy_(v.float().view(-1))
            stream.synchronize()

            with lock_ctx:
                # Ensure TRT shape & tensor addresses are bound BEFORE entering stream capture
                self.ctx.set_input_shape("x", tuple(feats_s.shape))
                self.ctx.set_tensor_address("x", feats_s.data_ptr())
                self.ctx.set_tensor_address("policy", self.policy.data_ptr())
                self.ctx.set_tensor_address("value", self.value.data_ptr())
                p_view = self.policy[:bucket_rows]
                v_view = self.value[:bucket_rows]

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    g, pool=self._graph_pool, stream=stream, capture_error_mode="thread_local"
                ):
                    expand_bitboards_into(bb_s, feats_s)
                    if not self.ctx.execute_async_v3(stream.cuda_stream):
                        raise RuntimeError("TensorRT execution failed during CUDA graph capture")
                    idx_l = idx_s.long()
                    if p_view.dtype == torch.float16:
                        torch.gather(p_view, 1, idx_l, out=pol_s)
                    else:
                        pol_s.copy_(torch.gather(p_view, 1, idx_l).half())
                    val_s.copy_(v_view.float().view(-1))

            self._graphs[key] = g
            # Warmup already populated pol_s and val_s for this batch; no redundant replay needed
            return True
        except Exception as e:
            self.cudagraph_disabled = True
            self._graphs.clear()
            print(f"[Inference] TRT CUDA graph capture disabled (falling back to eager): {e}", flush=True)
            return False


def detect_checkpoint_quant_mode(state_dict):
    """Infer whether a checkpoint contains calibrated QAT activation scales."""
    for k in state_dict:
        if ".act_q1.amax" in k or ".act_q2.amax" in k:
            return "int8"
    return "none"


def build_or_load_play_engine(
    ckpt_path: str,
    plan_path: str = None,
    min_batch: int = 1,
    opt_batch: int = 32,
    max_batch: int = 64,
    quant_mode: str = "auto",
    se_conv1x1: bool = True,
    opt_level: int = 5,
):
    """Build (once) or load a serialized TensorRT `.plan` engine for low-latency single-game play.

    Uses `refit=False` for maximum TensorRT kernel fusion and persists the compiled `.plan`
    next to the checkpoint (keyed by checkpoint mtime/size + build settings) so subsequent
    UCI startups load in ~0.4s instead of rebuilding.
    """
    import json
    import tensorrt as trt
    from .tactics_check import load_net

    ckpt_abs = os.path.abspath(ckpt_path)
    st = os.stat(ckpt_abs)

    resolved_quant = quant_mode
    if resolved_quant == "auto":
        raw_sd = torch.load(ckpt_abs, map_location="cpu", weights_only=False)
        raw_sd = raw_sd.get("model_state_dict", raw_sd) if isinstance(raw_sd, dict) else raw_sd
        resolved_quant = detect_checkpoint_quant_mode(clean_state_dict(raw_sd))
        del raw_sd

    if plan_path is None:
        base, _ = os.path.splitext(ckpt_abs)
        tag = f"{resolved_quant}{'_c1' if se_conv1x1 else ''}_b{min_batch}-{opt_batch}-{max_batch}_L{opt_level}"
        plan_path = f"{base}.{tag}.trt.plan"
    meta_path = plan_path + ".meta.json"

    expected_meta = {
        "ckpt_size": int(st.st_size),
        "ckpt_mtime_ns": int(st.st_mtime_ns),
        "min_batch": int(min_batch),
        "opt_batch": int(opt_batch),
        "max_batch": int(max_batch),
        "quant_mode": resolved_quant,
        "se_conv1x1": bool(se_conv1x1),
        "opt_level": int(opt_level),
        "trt_version": getattr(trt, "__version__", "unknown"),
    }

    if os.path.exists(plan_path) and os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                saved = json.load(f)
            if saved == expected_meta:
                with open(plan_path, "rb") as f:
                    return f.read(), plan_path, False, resolved_quant
        except Exception:
            pass

    net_cpu = load_net(ckpt_abs, device="cpu", quant_mode=resolved_quant).float().eval()
    dummy = torch.zeros(max(1, min(16, max_batch)), NUM_INPUT_PLANES, 8, 8, dtype=torch.float32)
    onnx_bytes = export_quantized_onnx(
        net_cpu,
        dummy,
        quant_mode=resolved_quant,
        se_conv1x1=se_conv1x1,
        weight_per_channel=(resolved_quant == "int8"),
    )
    del net_cpu

    log = trt.Logger(trt.Logger.ERROR)
    timing_cache_path = os.path.join(
        os.path.dirname(plan_path) or ".",
        f"trt_play_timing_{resolved_quant}{'_c1' if se_conv1x1 else ''}.cache",
    )
    cache = trt.Builder(log).create_builder_config().create_timing_cache(
        open(timing_cache_path, "rb").read() if os.path.exists(timing_cache_path) else b""
    )
    engine_bytes = _build(
        trt,
        log,
        onnx_bytes,
        cache,
        min_batch=min_batch,
        opt_batch=opt_batch,
        max_batch=max_batch,
        refit=False,
        quant_mode=resolved_quant,
        opt_level=opt_level,
    )

    os.makedirs(os.path.dirname(plan_path) or ".", exist_ok=True)
    tmp_plan = f"{plan_path}.tmp.{os.getpid()}"
    with open(tmp_plan, "wb") as f:
        f.write(engine_bytes)
    os.replace(tmp_plan, plan_path)

    tmp_meta = f"{meta_path}.tmp.{os.getpid()}"
    with open(tmp_meta, "w") as f:
        json.dump(expected_meta, f, indent=2)
    os.replace(tmp_meta, meta_path)

    try:
        tmp_tc = f"{timing_cache_path}.tmp.{os.getpid()}"
        with open(tmp_tc, "wb") as f:
            f.write(cache.serialize())
        os.replace(tmp_tc, timing_cache_path)
    except Exception:
        pass

    return engine_bytes, plan_path, True, resolved_quant
