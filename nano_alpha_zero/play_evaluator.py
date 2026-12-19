"""Fast single-game neural-network evaluator for UCI play (TensorRT INT8 + CUDA Graphs / BF16 Graph / CPU).

Implements the zero-copy compact bitboard + legal-move-index protocol expected by Rust `UciSearch`:
- GPU (`trt` or `graph`): Rust writes compact `(N, 14)` int64 bitboards + `(N, 256)` legal indices
  into pinned host arrays; GPU expands bitboards with Triton, evaluates the network in a single
  CUDA Graph replay (snapped to discrete power-of-2 buckets), gathers only legal-move logits, and
  returns `(N, 256)` fp16 logits + `(N,)` fp32 values.
- CPU (`cpu`): automatic fallback when no CUDA GPU is available (or `--backend cpu`), using
  `features_view` + `legal_index_view` + raw logits so the exact same Rust engine runs anywhere.
"""
import numpy as np
import torch

from rust_mcts_core_py import BITBOARD_WORDS, MAX_LEGAL_MOVES

from .neural_network import NUM_INPUT_PLANES, expand_bitboards_into
from .tactics_check import load_net


def _build_buckets(max_batch: int):
    buckets = []
    b = 1
    while b < max_batch:
        buckets.append(b)
        b *= 2
    buckets.append(max_batch)
    return tuple(sorted(set(buckets)))


class PlayEvaluator:
    """Unified evaluator for `UciSearch` supporting `trt`, `graph` (PyTorch BF16 CG), and `cpu`."""

    def __init__(
        self,
        ckpt_path: str,
        max_batch: int = 64,
        opt_batch: int = 32,
        backend: str = "auto",
        quant_mode: str = "auto",
        plan_path: str = None,
        se_conv1x1: bool = True,
        trt_opt_level: int = 5,
        use_cudagraph: bool = True,
    ):
        self.ckpt_path = ckpt_path
        self.max_batch = max(1, int(max_batch))
        self.opt_batch = max(1, min(self.max_batch, int(opt_batch)))
        self.buckets = _build_buckets(self.max_batch)
        self.returns_logits = True

        has_cuda = torch.cuda.is_available()
        if backend == "auto":
            if has_cuda:
                try:
                    import tensorrt  # noqa: F401
                    backend = "trt"
                except ImportError:
                    backend = "graph"
            else:
                backend = "cpu"
        elif backend in ("trt", "graph") and not has_cuda:
            backend = "cpu"

        self.backend = backend
        self.quant_mode = quant_mode
        self.plan_path = plan_path
        self.built_plan = False
        self.use_cudagraph = bool(use_cudagraph)

        if self.backend == "cpu":
            self._init_cpu()
        elif self.backend == "trt":
            self._init_trt(se_conv1x1=se_conv1x1, opt_level=trt_opt_level)
        elif self.backend == "graph":
            self._init_graph()
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def _init_cpu(self):
        self.device = torch.device("cpu")
        self.net = load_net(self.ckpt_path, device="cpu", quant_mode="none").float().eval()
        self.features_view = np.zeros((self.max_batch, NUM_INPUT_PLANES, 8, 8), dtype=np.float16)
        self.legal_index_view = np.zeros((self.max_batch, MAX_LEGAL_MOVES), dtype=np.int16)
        self.max_legal_view = np.array([MAX_LEGAL_MOVES], dtype=np.int32)
        self.pol_out = np.zeros((self.max_batch, MAX_LEGAL_MOVES), dtype=np.float16)
        self.val_out = np.zeros((self.max_batch,), dtype=np.float32)

    def _init_gpu_buffers(self):
        self.device = torch.device("cuda")
        self.stream = torch.cuda.Stream(priority=0)
        self.num_slots = 2

        # 2 ping-pong pinned host staging slots for overlapped double-buffered virtual loss
        self._bb_host_slots = [
            torch.zeros((self.max_batch, BITBOARD_WORDS), dtype=torch.int64, pin_memory=True)
            for _ in range(self.num_slots)
        ]
        self._idx_host_slots = [
            torch.zeros((self.max_batch, MAX_LEGAL_MOVES), dtype=torch.int16, pin_memory=True)
            for _ in range(self.num_slots)
        ]
        self._pol_host_slots = [
            torch.zeros((self.max_batch, MAX_LEGAL_MOVES), dtype=torch.float16, pin_memory=True)
            for _ in range(self.num_slots)
        ]
        self._val_host_slots = [
            torch.zeros((self.max_batch,), dtype=torch.float32, pin_memory=True)
            for _ in range(self.num_slots)
        ]

        self.bitboard_views = [t.numpy() for t in self._bb_host_slots]
        self.legal_index_views = [t.numpy() for t in self._idx_host_slots]
        self.max_legal_views = [np.array([MAX_LEGAL_MOVES], dtype=np.int32) for _ in range(self.num_slots)]
        self.pol_outs = [t.numpy() for t in self._pol_host_slots]
        self.val_outs = [t.numpy() for t in self._val_host_slots]

        # Backwards-compatible slot-0 single-buffer views
        self._bb_host_t = self._bb_host_slots[0]
        self._idx_host_t = self._idx_host_slots[0]
        self._pol_host_t = self._pol_host_slots[0]
        self._val_host_t = self._val_host_slots[0]
        self.bitboard_view = self.bitboard_views[0]
        self.legal_index_view = self.legal_index_views[0]
        self.max_legal_view = self.max_legal_views[0]
        self.pol_out = self.pol_outs[0]
        self.val_out = self.val_outs[0]

        # Static per-slot GPU buffers + completion events for race-free CUDA Graph double buffering
        self.gpu_bb_slots = [
            torch.zeros((self.max_batch, BITBOARD_WORDS), dtype=torch.int64, device=self.device)
            for _ in range(self.num_slots)
        ]
        self.gpu_feats_slots = [
            torch.zeros((self.max_batch, NUM_INPUT_PLANES, 8, 8), dtype=torch.float16, device=self.device)
            for _ in range(self.num_slots)
        ]
        self.gpu_idx_slots = [
            torch.zeros((self.max_batch, MAX_LEGAL_MOVES), dtype=torch.int16, device=self.device)
            for _ in range(self.num_slots)
        ]
        self.gpu_pol_slots = [
            torch.zeros((self.max_batch, MAX_LEGAL_MOVES), dtype=torch.float16, device=self.device)
            for _ in range(self.num_slots)
        ]
        self.gpu_val_slots = [
            torch.zeros((self.max_batch,), dtype=torch.float32, device=self.device)
            for _ in range(self.num_slots)
        ]
        self._slot_events = [torch.cuda.Event() for _ in range(self.num_slots)]

    def _init_trt(self, se_conv1x1: bool, opt_level: int):
        from .trt_backend import TrtRunner, build_or_load_play_engine

        self._init_gpu_buffers()
        engine_bytes, plan_path, built, resolved_quant = build_or_load_play_engine(
            self.ckpt_path,
            plan_path=self.plan_path,
            min_batch=1,
            opt_batch=self.opt_batch,
            max_batch=self.max_batch,
            quant_mode=self.quant_mode,
            se_conv1x1=se_conv1x1,
            opt_level=opt_level,
        )
        self.plan_path = plan_path
        self.built_plan = built
        self.quant_mode = resolved_quant
        self.runner = TrtRunner(engine_bytes, self.max_batch, self.device)
        if not self.use_cudagraph:
            self.runner.cudagraph_disabled = True

        # Pre-warm and capture graphs for every (slot, bucket) so mid-game moves have zero capture spikes
        if self.use_cudagraph:
            for slot in range(self.num_slots):
                for b in self.buckets:
                    self.runner.run_slot_graph(
                        slot,
                        b,
                        self.gpu_bb_slots[slot],
                        self.gpu_feats_slots[slot],
                        self.gpu_idx_slots[slot],
                        self.gpu_pol_slots[slot],
                        self.gpu_val_slots[slot],
                        self.stream,
                    )
            self.stream.synchronize()

    def _init_graph(self):
        self._init_gpu_buffers()
        self.net = load_net(self.ckpt_path, device="cuda", quant_mode="none").eval()
        self._bf16_graphs = {}
        self._graph_pool = torch.cuda.graph_pool_handle()

        if self.use_cudagraph:
            for slot in range(self.num_slots):
                for b in self.buckets:
                    self._bf16_graphs[(slot, b)] = self._capture_bf16_bucket(slot, b)
            self.stream.synchronize()

    def _capture_bf16_bucket(self, slot: int, b: int):
        bb_s = self.gpu_bb_slots[slot][:b]
        feats_s = self.gpu_feats_slots[slot][:b]
        idx_s = self.gpu_idx_slots[slot][:b]
        pol_s = self.gpu_pol_slots[slot][:b]
        val_s = self.gpu_val_slots[slot][:b]

        def run():
            expand_bitboards_into(bb_s, feats_s)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                p, v = self.net(feats_s, return_logits=True)
                idx_l = idx_s.long()
                pol_s.copy_(torch.gather(p, 1, idx_l).half())
                val_s.copy_(v.float().view(-1))

        with torch.cuda.stream(self.stream):
            for _ in range(3):
                run()
        self.stream.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._graph_pool, stream=self.stream, capture_error_mode="thread_local"):
            run()
        return g

    def _pick_bucket(self, n: int) -> int:
        for b in self.buckets:
            if b >= n:
                return b
        return self.max_batch

    def submit_async(self, slot: int, n: int):
        """Enqueue H2D + CUDA Graph eval + D2H for `slot` without waiting for GPU completion."""
        if n <= 0 or self.backend == "cpu":
            return
        bucket = self._pick_bucket(n)
        gpu_bb = self.gpu_bb_slots[slot]
        gpu_feats = self.gpu_feats_slots[slot]
        gpu_idx = self.gpu_idx_slots[slot]
        gpu_pol = self.gpu_pol_slots[slot]
        gpu_val = self.gpu_val_slots[slot]

        with torch.cuda.stream(self.stream):
            gpu_bb[:n].copy_(self._bb_host_slots[slot][:n], non_blocking=True)
            gpu_idx[:n].copy_(self._idx_host_slots[slot][:n], non_blocking=True)

            if self.backend == "trt":
                ran = False
                if self.use_cudagraph and not self.runner.cudagraph_disabled:
                    ran = self.runner.run_slot_graph(
                        slot,
                        bucket,
                        gpu_bb,
                        gpu_feats,
                        gpu_idx,
                        gpu_pol,
                        gpu_val,
                        self.stream,
                    )
                if not ran:
                    feats = expand_bitboards_into(gpu_bb[:n], gpu_feats[:n])
                    p, v = self.runner(feats, self.stream)
                    idx_l = gpu_idx[:n].long()
                    if p.dtype == torch.float16:
                        torch.gather(p[:n], 1, idx_l, out=gpu_pol[:n])
                    else:
                        gpu_pol[:n].copy_(torch.gather(p[:n], 1, idx_l).half())
                    gpu_val[:n].copy_(v[:n].float().view(-1))
            else:
                g = self._bf16_graphs.get((slot, bucket)) if self.use_cudagraph else None
                if g is not None:
                    g.replay()
                else:
                    feats = expand_bitboards_into(gpu_bb[:n], gpu_feats[:n])
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        p, v = self.net(feats, return_logits=True)
                        idx_l = gpu_idx[:n].long()
                        gpu_pol[:n].copy_(torch.gather(p[:n], 1, idx_l).half())
                        gpu_val[:n].copy_(v[:n].float().view(-1))

            self._pol_host_slots[slot][:n].copy_(gpu_pol[:n], non_blocking=True)
            self._val_host_slots[slot][:n].copy_(gpu_val[:n], non_blocking=True)
            self._slot_events[slot].record(self.stream)

    def finish_async(self, slot: int):
        """Wait for `slot`'s D2H copy to complete and return its `(pol_out, val_out)` numpy views."""
        if self.backend != "cpu":
            self._slot_events[slot].synchronize()
        return self.pol_outs[slot], self.val_outs[slot]

    def __call__(self, n: int):
        if n <= 0:
            return self.pol_out, self.val_out

        if self.backend == "cpu":
            ml = int(self.max_legal_view[0])
            ml = max(1, min(ml, MAX_LEGAL_MOVES))
            feats = torch.from_numpy(self.features_view[:n].astype(np.float32))
            idx = torch.from_numpy(self.legal_index_view[:n, :ml]).long()
            with torch.inference_mode():
                p, v = self.net(feats, return_logits=True)
                gathered = torch.gather(p, 1, idx).half().numpy()
                vals = v.float().view(-1).numpy()
            self.pol_out[:n, :ml] = gathered
            self.val_out[:n] = vals
            return self.pol_out, self.val_out

        self.submit_async(0, n)
        return self.finish_async(0)
