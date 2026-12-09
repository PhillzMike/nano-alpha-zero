
import math
import sys
import argparse
import ctypes
import signal
import wandb
from collections import Counter, deque
import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import torch.nn.functional as F
import numpy as np
import time
import os
import pickle
import logging
import threading
from queue import Empty, Full
from multiprocessing import shared_memory

import cProfile
import pstats
import io

import queue as py_queue
import traceback
from .neural_network import (
    AlphaZeroNet,
    build_net,
    NUM_INPUT_PLANES,
    BITBOARD_WORDS,
    expand_bitboards,
    expand_bitboards_into,
)
from .checkpoint_manager import (
    save_checkpoint,
    load_checkpoint,
    find_latest_step,
    clean_state_dict,
    adapt_state_dict,
)
from .quantization import (
    load_weights_compat,
    has_uncalibrated_quant,
    calibrate_quant_scales,
)
from rust_mcts_core_py import (
    MCTS,
    ChessBoard,
    GameStatus,
    Player,
    POLICY_SIZE,
    MAX_LEGAL_MOVES,
    get_move_uci_from_index,
    IS_DEBUG_BUILD,
)


def print_banner():
    banner = """
    █▄▄ ▄▀█ █▄░█ █▄░█ █▀█ ▄▄ ▄▀█ █░░ █▀█ █░█ ▄▀█ ▄▄ ▀█▀ █▀█ ▄▀█ █ █▄░█
    █▄█ █▀█ █░▀█ █░▀█ █▄█ ░░ █▀█ █▄▄ █▀▀ █▀█ █▀█ ░░ ░█░ █▀▄ █▀█ █ █░▀█
    """
    print(banner)


def print_config(config):
    print("─" * 60)
    print(f"🚀 Run Name: {config['run']}")
    print(f"📁 Checkpoints: {config['checkpoint_dir']}")
    se_desc = f"SE(every={config.get('se_every', 1)}, conv1x1={config.get('se_conv1x1', False)})" if config.get("se") else "no-SE"
    quant_desc = config.get("quant_mode", "none")
    print(f"🧠 Architecture: {config['num_residual_blocks']} blocks | {config['num_filters']} filters | {se_desc} | quant={quant_desc}")
    print(f"👥 Actors: {config['num_actors']} | Batch Size: {config['training_batch_size']}")
    pcp = float(config.get("playout_cap_prob", 1.0))
    sim_desc = (
        f"{config['mcts_simulations']} (playout-cap p={pcp:.2f}, fast={config.get('fast_simulations', 8)})"
        if pcp < 1.0
        else str(config["mcts_simulations"])
    )
    print(
        f"🎮 Games per Actor: {config['games_per_actor']} | Simulations: {sim_desc} | "
        f"EvalCache={config.get('eval_cache_size', 65536)} Dedup={config.get('dedup_batch', True)}"
    )
    print(
        f"⚙️  Optim: Ratio={config.get('train_ratio', 1.0):.2f} | "
        f"Warmup={config.get('warmup_steps', 1000)} | DrawPen={config.get('draw_penalty', 0.0):.2f}"
    )
    if config.get("use_gumbel", True):
        print(
            f"🎲 MCTS: Gumbel AlphaZero (c_visit={config.get('c_visit', 50.0)}, "
            f"c_scale={config.get('c_scale', 0.1)}, m={config.get('max_num_considered_actions', 16)})"
        )
    else:
        print(f"🎲 MCTS: Standard AlphaZero (c_puct={config.get('c_puct', 4.0)})")
    if config.get("opening_random_moves", 0) > 0:
        print(f"🎲 Opening: First {config.get('opening_random_moves')} moves random")
    print(f"⏱️  Duration: {config['duration']}s | Log every {config['log_every']} steps")
    print("─" * 60)


# --- Default Configuration ---
DEFAULT_CONFIG = {
    "run": "dummy",
    "num_actors": 1,
    "games_per_actor": 512,
    "replay_buffer_size": 200000,
    "training_batch_size": 1024,
    "min_batch_size": 10000,
    "mcts_simulations": 16,
    "temperature": 1.0,
    "temperature_drop_move": 40,
    "checkpoint_dir": "./checkpoints/",
    "save_replay_buffer": True,
    "model_save_interval": 50,
    "log_every": 1,
    "queue_max_size": 200000,
    "c_puct": 4.0,
    "dirichlet_epsilon": 0.25,
    "dirichlet_alpha": 0.3,
    # Network Architecture
    "num_residual_blocks": 10,
    "num_filters": 256,
    "duration": 3600,
    # Gumbel MCTS Params
    "use_gumbel": True,
    "c_visit": 50.0,
    "c_scale": 0.1,
    "max_num_considered_actions": 16,
}

PADDING_FEN = "8/k7/8/K7/8/8/8/8 w - - 0 1"
padding_board = ChessBoard(fen=PADDING_FEN)
PADDING_TENSOR_SINGLE = padding_board.to_feature_planes()


def setup_tf32():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


setup_tf32()

try:
    import torch._inductor.config as inductor_config
    inductor_config.triton.cudagraph_dynamic_shape_warn_limit = None
except (ImportError, AttributeError):
    pass


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _put_with_stop(q, item, stop_event, timeout=0.5):
    """Put into a multiprocessing.Queue without deadlocking if stop_event is set."""
    while not stop_event.is_set():
        try:
            q.put(item, timeout=timeout)
            return True
        except Full:
            continue
    return False


def _register_shm_cuda(shm_buf, size):
    """Pin POSIX shared memory with CUDA (cudaHostRegister) for direct zero-copy GPU DMA."""
    try:
        cudart = ctypes.CDLL("libcudart.so")
        c_buf = (ctypes.c_char * size).from_buffer(shm_buf)
        ptr = ctypes.addressof(c_buf)
        rc = cudart.cudaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(size), ctypes.c_uint(0))
        if rc == 0:
            return cudart, c_buf, ptr
    except Exception:
        pass
    return None


def _build_pack_spans(actor_ids, batch_sizes, games_per_actor):
    """Build contiguous (src_start, dst_start, length) copy spans for variable-size actor batches."""
    spans = []
    dst = 0
    for aid in actor_ids:
        aid = int(aid)
        bs = int(batch_sizes[aid])
        if bs <= 0 or bs > games_per_actor:
            bs = games_per_actor
        src = aid * games_per_actor
        if spans and spans[-1][0] + spans[-1][2] == src and spans[-1][1] + spans[-1][2] == dst:
            p_src, p_dst, p_len = spans[-1]
            spans[-1] = (p_src, p_dst, p_len + bs)
        else:
            spans.append((src, dst, bs))
        dst += bs
    return spans, dst


def _build_batch_buckets(min_batch: int, target_rows: int, max_rows: int, step: int = 128):
    """Sorted fixed batch-size buckets for CUDA Graph capture / static torch.compile shapes."""
    buckets = {min_batch, min(target_rows, max_rows)}
    b = min_batch
    while b < min(256, target_rows):
        buckets.add(b)
        b *= 2
    b = max(min_batch, ((min_batch + step - 1) // step) * step)
    while b <= min(target_rows, max_rows):
        buckets.add(b)
        b += step
    return sorted(x for x in buckets if min_batch <= x <= max_rows)


def _pick_bucket(rows: int, buckets):
    for b in buckets:
        if b >= rows:
            return b
    return None


class NumpyReplayBuffer:
    """Compact bitboard-native circular replay buffer with O(batch_size) recency sampling.

    Stores positions as 14 int64 words (same encoding as inference SHM) instead of FEN strings,
    avoiding FEN formatting in actors, pickling overhead in data_queue, and FEN parsing in trainer.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.bitboards = np.empty((self.capacity, BITBOARD_WORDS), dtype=np.int64)
        self.values = np.empty(self.capacity, dtype=np.float32)
        self.pol_idx = np.empty(self.capacity, dtype=object)
        self.pol_val = np.empty(self.capacity, dtype=object)
        self.position = 0
        self.size = 0

    def add_game(self, bbs: np.ndarray, pol_idx: np.ndarray, pol_val: np.ndarray,
                 offsets: np.ndarray, values: np.ndarray):
        """Vectorized insertion of a packed game."""
        n = len(values)
        if n == 0:
            return
        # If a single game somehow exceeded capacity, keep the most recent tail
        if n > self.capacity:
            drop = n - self.capacity
            bbs = bbs[drop:]
            values = values[drop:]
            offsets = offsets[drop:]
            n = self.capacity

        start = self.position
        end = start + n
        if end <= self.capacity:
            self.bitboards[start:end] = bbs
            self.values[start:end] = values
            for i in range(n):
                s, e = int(offsets[i]), int(offsets[i + 1])
                self.pol_idx[start + i] = pol_idx[s:e]
                self.pol_val[start + i] = pol_val[s:e]
        else:
            first = self.capacity - start
            second = n - first
            self.bitboards[start:] = bbs[:first]
            self.bitboards[:second] = bbs[first:]
            self.values[start:] = values[:first]
            self.values[:second] = values[first:]
            for i in range(first):
                s, e = int(offsets[i]), int(offsets[i + 1])
                self.pol_idx[start + i] = pol_idx[s:e]
                self.pol_val[start + i] = pol_val[s:e]
            for i in range(second):
                s, e = int(offsets[first + i]), int(offsets[first + i + 1])
                self.pol_idx[i] = pol_idx[s:e]
                self.pol_val[i] = pol_val[s:e]

        self.position = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def _sample_indices(self, batch_size: int) -> np.ndarray:
        # Recency weighting: P(age d) ∝ exp(-rate * d), decay constant 0.2 of capacity.
        rate = 5.0 / self.capacity
        u = np.random.random(batch_size)
        dist = np.floor(-np.log1p(-u * -np.expm1(-rate * self.size)) / rate).astype(np.int64)
        dist = np.minimum(dist, self.size - 1)
        return (self.position - 1 - dist) % self.size

    def sample_batch(self, batch_size: int, out_bb=None, out_idx=None, out_pval=None, out_val=None):
        """Sample a batch directly into optional preallocated (pinned) buffers for zero-copy H2D.

        Returns (bb_arr, idx_arr, pval_arr, val_arr, max_k) where idx_arr/pval_arr have shape
        (batch_size, max_k) padded with index 0 and weight 0.0.
        """
        indices = self._sample_indices(batch_size)
        pol_idx_list = self.pol_idx[indices]
        pol_val_list = self.pol_val[indices]

        max_k = 1
        for arr in pol_idx_list:
            k = len(arr)
            if k > max_k:
                max_k = k

        if out_bb is not None:
            np.take(self.bitboards, indices, axis=0, out=out_bb)
            bb_arr = out_bb
        else:
            bb_arr = self.bitboards[indices]

        if out_val is not None:
            np.take(self.values, indices, out=out_val)
            val_arr = out_val
        else:
            val_arr = self.values[indices]

        idx_arr = out_idx[:, :max_k] if out_idx is not None else np.empty((batch_size, max_k), dtype=np.int16)
        pval_arr = out_pval[:, :max_k] if out_pval is not None else np.empty((batch_size, max_k), dtype=np.float32)
        idx_arr.fill(0)
        pval_arr.fill(0.0)
        for j in range(batch_size):
            pi = pol_idx_list[j]
            k = len(pi)
            if k:
                idx_arr[j, :k] = pi
                pval_arr[j, :k] = pol_val_list[j]

        return bb_arr, idx_arr, pval_arr, val_arr, max_k

    @classmethod
    def from_legacy(cls, legacy_buf, capacity: int):
        """Convert an older pickled FEN-tuple NumpyReplayBuffer to the bitboard format."""
        buf = cls(capacity)
        old_size = getattr(legacy_buf, "size", 0)
        if old_size == 0:
            return buf
        old_pos = legacy_buf.position
        old_cap = legacy_buf.capacity
        start = (old_pos - old_size) % old_cap if old_size < old_cap else old_pos
        take = min(old_size, capacity)
        skip = old_size - take
        for i in range(take):
            entry = legacy_buf.buffer[(start + skip + i) % old_cap]
            fen, mc, hmc, nz_i, nz_v, val = entry
            b = ChessBoard(fen=fen, move_count=int(mc), halfmove_clock=int(hmc))
            buf.bitboards[i] = b.to_bitboards()
            buf.values[i] = float(val)
            buf.pol_idx[i] = np.asarray(nz_i, dtype=np.int16)
            buf.pol_val[i] = np.asarray(nz_v, dtype=np.float32)
        buf.size = take
        buf.position = take % capacity
        return buf

    def __len__(self):
        return self.size


class ReplayBatchChannel:
    """4-slot 64-byte-aligned POSIX SHM ring buffer streaming pre-sampled batches from a dedicated
    ReplayProcess into TrainerThread, eliminating ingest & sample_batch GIL contention in gpu_process."""

    NUM_SLOTS = 4

    @classmethod
    def compute_offsets(cls, batch_size: int):
        s = cls.NUM_SLOTS
        meta_base = 0                                              # int64[4]: size, ingested_total, qsize, init_done
        state_base = 32                                            # int32[s]: 0=FREE, 1=READY
        maxk_base = state_base + s * 4                             # int32[s]: max_k per slot
        bb_base = _align64(maxk_base + s * 4)                      # int64[s, B, BITBOARD_WORDS]
        idx_base = _align64(bb_base + s * batch_size * BITBOARD_WORDS * 8)
        pval_base = _align64(idx_base + s * batch_size * MAX_LEGAL_MOVES * 2)
        val_base = _align64(pval_base + s * batch_size * MAX_LEGAL_MOVES * 4)
        total_size = _align64(val_base + s * batch_size * 4)
        return {
            "meta": meta_base,
            "state": state_base,
            "max_k": maxk_base,
            "bb": bb_base,
            "idx": idx_base,
            "pval": pval_base,
            "val": val_base,
            "header_size": bb_base,
            "total_size": total_size,
        }

    def __init__(self, shm_name: str, batch_size: int):
        self.batch_size = batch_size
        self.shm = shared_memory.SharedMemory(name=shm_name, create=False)
        off = self.compute_offsets(batch_size)
        self.total_size = off["total_size"]
        s = self.NUM_SLOTS
        self.meta = np.ndarray((4,), dtype=np.int64, buffer=self.shm.buf, offset=off["meta"])
        self.state = np.ndarray((s,), dtype=np.int32, buffer=self.shm.buf, offset=off["state"])
        self.max_k = np.ndarray((s,), dtype=np.int32, buffer=self.shm.buf, offset=off["max_k"])
        self.bb = np.ndarray((s, batch_size, BITBOARD_WORDS), dtype=np.int64, buffer=self.shm.buf, offset=off["bb"])
        self.idx = np.ndarray((s, batch_size, MAX_LEGAL_MOVES), dtype=np.int16, buffer=self.shm.buf, offset=off["idx"])
        self.pval = np.ndarray((s, batch_size, MAX_LEGAL_MOVES), dtype=np.float32, buffer=self.shm.buf, offset=off["pval"])
        self.val = np.ndarray((s, batch_size), dtype=np.float32, buffer=self.shm.buf, offset=off["val"])

    def close(self):
        del self.meta, self.state, self.max_k, self.bb, self.idx, self.pval, self.val
        self.shm.close()


def replay_worker_process(replay_shm_name, data_queue, cmd_queue, stop_event, config, progress=None):
    """Owns NumpyReplayBuffer, game ingestion, batch sampling, and replay persistence in its own OS
    process so gpu_process has zero GIL contention between InferenceThread and TrainerThread."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    batch_size = config["training_batch_size"]
    min_batch_size = config["min_batch_size"]
    checkpoint_dir = config["checkpoint_dir"]

    ch = ReplayBatchChannel(replay_shm_name, batch_size)
    replay_buffer = NumpyReplayBuffer(capacity=config["replay_buffer_size"])

    latest_step = find_latest_step(checkpoint_dir)
    if latest_step is not None and config.get("save_replay_buffer", True):
        replay_buffer_path = os.path.join(checkpoint_dir, f"replay_{latest_step:06d}.pkl")
        if os.path.exists(replay_buffer_path):
            with open(replay_buffer_path, "rb") as f:
                loaded_buf = pickle.load(f)
            if hasattr(loaded_buf, "bitboards"):
                replay_buffer = loaded_buf
            else:
                print("[Replay] Converting legacy FEN replay buffer to bitboards...", flush=True)
                replay_buffer = NumpyReplayBuffer.from_legacy(loaded_buf, config["replay_buffer_size"])
            print(f"[Replay] Loaded replay buffer with {len(replay_buffer)} experiences.", flush=True)
        else:
            print(f"[Replay] No replay buffer found at {replay_buffer_path}.", flush=True)

    ch.meta[0] = len(replay_buffer)
    ch.meta[1] = 0
    ch.meta[2] = 0
    ch.meta[3] = 1  # Initialized

    buffer_lock = threading.Lock()
    ingested_total = [0]

    def ingest_games():
        while not stop_event.is_set():
            try:
                item = data_queue.get(timeout=0.5)
            except Empty:
                continue
            bbs, pol_idx, pol_val, offsets, values = item
            n = len(values)
            with buffer_lock:
                replay_buffer.add_game(bbs, pol_idx, pol_val, offsets, values)
                ingested_total[0] += n
                ch.meta[0] = len(replay_buffer)
                ch.meta[1] = ingested_total[0]
                try:
                    ch.meta[2] = data_queue.qsize()
                except NotImplementedError:
                    pass
                if progress is not None:
                    progress[0] += n

    t_ing = threading.Thread(target=ingest_games, name="replay-ingest", daemon=True)
    t_ing.start()

    slot = 0
    num_slots = ReplayBatchChannel.NUM_SLOTS
    try:
        while not stop_event.is_set():
            try:
                while True:
                    cmd, arg = cmd_queue.get_nowait()
                    if cmd == "save" and config.get("save_replay_buffer", True):
                        path = os.path.join(checkpoint_dir, f"replay_{arg:06d}.pkl")
                        try:
                            with buffer_lock:
                                _atomic_pickle_dump(replay_buffer, path)
                        except Exception as e:
                            print(f"[Replay] Error saving replay buffer: {e}", flush=True)
            except Empty:
                pass

            if ch.meta[0] < min_batch_size:
                time.sleep(0.01)
                continue

            produced = False
            for _ in range(num_slots):
                if ch.state[slot] == 0:
                    with buffer_lock:
                        if len(replay_buffer) >= min_batch_size:
                            _, _, _, _, max_k = replay_buffer.sample_batch(
                                batch_size,
                                out_bb=ch.bb[slot],
                                out_idx=ch.idx[slot],
                                out_pval=ch.pval[slot],
                                out_val=ch.val[slot],
                            )
                            ch.max_k[slot] = max_k
                            ch.state[slot] = 1
                            produced = True
                    slot = (slot + 1) % num_slots
                    break
                slot = (slot + 1) % num_slots
            if not produced:
                time.sleep(0.0005)
    finally:
        # Process any final save command sent right at shutdown
        try:
            while True:
                cmd, arg = cmd_queue.get(timeout=0.2)
                if cmd == "save" and config.get("save_replay_buffer", True):
                    path = os.path.join(checkpoint_dir, f"replay_{arg:06d}.pkl")
                    with buffer_lock:
                        _atomic_pickle_dump(replay_buffer, path)
                    print(f"[Replay] Saved final replay buffer to {path}", flush=True)
        except Empty:
            pass
        ch.close()
        data_queue.cancel_join_thread()
        print("[Replay] Shutdown complete.", flush=True)


class SharedMemoryChannel:
    """Zero-copy shared memory channel using a single 64-byte aligned global block."""

    @staticmethod
    def compute_offsets(actor_id, num_actors, games_per_actor):
        """Returns 64-byte-aligned byte offsets for a specific actor's window in the global block."""
        total_games = num_actors * games_per_actor

        status_base = 0
        bs_base = num_actors * 4
        ml_base = num_actors * 8
        ver_base = num_actors * 12
        feat_base = _align64(ver_base + 4)
        pol_base = _align64(feat_base + total_games * BITBOARD_WORDS * 8)
        val_base = _align64(pol_base + total_games * MAX_LEGAL_MOVES * 2)
        idx_base = _align64(val_base + total_games * 4)
        total_size = _align64(idx_base + total_games * MAX_LEGAL_MOVES * 2)

        gpa = games_per_actor
        return {
            "status": status_base + (actor_id * 4),
            "batch_size": bs_base + (actor_id * 4),
            "max_legal": ml_base + (actor_id * 4),
            "model_version": ver_base,
            "features": feat_base + (actor_id * gpa * BITBOARD_WORDS * 8),
            "policy": pol_base + (actor_id * gpa * MAX_LEGAL_MOVES * 2),
            "value": val_base + (actor_id * gpa * 4),
            "legal_index": idx_base + (actor_id * gpa * MAX_LEGAL_MOVES * 2),
            # Global views for inference server
            "global_status": status_base,
            "global_bs": bs_base,
            "global_max_legal": ml_base,
            "global_model_version": ver_base,
            "global_features": feat_base,
            "global_policy": pol_base,
            "global_value": val_base,
            "global_legal_index": idx_base,
            "header_size": feat_base,
            "total_size": total_size,
        }

    @staticmethod
    def compute_shm_size(num_actors, games_per_actor):
        return SharedMemoryChannel.compute_offsets(0, num_actors, games_per_actor)["total_size"]

    def __init__(self, actor_id, num_actors, games_per_actor, shm_name, stop_event=None):
        self.actor_id = actor_id
        self.num_actors = num_actors
        self.games_per_actor = games_per_actor
        self.stop_event = stop_event

        self.shm = shared_memory.SharedMemory(name=shm_name, create=False)
        offsets = self.compute_offsets(actor_id, num_actors, games_per_actor)

        self.status_view = np.ndarray((1,), dtype=np.int32, buffer=self.shm.buf, offset=offsets["status"])
        self.batch_size_view = np.ndarray((1,), dtype=np.int32, buffer=self.shm.buf, offset=offsets["batch_size"])
        self.max_legal_view = np.ndarray((1,), dtype=np.int32, buffer=self.shm.buf, offset=offsets["max_legal"])
        self.model_version_view = np.ndarray((1,), dtype=np.int32, buffer=self.shm.buf, offset=offsets["model_version"])
        self.bitboard_view = np.ndarray(
            (games_per_actor, BITBOARD_WORDS),
            dtype=np.int64, buffer=self.shm.buf, offset=offsets["features"],
        )
        self.policy_view = np.ndarray(
            (games_per_actor, MAX_LEGAL_MOVES),
            dtype=np.float16, buffer=self.shm.buf, offset=offsets["policy"],
        )
        self.legal_index_view = np.ndarray(
            (games_per_actor, MAX_LEGAL_MOVES),
            dtype=np.int16, buffer=self.shm.buf, offset=offsets["legal_index"],
        )
        self.value_view = np.ndarray(
            (games_per_actor,),
            dtype=np.float32, buffer=self.shm.buf, offset=offsets["value"],
        )
        # Inference server returns raw legal-move logits; Rust MCTS applies exact f32 softmax over legal moves.
        self.returns_logits = True

        self._wait_s = 0.0
        self._call_count = 0

    def __call__(self, batch_size=None):
        if batch_size is not None:
            self.batch_size_view[0] = batch_size

        self.status_view[0] = 1  # RequestReady

        t1 = time.perf_counter()
        spin = 0
        while self.status_view[0] != 2:  # Wait for ResponseReady
            spin += 1
            if spin > 200:
                time.sleep(0.0001)
                if spin % 1000 == 0 and self.stop_event and self.stop_event.is_set():
                    raise RuntimeError("Inf server died")

        self.status_view[0] = 0  # Idle
        self._wait_s += time.perf_counter() - t1
        self._call_count += 1
        return self.policy_view, self.value_view

    def close(self):
        self.shm.close()


def inference_process(shm_names, request_ready_events, response_ready_events, model_update_queue, stop_event, config,
                      is_thread=False, capture_lock=None):
    """Pipelined inference server with cudaHostRegister zero-copy DMA, 3-stream overlap, and TRT refit."""
    if not is_thread:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        torch.set_num_threads(config.get("inference_cpu_threads", 2))
    print("[Inference] Starting (Pipelined Selective Mode).", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dynamic = config.get("compile_dynamic", False)
    use_trt = config.get("inference_backend", "compile") == "trt"
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_channels_last = (not use_trt) and device.type == "cuda" and config.get("arch", "resnet") == "resnet"

    num_actors = config["num_actors"]
    games_per_actor = config["games_per_actor"]
    total_games = num_actors * games_per_actor

    net = None
    trt_builder = trt_requests = trt_results = trt_runner = None
    use_trt_cudagraph = use_trt and device.type == "cuda" and config.get("trt_cudagraph", True)
    quant_mode = config.get("quant_mode", "none") or "none"
    se_conv1x1 = bool(config.get("se_conv1x1", False))

    if use_trt:
        from .trt_backend import builder_process, TrtRunner, compute_trt_opt_batch, compute_trt_min_batch
        trt_requests, trt_results = mp.Queue(), mp.Queue()
        cache_tag = f"{quant_mode}{'_c1' if se_conv1x1 else ''}_se{config.get('se_every', 1)}"
        cache_path = os.path.join(config["checkpoint_dir"], f"trt_timing_v3_{cache_tag}.cache")
        trt_builder = mp.Process(
            target=builder_process,
            name="TRT-Builder",
            args=(config, trt_requests, trt_results, cache_path),
            daemon=True,
        )
        trt_builder.start()
        min_batch = compute_trt_min_batch(config)
        opt_batch = compute_trt_opt_batch(config)
        target_rows = opt_batch
    else:
        raw_net = build_net(config).to(device)
        if use_channels_last:
            raw_net = raw_net.to(memory_format=torch.channels_last)
        raw_net.eval()
        min_batch = max(1, min(64, total_games))
        target_actors = max(1, num_actors // 2)
        target_rows = target_actors * games_per_actor
        if device.type == "cuda":
            if not dynamic:
                for name in ("recompile_limit", "cache_size_limit"):
                    if hasattr(torch._dynamo.config, name):
                        setattr(torch._dynamo.config, name, max(getattr(torch._dynamo.config, name), 32))
            net = torch.compile(raw_net, mode="max-autotune", fullgraph=True, dynamic=None if dynamic else False)
        else:
            net = raw_net

    if config.get("inference_target_actors"):
        target_actors_ov = max(1, min(num_actors, int(config["inference_target_actors"])))
        target_rows = target_actors_ov * games_per_actor
    min_batch = min(min_batch, target_rows)

    shm = shared_memory.SharedMemory(name=shm_names[0], create=False)
    offsets = SharedMemoryChannel.compute_offsets(0, num_actors, games_per_actor)
    shm_size = offsets["total_size"]

    status_global = np.ndarray((num_actors,), dtype=np.int32, buffer=shm.buf, offset=offsets["global_status"])
    batch_size_global = np.ndarray((num_actors,), dtype=np.int32, buffer=shm.buf, offset=offsets["global_bs"])
    max_legal_global = np.ndarray((num_actors,), dtype=np.int32, buffer=shm.buf, offset=offsets["global_max_legal"])
    model_version_global = np.ndarray((1,), dtype=np.int32, buffer=shm.buf, offset=offsets["global_model_version"])
    bitboards_global = np.ndarray((total_games, BITBOARD_WORDS), dtype=np.int64, buffer=shm.buf, offset=offsets["global_features"])
    policy_global = np.ndarray((total_games, MAX_LEGAL_MOVES), dtype=np.float16, buffer=shm.buf, offset=offsets["global_policy"])
    value_global = np.ndarray((total_games,), dtype=np.float32, buffer=shm.buf, offset=offsets["global_value"])
    legal_index_global = np.ndarray((total_games, MAX_LEGAL_MOVES), dtype=np.int16, buffer=shm.buf, offset=offsets["global_legal_index"])

    shm_reg = _register_shm_cuda(shm.buf, shm_size) if device.type == "cuda" else None
    shm_pinned = shm_reg is not None
    shm_bb_t = torch.from_numpy(bitboards_global)
    shm_idx_t = torch.from_numpy(legal_index_global)
    shm_pol_t = torch.from_numpy(policy_global)
    shm_val_t = torch.from_numpy(value_global)

    depth = max(1, config.get("inference_pipeline_depth", 2))
    timing = config.get("inference_timing", False)
    gpu_t = {"in": 0.0, "net": 0.0, "out": 0.0, "idle": 0.0, "n": 0, "rows": 0}
    last_done = [None]

    max_slot_rows = total_games
    feat_dtype = torch.float16 if use_trt else (torch.bfloat16 if use_amp else torch.float32)

    # Fixed batch-size buckets for TRT CUDA Graphs or static torch.compile shapes
    if use_trt_cudagraph:
        graph_buckets = _build_batch_buckets(min_batch, target_rows, max_slot_rows, step=128)
    elif (not use_trt) and device.type == "cuda" and (not dynamic):
        graph_buckets = _build_batch_buckets(min_batch, target_rows, max_slot_rows, step=256)
    else:
        graph_buckets = []

    print(
        f"[Inference] backend={'trt' if use_trt else 'compile'} quant={quant_mode} "
        f"target_rows={target_rows} min_batch={min_batch} cudagraph={use_trt_cudagraph} "
        f"shm_pinned={shm_pinned} colocated={is_thread}",
        flush=True,
    )

    slots = []
    for slot_id in range(depth):
        gpu_feats = torch.empty(max_slot_rows, NUM_INPUT_PLANES, 8, 8, dtype=feat_dtype, device=device)
        if use_channels_last:
            gpu_feats = gpu_feats.to(memory_format=torch.channels_last)
        slot = {
            "slot_id": slot_id,
            "gpu_bb": torch.zeros(max_slot_rows, BITBOARD_WORDS, dtype=torch.int64, device=device),
            "gpu_feats": gpu_feats,
            "gpu_idx": torch.zeros(max_slot_rows, MAX_LEGAL_MOVES, dtype=torch.int16, device=device),
            "gpu_pol": torch.empty(max_slot_rows, MAX_LEGAL_MOVES, dtype=torch.float16, device=device),
            "gpu_val": torch.empty(max_slot_rows, dtype=torch.float32, device=device),
            "h2d_done": torch.cuda.Event() if device.type == "cuda" else None,
            "comp_done": torch.cuda.Event() if device.type == "cuda" else None,
            "done": torch.cuda.Event() if device.type == "cuda" else None,
            "ev": [torch.cuda.Event(enable_timing=True) for _ in range(3)] if (timing and device.type == "cuda") else None,
            "end": None,
        }
        if not shm_pinned:
            slot["bb"] = torch.zeros(max_slot_rows, BITBOARD_WORDS, dtype=torch.int64, pin_memory=(device.type == "cuda"))
            slot["idx"] = torch.zeros(max_slot_rows, MAX_LEGAL_MOVES, dtype=torch.int16, pin_memory=(device.type == "cuda"))
            slot["pol"] = torch.empty(max_slot_rows, MAX_LEGAL_MOVES, dtype=torch.float16, pin_memory=(device.type == "cuda"))
            slot["val"] = torch.empty(max_slot_rows, dtype=torch.float32, pin_memory=(device.type == "cuda"))
        slots.append(slot)

    free_slots = deque(slots)
    in_flight = deque()  # (slot, actor_ids, rows, spans)
    IN_PROGRESS = 3

    if device.type == "cuda":
        # Equal stream priority (0) with trainer_stream avoids starving the trainer when inference is 100% busy
        s_h2d = torch.cuda.Stream(priority=0)
        s_comp = torch.cuda.Stream(priority=0)
        s_d2h = torch.cuda.Stream(priority=0)
        if not is_thread:
            with torch.cuda.stream(s_comp):
                expand_bitboards_into(
                    slots[0]["gpu_bb"][: min(target_rows, max_slot_rows)].zero_(),
                    slots[0]["gpu_feats"][: min(target_rows, max_slot_rows)],
                )
            s_comp.synchronize()
    else:
        s_h2d = s_comp = s_d2h = None

    stats = {"rounds": 0, "actors": 0, "rows": 0, "gather_s": 0.0, "wait_s": 0.0, "scatter_s": 0.0}
    stats_t0 = time.perf_counter()
    last_state_dict = None
    rr_cursor = 0

    def _actor_bs(aid: int) -> int:
        bs = int(batch_size_global[aid])
        return bs if (0 < bs <= games_per_actor) else games_per_actor

    def pick_ready_actors(ready):
        """Round-robin variable-batch packing of ready actors up to target_rows."""
        nonlocal rr_cursor
        if len(ready) == 0:
            return ready
        rotated = np.concatenate((ready[ready >= rr_cursor], ready[ready < rr_cursor]))
        chosen = []
        acc = 0
        for aid_np in rotated:
            aid = int(aid_np)
            bs = _actor_bs(aid)
            if chosen and acc + bs > target_rows:
                break
            chosen.append(aid)
            acc += bs
        rr_cursor = (chosen[-1] + 1) % num_actors
        chosen.sort()
        return np.asarray(chosen, dtype=np.int64)

    def launch(actor_ids):
        t0 = time.perf_counter()
        slot = free_slots.popleft()
        status_global[actor_ids] = IN_PROGRESS
        spans, rows = _build_pack_spans(actor_ids, batch_size_global, games_per_actor)
        ml = int(max_legal_global[actor_ids].max())
        if ml < 1 or ml > MAX_LEGAL_MOVES:
            ml = MAX_LEGAL_MOVES

        if device.type == "cuda":
            if shm_pinned:
                with torch.cuda.stream(s_h2d):
                    if timing:
                        slot["ev"][0].record(s_h2d)
                    for src, dst, length in spans:
                        slot["gpu_bb"][dst : dst + length].copy_(shm_bb_t[src : src + length], non_blocking=True)
                        slot["gpu_idx"][dst : dst + length].copy_(shm_idx_t[src : src + length], non_blocking=True)
                    slot["h2d_done"].record(s_h2d)
            else:
                for src, dst, length in spans:
                    slot["bb"][dst : dst + length].copy_(shm_bb_t[src : src + length])
                    slot["idx"][dst : dst + length].copy_(shm_idx_t[src : src + length])
                with torch.cuda.stream(s_h2d):
                    if timing:
                        slot["ev"][0].record(s_h2d)
                    slot["gpu_bb"][:rows].copy_(slot["bb"][:rows], non_blocking=True)
                    slot["gpu_idx"][:rows].copy_(slot["idx"][:rows], non_blocking=True)
                    slot["h2d_done"].record(s_h2d)

            with torch.cuda.stream(s_comp):
                s_comp.wait_event(slot["h2d_done"])
                ran_graph = False
                if use_trt and use_trt_cudagraph and not trt_runner.cudagraph_disabled:
                    bucket = _pick_bucket(rows, graph_buckets)
                    if bucket is not None:
                        if timing:
                            slot["ev"][1].record(s_comp)
                        ran_graph = trt_runner.run_slot_graph(
                            slot["slot_id"],
                            bucket,
                            slot["gpu_bb"],
                            slot["gpu_feats"],
                            slot["gpu_idx"],
                            slot["gpu_pol"],
                            slot["gpu_val"],
                            s_comp,
                            capture_lock=capture_lock,
                        )
                        if ran_graph and timing:
                            slot["ev"][2].record(s_comp)

                if not ran_graph:
                    if use_trt:
                        run_rows = max(rows, min_batch)
                    elif (not dynamic) and graph_buckets:
                        run_rows = _pick_bucket(rows, graph_buckets) or rows
                    else:
                        run_rows = rows
                    feats = expand_bitboards_into(slot["gpu_bb"][:run_rows], slot["gpu_feats"][:run_rows])
                    if timing:
                        slot["ev"][1].record(s_comp)
                    if use_trt:
                        p, v = trt_runner(feats, s_comp)
                    else:
                        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                            p, v = net(feats, return_logits=True)
                    if timing:
                        slot["ev"][2].record(s_comp)
                    idx_l = slot["gpu_idx"][:rows, :ml].long()
                    if p.dtype == torch.float16:
                        torch.gather(p[:rows], 1, idx_l, out=slot["gpu_pol"][:rows, :ml])
                    else:
                        slot["gpu_pol"][:rows, :ml].copy_(torch.gather(p[:rows], 1, idx_l).half())
                    slot["gpu_val"][:rows].copy_(v[:rows].float().view(-1))
                slot["comp_done"].record(s_comp)

            with torch.cuda.stream(s_d2h):
                s_d2h.wait_event(slot["comp_done"])
                if shm_pinned:
                    for src, dst, length in spans:
                        shm_pol_t[src : src + length].copy_(slot["gpu_pol"][dst : dst + length], non_blocking=True)
                        shm_val_t[src : src + length].copy_(slot["gpu_val"][dst : dst + length], non_blocking=True)
                else:
                    slot["pol"][:rows].copy_(slot["gpu_pol"][:rows], non_blocking=True)
                    slot["val"][:rows].copy_(slot["gpu_val"][:rows], non_blocking=True)
                if timing:
                    slot["end"] = torch.cuda.Event(enable_timing=True)
                    slot["end"].record(s_d2h)
                slot["done"].record(s_d2h)
        else:
            for src, dst, length in spans:
                slot["bb"][dst : dst + length].copy_(shm_bb_t[src : src + length])
                slot["idx"][dst : dst + length].copy_(shm_idx_t[src : src + length])
            feats = expand_bitboards_into(slot["bb"][:rows], slot["gpu_feats"][:rows])
            with torch.inference_mode():
                p, v = net(feats, return_logits=True)
            idx_l = slot["idx"][:rows, :ml].long()
            slot["pol"][:rows, :ml].copy_(torch.gather(p, 1, idx_l).half())
            slot["val"][:rows].copy_(v.float().view(-1))

        in_flight.append((slot, actor_ids, rows, spans))
        stats["rounds"] += 1
        stats["actors"] += len(actor_ids)
        stats["rows"] += rows
        stats["gather_s"] += time.perf_counter() - t0

    def finish():
        slot, actor_ids, rows, spans = in_flight.popleft()
        t0 = time.perf_counter()
        if device.type == "cuda":
            slot["done"].synchronize()
        t1 = time.perf_counter()
        if not shm_pinned:
            res_pol = slot["pol"][:rows].numpy()
            res_val = slot["val"][:rows].numpy()
            for src, dst, length in spans:
                policy_global[src : src + length] = res_pol[dst : dst + length]
                value_global[src : src + length] = res_val[dst : dst + length]
        status_global[actor_ids] = 2  # Signal ResponseReady immediately before stats accounting
        if timing and device.type == "cuda":
            e = slot["ev"]
            gpu_t["in"] += e[0].elapsed_time(e[1])
            gpu_t["net"] += e[1].elapsed_time(e[2])
            gpu_t["out"] += e[2].elapsed_time(slot["end"])
            gpu_t["n"] += 1
            gpu_t["rows"] += rows
            if last_done[0] is not None:
                gpu_t["idle"] += max(0.0, last_done[0].elapsed_time(e[0]))
            last_done[0] = slot["end"]
        free_slots.append(slot)
        stats["wait_s"] += t1 - t0
        stats["scatter_s"] += time.perf_counter() - t1

    def trt_poll(block):
        nonlocal trt_runner
        try:
            status, payload, secs = trt_results.get(timeout=1.0) if block else trt_results.get_nowait()
        except Empty:
            return False
        if status == "error":
            print(f"[Inference] TensorRT update failed after {secs:.1f}s, keeping previous engine: {payload}", flush=True)
            return False
        while in_flight:
            finish()
        if status == "engine":
            trt_runner = TrtRunner(payload, total_games, device)
            model_version_global[0] += 1
            print(f"[Inference] TensorRT refittable engine built in {secs:.1f}s (ver={int(model_version_global[0])})", flush=True)
            return True
        if status == "refit" and trt_runner is not None:
            t_r = time.perf_counter()
            if trt_runner.refit(payload):
                model_version_global[0] += 1
                print(
                    f"[Inference] TensorRT engine refitted in {1000 * (time.perf_counter() - t_r):.0f}ms "
                    f"(cpu export {1000 * secs:.0f}ms, ver={int(model_version_global[0])})",
                    flush=True,
                )
                return True
            print("[Inference] TensorRT refit failed, requesting full rebuild...", flush=True)
            if last_state_dict is not None:
                trt_requests.put(("rebuild", last_state_dict))
        return False

    try:
        # Wait for initial model weights
        while not stop_event.is_set():
            try:
                state_dict = model_update_queue.get(timeout=1.0)
                last_state_dict = state_dict
                if use_trt:
                    trt_requests.put(state_dict)
                else:
                    load_weights_compat(net, adapt_state_dict(state_dict, net))
                    model_version_global[0] += 1
                break
            except Empty:
                continue

        if use_trt:
            while not stop_event.is_set() and trt_runner is None:
                trt_poll(block=True)
                if not trt_builder.is_alive() and trt_runner is None:
                    raise RuntimeError("TensorRT builder process died")

        if device.type == "cuda" and not dynamic and not use_trt:
            t0 = time.perf_counter()
            with torch.cuda.stream(s_comp), torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=use_amp
            ):
                for r in graph_buckets:
                    feats = expand_bitboards_into(slots[0]["gpu_bb"][:r].zero_(), slots[0]["gpu_feats"][:r])
                    net(feats, return_logits=True)
            s_comp.synchronize()
            print(f"[Inference] Compiled {len(graph_buckets)} batch buckets in {time.perf_counter() - t0:.0f}s", flush=True)

        while not stop_event.is_set():
            if use_trt:
                try:
                    while True:
                        state_dict = model_update_queue.get_nowait()
                        last_state_dict = state_dict
                        trt_requests.put(state_dict)
                except Empty:
                    pass
                trt_poll(block=False)
            elif not model_update_queue.empty():
                while in_flight:
                    finish()
                updated = False
                try:
                    while True:
                        state_dict = model_update_queue.get_nowait()
                        load_weights_compat(net, adapt_state_dict(state_dict, net))
                        updated = True
                except Empty:
                    pass
                if updated:
                    model_version_global[0] += 1

            now = time.perf_counter()
            if now - stats_t0 >= 30.0:
                dt = now - stats_t0
                r = max(1, stats["rounds"])
                print(
                    f"[Inference] rounds/s={stats['rounds']/dt:.1f} actors/round={stats['actors']/r:.2f} "
                    f"rows/round={stats['rows']/r:.0f} gather={1000*stats['gather_s']/r:.2f}ms "
                    f"wait_gpu={1000*stats['wait_s']/r:.2f}ms scatter={1000*stats['scatter_s']/r:.2f}ms depth={depth}",
                    flush=True,
                )
                if timing and gpu_t["n"]:
                    n = gpu_t["n"]
                    busy = gpu_t["in"] + gpu_t["net"] + gpu_t["out"]
                    print(
                        f"[Inference] GPU per round: input={gpu_t['in']/n:.2f}ms net={gpu_t['net']/n:.2f}ms "
                        f"output={gpu_t['out']/n:.2f}ms idle_between={gpu_t['idle']/n:.2f}ms rows/round={gpu_t['rows']/n:.0f} "
                        f"busy={100*busy/(busy+gpu_t['idle']):.1f}%",
                        flush=True,
                    )
                    gpu_t.update(dict.fromkeys(gpu_t, 0.0))
                stats = dict.fromkeys(stats, 0)
                stats_t0 = now

            if in_flight and (device.type != "cuda" or in_flight[0][0]["done"].query() or not free_slots):
                finish()
                continue

            ready_indices = np.flatnonzero(status_global == 1)
            if len(ready_indices) == 0 or not free_slots:
                time.sleep(0)
                continue

            in_flight_actors = sum(len(item[1]) for item in in_flight)
            ready_rows = sum(_actor_bs(int(a)) for a in ready_indices)
            if ready_rows >= target_rows or (len(ready_indices) + in_flight_actors >= num_actors):
                launch(pick_ready_actors(ready_indices))
            elif not in_flight:
                t_w = time.perf_counter()
                while ready_rows < target_rows and len(ready_indices) < num_actors and (time.perf_counter() - t_w < 0.0004):
                    ready_indices = np.flatnonzero(status_global == 1)
                    ready_rows = sum(_actor_bs(int(a)) for a in ready_indices)
                launch(pick_ready_actors(ready_indices))
            else:
                time.sleep(0)
    finally:
        if use_trt and trt_builder is not None:
            try:
                trt_requests.put_nowait(None)
            except Exception:
                pass
            trt_builder.join(timeout=10)
            if trt_builder.is_alive():
                trt_builder.terminate()
        if shm_reg is not None:
            cudart, _c_buf, ptr = shm_reg
            try:
                cudart.cudaHostUnregister(ctypes.c_void_p(ptr))
            except Exception:
                pass
            del shm_reg, _c_buf
        del shm_bb_t, shm_idx_t, shm_pol_t, shm_val_t
        del status_global, batch_size_global, max_legal_global, model_version_global
        del bitboards_global, policy_global, value_global, legal_index_global
        shm.close()
        print("[Inference] Shutdown complete.", flush=True)


def logging_process(log_queue, stop_event, config):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    print("[Logger] Starting.")
    run_dir = os.path.join(config["checkpoint_dir"], config["run"])
    os.makedirs(run_dir, exist_ok=True)
    stats_path = os.path.join(run_dir, "logger_stats.pkl")

    total_checkmates = 0
    total_stalemates = 0
    total_draw_max_moves = 0
    total_draw_fifty_moves = 0
    total_draw_threefold = 0
    total_draw_material = 0
    total_draws_other = 0
    total_moves_played = 0
    game_lengths = []
    checkmate_lengths = []
    white_first_moves = Counter()
    black_first_moves = Counter()

    persist_stats = not config.get("no_wandb", False)
    wandb_id = None
    if persist_stats and os.path.exists(stats_path):
        try:
            with open(stats_path, "rb") as f:
                saved_stats = pickle.load(f)
                total_checkmates = saved_stats.get("total_checkmates", 0)
                total_stalemates = saved_stats.get("total_stalemates", 0)
                total_draw_max_moves = saved_stats.get("total_draw_max_moves", 0)
                total_draw_fifty_moves = saved_stats.get("total_draw_fifty_moves", 0)
                total_draw_threefold = saved_stats.get("total_draw_threefold", 0)
                total_draw_material = saved_stats.get("total_draw_material", 0)
                total_draws_other = saved_stats.get("total_draws_other", 0)
                total_moves_played = saved_stats.get("total_moves_played", 0)
                white_first_moves = saved_stats.get("white_first_moves", Counter())
                black_first_moves = saved_stats.get("black_first_moves", Counter())
                wandb_id = saved_stats.get("wandb_id")
            print(f"[Logger] Resumed statistics from {stats_path}")
        except Exception as e:
            print(f"[Logger] Could not load stats from {stats_path}: {e}")

    use_wandb = not config.get("no_wandb", False)
    if wandb_id is None:
        wandb_id = config["run"]

    wandb_run = (
        wandb.init(
            project="nano-alpha-zero",
            name=config["run"],
            id=wandb_id,
            resume="allow",
            config=config,
        )
        if use_wandb
        else None
    )

    if wandb_run:
        wandb_id = wandb_run.id

    THROUGHPUT_EVERY_S = 30.0
    tp_t0 = time.time()
    tp_moves = 0
    tp_first_t = tp_last_t = None
    tp_search_s = tp_loop_s = tp_wait_s = 0.0
    tp_nn_evals = tp_cache_hits = tp_dedup_hits = 0
    tp_step0 = last_train_step = None
    tp_ingest0 = last_ingested = None

    while True:
        now = time.time()
        if now - tp_t0 >= THROUGHPUT_EVERY_S:
            dt = now - tp_t0
            busy = tp_search_s + tp_loop_s
            total_leaves = tp_nn_evals + tp_cache_hits + tp_dedup_hits
            stats = {
                "throughput/selfplay_moves_per_sec": tp_moves / (tp_last_t - tp_first_t)
                if tp_first_t and tp_last_t > tp_first_t
                else 0.0,
                "throughput/train_steps_per_sec": (last_train_step - tp_step0) / dt if tp_step0 is not None else 0.0,
                "throughput/trainer_intake_per_sec": (last_ingested - tp_ingest0) / dt if tp_ingest0 is not None else 0.0,
                "throughput/actor_nn_wait_frac": tp_wait_s / busy if busy else 0.0,
                "throughput/actor_search_cpu_frac": (tp_search_s - tp_wait_s) / busy if busy else 0.0,
                "throughput/actor_python_loop_frac": tp_loop_s / busy if busy else 0.0,
                "throughput/evals_per_move": tp_nn_evals / tp_moves if tp_moves else 0.0,
                "throughput/cache_saved_frac": (tp_cache_hits + tp_dedup_hits) / total_leaves if total_leaves else 0.0,
            }
            print("[Throughput] " + "  ".join(f"{k.split('/')[1]}={v:.3f}" for k, v in stats.items()), flush=True)
            if wandb_run and last_train_step is not None:
                if last_train_step >= wandb_run.step:
                    wandb_run.log(stats, step=last_train_step)
            tp_t0, tp_moves, tp_search_s, tp_loop_s, tp_wait_s = now, 0, 0.0, 0.0, 0.0
            tp_nn_evals = tp_cache_hits = tp_dedup_hits = 0
            tp_first_t = tp_last_t
            tp_step0 = last_train_step
            tp_ingest0 = last_ingested
        try:
            msg = log_queue.get(timeout=1.0)
            mtype = msg["type"]
            if mtype == "actor_progress":
                if tp_first_t is None:
                    tp_first_t = tp_last_t = msg["t"]
                else:
                    tp_moves += msg["moves"]
                    tp_last_t = msg["t"]
                tp_search_s += msg["search_s"]
                tp_loop_s += msg["loop_s"]
                tp_wait_s += msg["nn_wait_s"]
                tp_nn_evals += msg.get("nn_evals", 0)
                tp_cache_hits += msg.get("cache_hits", 0)
                tp_dedup_hits += msg.get("dedup_hits", 0)
            elif mtype == "game_result":
                status = msg.get("status", "Unknown")
                if status == "Checkmate" or msg.get("checkmate"):
                    total_checkmates += 1
                    if "game_length" in msg:
                        checkmate_lengths.append(msg["game_length"])
                elif status == "Stalemate":
                    total_stalemates += 1
                elif status == "DrawMaxMoves":
                    total_draw_max_moves += 1
                elif status == "DrawFiftyMoveRule":
                    total_draw_fifty_moves += 1
                elif status == "DrawThreefoldRepetition":
                    total_draw_threefold += 1
                elif status == "DrawInsufficientMaterial":
                    total_draw_material += 1
                else:
                    total_draws_other += 1
                if "game_length" in msg:
                    game_lengths.append(msg["game_length"])
                if "white_first_move" in msg:
                    white_first_moves[msg["white_first_move"]] += 1
                if "black_first_move" in msg:
                    black_first_moves[msg["black_first_move"]] += 1
            elif mtype == "actor_shutdown":
                total_moves_played += msg.get("moves", 0)
            elif mtype == "train_stats":
                step = msg.get("step")
                last_train_step = step
                last_ingested = msg["data"].get("buffer/ingested_total")
                if tp_step0 is None:
                    tp_step0 = step
                    tp_ingest0 = last_ingested
                log_dict = msg.get("data", {})

                log_dict["game/checkmates"] = total_checkmates
                log_dict["game/stalemates"] = total_stalemates
                log_dict["game/draw_max_moves"] = total_draw_max_moves
                log_dict["game/draw_fifty_moves"] = total_draw_fifty_moves
                log_dict["game/draw_threefold"] = total_draw_threefold
                log_dict["game/draw_material"] = total_draw_material
                if game_lengths:
                    log_dict["game/avg_length"] = sum(game_lengths) / len(game_lengths)
                    log_dict["game/max_length"] = max(game_lengths)
                    log_dict["game/min_length"] = min(game_lengths)
                    game_lengths = []

                if checkmate_lengths:
                    log_dict["game/checkmate_avg_length"] = float(np.mean(checkmate_lengths))
                    log_dict["game/checkmate_std_length"] = float(np.std(checkmate_lengths))
                    checkmate_lengths = []

                for move, count in white_first_moves.most_common(10):
                    log_dict[f"opening/white_{move}"] = count
                for move, count in black_first_moves.most_common(10):
                    log_dict[f"opening/black_{move}"] = count

                if wandb_run:
                    if step > wandb_run.step or wandb_run.step == 0:
                        wandb_run.log(log_dict, step=step)
                else:
                    if "game/checkmate_avg_length" in log_dict:
                        print(
                            f"[Logger Checkpoints] Step {step} | Checkmate stats: "
                            f"avg={log_dict['game/checkmate_avg_length']:.2f}, "
                            f"std={log_dict['game/checkmate_std_length']:.2f}"
                        )
        except Empty:
            if stop_event.is_set():
                break
            continue

    total_games = (
        total_checkmates
        + total_stalemates
        + total_draw_max_moves
        + total_draw_fifty_moves
        + total_draw_threefold
        + total_draw_material
        + total_draws_other
    )
    print(f"\n[Logger] Run finished. Total games played by actors: {total_games}")
    print(f"[Logger] Total individual moves generated across all active boards: {total_moves_played}")
    print(
        f"[Logger] Checkmates: {total_checkmates}, Stalemates: {total_stalemates}, "
        f"MaxMove: {total_draw_max_moves}, 50Move: {total_draw_fifty_moves}, "
        f"3Fold: {total_draw_threefold}, Material: {total_draw_material}"
    )

    if persist_stats:
        try:
            saved_stats = {
                "total_checkmates": total_checkmates,
                "total_stalemates": total_stalemates,
                "total_draw_max_moves": total_draw_max_moves,
                "total_draw_fifty_moves": total_draw_fifty_moves,
                "total_draw_threefold": total_draw_threefold,
                "total_draw_material": total_draw_material,
                "total_draws_other": total_draws_other,
                "total_moves_played": total_moves_played,
                "white_first_moves": white_first_moves,
                "black_first_moves": black_first_moves,
                "wandb_id": wandb_id,
            }
            tmp_path = f"{stats_path}.tmp.{os.getpid()}"
            with open(tmp_path, "wb") as f:
                pickle.dump(saved_stats, f)
            os.replace(tmp_path, stats_path)
            print(f"[Logger] Saved persistent statistics to {stats_path}")
        except Exception as e:
            print(f"[Logger] Error saving stats to {stats_path}: {e}")

    if wandb_run:
        wandb_run.finish()
    print("[Logger] Shutdown complete.")


def actor_process(process_id, shm_name, request_ready, response_ready, data_queue, log_queue, stop_event, config, progress=None):
    """Actor process: CPU-only, uses SharedMemoryChannel for zero-copy inference and packs games as bitboards."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)

    num_actors = config["num_actors"]
    rayon_threads = max(2, (os.cpu_count() or 4) // max(1, num_actors))
    os.environ["RAYON_NUM_THREADS"] = str(rayon_threads)

    mcts = MCTS(
        c_puct=config.get("c_puct", 4.0),
        dirichlet_epsilon=config.get("dirichlet_epsilon", 0.25),
        dirichlet_alpha=config.get("dirichlet_alpha", 0.3),
        use_gumbel=config.get("use_gumbel", False),
        c_visit=config.get("c_visit", 50.0),
        c_scale=config.get("c_scale", 0.1),
        max_num_considered_actions=config.get("max_num_considered_actions", 16),
        eval_cache_size=int(config.get("eval_cache_size", 65536)),
        dedup_batch=bool(config.get("dedup_batch", True)),
    )
    use_gumbel = config.get("use_gumbel", False)
    draw_penalty = float(config.get("draw_penalty", 0.0))
    draw_keep_prob = float(config.get("draw_keep_prob", 1.0))
    num_random_moves = config.get("opening_random_moves", 0)
    opening_random_prob = float(config.get("opening_random_prob", 1.0))
    opening_full_plies = int(config.get("opening_full_plies", 0))
    opening_temp_plies = config.get("opening_temp_plies", 0)
    opening_temperature = config.get("opening_temperature", 1.0)
    inv_open_temp = 1.0 / opening_temperature if opening_temperature > 0 else 1.0

    full_sims = int(config["mcts_simulations"])
    full_max_c = int(config.get("max_num_considered_actions", 16))
    playout_cap_prob = float(config.get("playout_cap_prob", 1.0))
    fast_sims = int(config.get("fast_simulations", 8))
    fast_max_c = int(config.get("fast_max_considered", 4))
    fast_gumbel_scale = float(config.get("fast_gumbel_scale", 0.0))
    use_playout_cap = playout_cap_prob < 1.0

    nn_evaluator = SharedMemoryChannel(process_id, num_actors, config["games_per_actor"], shm_name, stop_event)

    num_parallel_games = config["games_per_actor"]
    boards = [ChessBoard() for _ in range(num_parallel_games)]
    game_histories = [[] for _ in range(num_parallel_games)]
    game_plies = [0] * num_parallel_games
    first_moves = [{} for _ in range(num_parallel_games)]
    use_random_open = [bool(np.random.random() < opening_random_prob) for _ in range(num_parallel_games)]
    total_games_played_by_actor = 0
    mcts_search_calls = 0

    t_search_total = 0.0
    t_move_total = 0.0
    prev_cache_stats = (0, 0, 0, 0)

    time.sleep(2)

    max_per_step = config.get("max_positions_per_step")
    while not stop_event.is_set():
        if max_per_step and progress is not None:
            while (progress[0] > config["min_batch_size"] + max_per_step * progress[1]) and not stop_event.is_set():
                time.sleep(0.01)
            if stop_event.is_set():
                break

        t0_search = time.perf_counter()
        try:
            if use_playout_cap:
                record_pos = np.random.random(num_parallel_games) < playout_cap_prob
                if opening_full_plies > 0:
                    is_full = [bool(record_pos[i]) or (boards[i].move_count < opening_full_plies) for i in range(num_parallel_games)]
                else:
                    is_full = record_pos
                sim_budgets = [full_sims if f else fast_sims for f in is_full]
                gumbel_scales = [1.0 if f else fast_gumbel_scale for f in is_full]
                max_c_list = [full_max_c if f else fast_max_c for f in is_full]
                target_idx, target_val, target_offsets, search_actions = mcts.search_sparse(
                    boards,
                    full_sims,
                    nn_evaluator,
                    sim_budgets=sim_budgets,
                    gumbel_scales=gumbel_scales,
                    max_considered_per_board=max_c_list,
                )
            else:
                record_pos = None
                is_full = None
                target_idx, target_val, target_offsets, search_actions = mcts.search_sparse(
                    boards, full_sims, nn_evaluator
                )
            t1_search = time.perf_counter()
            t_search_total += t1_search - t0_search
            mcts_search_calls += 1
            cur_cache_stats = mcts.cache_stats()
            d_hits = cur_cache_stats[0] - prev_cache_stats[0]
            d_dedup = cur_cache_stats[1] - prev_cache_stats[1]
            d_evals = cur_cache_stats[2] - prev_cache_stats[2]
            prev_cache_stats = cur_cache_stats
            try:
                log_queue.put_nowait(
                    {
                        "type": "actor_progress",
                        "moves": num_parallel_games,
                        "t": time.time(),
                        "search_s": t_search_total,
                        "loop_s": t_move_total,
                        "nn_wait_s": nn_evaluator._wait_s,
                        "cache_hits": d_hits,
                        "dedup_hits": d_dedup,
                        "nn_evals": d_evals,
                    }
                )
            except Full:
                pass
            t_search_total = t_move_total = nn_evaluator._wait_s = 0.0
        except Exception as e:
            if stop_event.is_set():
                break
            print(f"[Actor {process_id}] Error during MCTS search: {e}.", flush=True)
            stop_event.set()
            break

        # Extract all board bitboards in one Rust call (eliminates 1024 FEN string allocations per move)
        batch_bbs = ChessBoard.batch_to_bitboards(boards)

        for i in range(num_parallel_games):
            current_board = boards[i]
            start, end = int(target_offsets[i]), int(target_offsets[i + 1])
            nz_idx = target_idx[start:end]
            nz_val = target_val[start:end]
            mover_is_white = current_board.turn == Player.White
            game_plies[i] += 1
            if (not use_playout_cap) or record_pos[i]:
                game_histories[i].append((batch_bbs[i], nz_idx, nz_val, mover_is_white))

            move_uci = None
            mc = current_board.move_count
            if num_random_moves > 0 and use_random_open[i] and mc < num_random_moves:
                move_uci = np.random.choice(current_board.get_legal_moves())
                new_board = current_board.make_move(move_uci)
            elif use_gumbel and mc < opening_temp_plies and len(nz_idx) > 0:
                w = np.power(np.maximum(nz_val.astype(np.float64), 0.0), inv_open_temp)
                w_sum = w.sum()
                if w_sum > 0.0 and np.isfinite(w_sum):
                    k = np.random.choice(len(w), p=w / w_sum)
                else:
                    k = np.random.randint(len(w))
                chosen = int(nz_idx[k])
                if mc <= 1:
                    move_uci = get_move_uci_from_index(current_board, chosen)
                new_board = current_board.make_move_index(chosen)
            elif use_gumbel:
                chosen = int(search_actions[i])
                new_board = current_board.make_move_index(chosen)
            else:
                policy = np.zeros(POLICY_SIZE, dtype=np.float32)
                policy[nz_idx] = nz_val
                move_uci = select_move(policy, current_board, config)
                new_board = current_board.make_move(move_uci)

            if mc <= 1:
                if move_uci is None:
                    move_uci = get_move_uci_from_index(current_board, int(search_actions[i]))
                first_moves[i]["white" if mc == 0 else "black"] = move_uci

            boards[i] = new_board
            status = new_board.get_game_status()

            if status != GameStatus.Ongoing:
                total_games_played_by_actor += 1
                hist = game_histories[i]
                true_game_len = game_plies[i]
                rec_len = len(hist)

                try:
                    log_queue.put_nowait(
                        {
                            "type": "game_result",
                            "status": str(status).split(".")[-1],
                            "actor_id": process_id,
                            "game_length": true_game_len,
                            "white_first_move": first_moves[i].get("white", ""),
                            "black_first_move": first_moves[i].get("black", ""),
                        }
                    )
                except Full:
                    pass

                is_mate = status == GameStatus.Checkmate
                if rec_len == 0 or (not is_mate and draw_keep_prob < 1.0 and np.random.rand() > draw_keep_prob):
                    boards[i] = ChessBoard()
                    game_histories[i] = []
                    game_plies[i] = 0
                    first_moves[i] = {}
                    use_random_open[i] = bool(np.random.random() < opening_random_prob)
                    continue

                # Pack recorded game positions into 5 contiguous numpy arrays (fast pickle, zero FEN strings)
                bbs = np.stack([h[0] for h in hist], axis=0)
                lengths = [len(h[1]) for h in hist]
                offsets = np.empty(rec_len + 1, dtype=np.int32)
                offsets[0] = 0
                np.cumsum(lengths, out=offsets[1:])
                if offsets[-1] > 0:
                    pol_idx = np.concatenate([h[1] for h in hist])
                    pol_val = np.concatenate([h[2] for h in hist])
                else:
                    pol_idx = np.empty(0, dtype=np.int16)
                    pol_val = np.empty(0, dtype=np.float32)

                if is_mate:
                    # Winner is `mover_is_white` (the side that just delivered checkmate).
                    values = np.fromiter(
                        (1.0 if h[3] == mover_is_white else -1.0 for h in hist),
                        dtype=np.float32,
                        count=rec_len,
                    )
                else:
                    values = np.full(rec_len, -draw_penalty, dtype=np.float32)

                if not _put_with_stop(data_queue, (bbs, pol_idx, pol_val, offsets, values), stop_event):
                    break

                boards[i] = ChessBoard()
                game_histories[i] = []
                game_plies[i] = 0
                first_moves[i] = {}
                use_random_open[i] = bool(np.random.random() < opening_random_prob)

        t_move_total += time.perf_counter() - t1_search

    try:
        log_queue.put(
            {
                "type": "actor_shutdown",
                "actor_id": process_id,
                "moves": mcts_search_calls * num_parallel_games,
            },
            timeout=1.0,
        )
    except Full:
        pass
    nn_evaluator.close()
    data_queue.cancel_join_thread()
    log_queue.cancel_join_thread()
    print(
        f"[Actor {process_id}] Shutting down. Played {total_games_played_by_actor} games "
        f"and called mcts.search {mcts_search_calls} times."
    )


def learning_rate(step, config):
    """Warmup-stable-decay learning rate schedule."""
    base = config.get("lr", 8e-4)
    warmup = config.get("warmup_steps", 1000)
    if step < warmup:
        return base * (step + 1) / warmup
    start, end = config.get("lr_decay_start"), config.get("lr_decay_end")
    if start is None or end is None or step < start:
        return base
    lr_min = config.get("lr_min")
    if lr_min is None:
        lr_min = base / 25
    t = min(1.0, (step - start) / max(1, end - start))
    if config.get("lr_decay_shape", "cosine") == "linear":
        return base + (lr_min - base) * t
    return lr_min + (base - lr_min) * 0.5 * (1 + math.cos(math.pi * t))


def _atomic_pickle_dump(obj, path):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def trainer_process(data_queue, log_queue, model_update_queue, stop_event, config, progress=None,
                    is_thread=False, capture_lock=None, replay_shm_name=None, replay_cmd_queue=None):
    if not is_thread:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    print("[Trainer] Starting.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_channels_last = device.type == "cuda" and config.get("arch", "resnet") == "resnet"
    train_stream = torch.cuda.Stream(priority=0) if (device.type == "cuda" and is_thread) else None
    use_external_replay = replay_shm_name is not None

    raw_net = build_net(config).to(device)
    if use_channels_last:
        raw_net = raw_net.to(memory_format=torch.channels_last)

    optimizer = optim.AdamW(
        raw_net.parameters(),
        lr=config.get("lr", 8e-4),
        weight_decay=config.get("weight_decay", 1e-4),
        fused=(device.type == "cuda"),
    )

    checkpoint_dir = config["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    replay_buffer = None if use_external_replay else NumpyReplayBuffer(capacity=config["replay_buffer_size"])
    step = 0
    total_training_time = 0.0

    latest_step = find_latest_step(checkpoint_dir)
    if latest_step is not None:
        print(f"[Trainer] Resuming training from step {latest_step}", flush=True)
        model_state, optimizer_state, metadata = load_checkpoint(checkpoint_dir, latest_step, device)
        load_weights_compat(raw_net, clean_state_dict(model_state))
        if optimizer_state:
            optimizer.load_state_dict(optimizer_state)
            if device.type == "cuda":
                # Resuming an older non-fused checkpoint overwrites param_groups['fused'] with None/False,
                # which combined with map_location=cuda causes 115 per-param step.item() syncs (~1.1s/step!).
                for pg in optimizer.param_groups:
                    pg["fused"] = True
                    pg["foreach"] = None
                for p, st in optimizer.state.items():
                    if "step" in st and isinstance(st["step"], torch.Tensor):
                        st["step"] = st["step"].to(device=device, dtype=torch.float32)
                    if use_channels_last and p.ndim == 4:
                        for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                            if k in st and isinstance(st[k], torch.Tensor):
                                st[k] = st[k].to(memory_format=torch.channels_last)
        step = latest_step
        total_training_time = metadata.get("total_training_time", 0.0)
        print(
            f"[Trainer] Loaded model and optimizer state from step {step}. "
            f"Total training time: {total_training_time:.2f}s",
            flush=True,
        )

        if not use_external_replay and config.get("save_replay_buffer", True):
            replay_buffer_path = os.path.join(checkpoint_dir, f"replay_{latest_step:06d}.pkl")
            if os.path.exists(replay_buffer_path):
                with open(replay_buffer_path, "rb") as f:
                    loaded_buf = pickle.load(f)
                if hasattr(loaded_buf, "bitboards"):
                    replay_buffer = loaded_buf
                else:
                    print("[Trainer] Converting legacy FEN replay buffer to bitboards...", flush=True)
                    replay_buffer = NumpyReplayBuffer.from_legacy(loaded_buf, config["replay_buffer_size"])
                print(f"[Trainer] Loaded replay buffer with {len(replay_buffer)} experiences.", flush=True)
            else:
                print(f"[Trainer] No replay buffer found at {replay_buffer_path}.", flush=True)

    if (config.get("quant_mode", "none") or "none") != "none" and has_uncalibrated_quant(raw_net):
        # Populate ActFakeQuant scales before exporting the initial quantized TRT engine
        if (not use_external_replay) and len(replay_buffer) >= 64:
            cal_bb, _, _, _, _ = replay_buffer.sample_batch(min(512, len(replay_buffer)))
            cal_bb_t = torch.from_numpy(cal_bb).to(device)
        else:
            rng_cal = np.random.default_rng(0)
            cal_boards = []
            for _ in range(128):
                b = ChessBoard()
                for _ in range(int(rng_cal.integers(0, 40))):
                    mvs = b.get_legal_moves()
                    if b.get_game_status() != GameStatus.Ongoing:
                        break
                    b = b.make_move(mvs[int(rng_cal.integers(len(mvs)))])
                cal_boards.append(b)
            cal_bb_t = torch.from_numpy(ChessBoard.batch_to_bitboards(cal_boards)).to(device)
        cal_x = expand_bitboards(cal_bb_t, dtype=torch.float32)
        if use_channels_last:
            cal_x = cal_x.to(memory_format=torch.channels_last)
        calibrate_quant_scales(raw_net, cal_x, batch_size=128)
        del cal_bb_t, cal_x
        print(f"[Trainer] Calibrated {config['quant_mode']} activation scales before startup.", flush=True)

    if device.type == "cuda":
        compile_mode = config.get("trainer_compile_mode", "reduce-overhead")
        print(f"[Trainer] Compiling model for training (mode={compile_mode}, channels_last={use_channels_last})...", flush=True)
        net = torch.compile(raw_net, mode=compile_mode)
    else:
        net = raw_net

    if step == 0 and not config.get("profile", False):
        print("[Trainer] Starting new training run. Saving initial state.", flush=True)
        metadata = {"step": 0, "config": config, "total_training_time": 0.0}
        save_checkpoint(checkpoint_dir, 0, raw_net.state_dict(), optimizer.state_dict(), metadata)

    # Push initial weights to inference server
    _put_with_stop(
        model_update_queue,
        {k: v.detach().cpu() for k, v in raw_net.state_dict().items()},
        stop_event,
    )

    batch_size = config["training_batch_size"]
    min_batch_size = config["min_batch_size"]
    target_ratio = float(config.get("train_ratio", 1.0))
    grad_clip = float(config.get("grad_clip", 1.0))
    log_every = max(1, int(config["log_every"]))
    training_started = False

    gpu_bb = torch.empty((batch_size, BITBOARD_WORDS), dtype=torch.int64, device=device)
    gpu_state = torch.empty(
        (batch_size, NUM_INPUT_PLANES, 8, 8),
        dtype=torch.bfloat16 if use_amp else torch.float32,
        device=device,
    )
    if use_channels_last:
        gpu_state = gpu_state.to(memory_format=torch.channels_last)
    gpu_idx = torch.empty((batch_size, MAX_LEGAL_MOVES), dtype=torch.int16, device=device)
    gpu_pval = torch.empty((batch_size, MAX_LEGAL_MOVES), dtype=torch.float32, device=device)
    gpu_val = torch.empty((batch_size, 1), dtype=torch.float32, device=device)

    replay_ch = replay_shm_reg = None
    ext_bb_t = ext_idx_t = ext_pval_t = ext_val_t = None
    h2d_ev = torch.cuda.Event() if device.type == "cuda" else None
    cur_slot = 0
    prev_ingested = 0

    if use_external_replay:
        replay_ch = ReplayBatchChannel(replay_shm_name, batch_size)
        replay_shm_reg = _register_shm_cuda(replay_ch.shm.buf, replay_ch.total_size) if device.type == "cuda" else None
        ext_bb_t = torch.from_numpy(replay_ch.bb)
        ext_idx_t = torch.from_numpy(replay_ch.idx)
        ext_pval_t = torch.from_numpy(replay_ch.pval)
        ext_val_t = torch.from_numpy(replay_ch.val)
        while not stop_event.is_set() and replay_ch.meta[3] == 0:
            time.sleep(0.01)
    else:
        pin = device.type == "cuda"
        pin_bb = torch.empty((batch_size, BITBOARD_WORDS), dtype=torch.int64, pin_memory=pin)
        pin_idx = torch.empty((batch_size, MAX_LEGAL_MOVES), dtype=torch.int16, pin_memory=pin)
        pin_pval = torch.empty((batch_size, MAX_LEGAL_MOVES), dtype=torch.float32, pin_memory=pin)
        pin_val = torch.empty(batch_size, dtype=torch.float32, pin_memory=pin)
        pin_bb_np = pin_bb.numpy()
        pin_idx_np = pin_idx.numpy()
        pin_pval_np = pin_pval.numpy()
        pin_val_np = pin_val.numpy()

        buffer_lock = threading.Lock()
        ingested = {"pending": 0, "total": 0}

        def ingest_games():
            while not stop_event.is_set():
                try:
                    item = data_queue.get(timeout=0.5)
                except Empty:
                    continue
                bbs, pol_idx, pol_val, offsets, values = item
                n = len(values)
                with buffer_lock:
                    replay_buffer.add_game(bbs, pol_idx, pol_val, offsets, values)
                    ingested["pending"] += n
                    ingested["total"] += n
                    if progress is not None:
                        progress[0] += n

        threading.Thread(target=ingest_games, name="ingest", daemon=True).start()

    samples_collected = 0.0
    time_last_train = time.time()
    last_fill_report = time.time()

    from contextlib import nullcontext
    stream_ctx = torch.cuda.stream(train_stream) if train_stream is not None else nullcontext()
    cap_lock_ctx = capture_lock if capture_lock is not None else nullcontext()

    try:
        with stream_ctx:
            while not stop_event.is_set():
                if use_external_replay:
                    buf_len = int(replay_ch.meta[0])
                    tot_ing = int(replay_ch.meta[1])
                    new_samples = tot_ing - prev_ingested
                    prev_ingested = tot_ing
                else:
                    with buffer_lock:
                        new_samples = ingested["pending"]
                        ingested["pending"] = 0
                        buf_len = len(replay_buffer)
                        tot_ing = ingested["total"]

                if not training_started:
                    if buf_len >= min_batch_size:
                        print("[Trainer] Minimum buffer size reached. Starting training.", flush=True)
                        training_started = True
                        time_last_train = time.time()
                        samples_collected = 0.0
                    else:
                        if time.time() - last_fill_report >= 30:
                            print(f"[Trainer] Filling replay buffer: {buf_len:,} / {min_batch_size:,} positions", flush=True)
                            last_fill_report = time.time()
                        time.sleep(1)
                        continue

                samples_collected += new_samples
                num_updates = int((samples_collected * target_ratio) // batch_size)
                if num_updates < 1:
                    time.sleep(0.005)
                    continue

                train_dt = time.time() - time_last_train
                samples_per_sec = samples_collected / train_dt if train_dt > 0 else 0.0

                for _ in range(num_updates):
                    if stop_event.is_set():
                        break
                    update_t0 = time.time()

                    if use_external_replay:
                        while replay_ch.state[cur_slot] != 1:
                            if stop_event.is_set():
                                break
                            time.sleep(0.0002)
                        if stop_event.is_set():
                            break
                        max_k = int(replay_ch.max_k[cur_slot])
                        src_bb = ext_bb_t[cur_slot]
                        src_idx = ext_idx_t[cur_slot, :, :max_k]
                        src_pval = ext_pval_t[cur_slot, :, :max_k]
                        src_val = ext_val_t[cur_slot]
                    else:
                        with buffer_lock:
                            _, _, _, _, max_k = replay_buffer.sample_batch(
                                batch_size,
                                out_bb=pin_bb_np,
                                out_idx=pin_idx_np,
                                out_pval=pin_pval_np,
                                out_val=pin_val_np,
                            )
                        src_bb = pin_bb
                        src_idx = pin_idx[:, :max_k]
                        src_pval = pin_pval[:, :max_k]
                        src_val = pin_val

                    with cap_lock_ctx:
                        gpu_bb.copy_(src_bb, non_blocking=True)
                        gpu_idx[:, :max_k].copy_(src_idx, non_blocking=True)
                        gpu_pval[:, :max_k].copy_(src_pval, non_blocking=True)
                        gpu_val.view(-1).copy_(src_val, non_blocking=True)
                        if use_external_replay and h2d_ev is not None:
                            h2d_ev.record(train_stream if train_stream is not None else torch.cuda.current_stream())

                        state_batch = expand_bitboards_into(gpu_bb, gpu_state)
                        idx_k = gpu_idx[:, :max_k].long()
                        pval_k = gpu_pval[:, :max_k]

                        if device.type == "cuda":
                            torch.compiler.cudagraph_mark_step_begin()
                        optimizer.zero_grad(set_to_none=True)

                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                            pred_policy_logits, pred_value = net(state_batch)
                            policy_loss = -(pval_k * pred_policy_logits.gather(1, idx_k)).sum(dim=1).mean()
                            value_loss = F.mse_loss(pred_value, gpu_val)
                            total_loss = policy_loss + value_loss

                        lr_now = learning_rate(step, config)
                        for pg in optimizer.param_groups:
                            pg["lr"] = lr_now

                        total_loss.backward()
                        torch.nn.utils.clip_grad_norm_(raw_net.parameters(), max_norm=grad_clip)
                        optimizer.step()
                        step += 1
                        if progress is not None:
                            progress[1] += 1

                        if use_external_replay:
                            if h2d_ev is not None:
                                h2d_ev.synchronize()
                            replay_ch.state[cur_slot] = 0
                            cur_slot = (cur_slot + 1) % ReplayBatchChannel.NUM_SLOTS

                        dt = time.time() - update_t0
                        total_training_time += dt

                        if step % log_every == 0:
                            with torch.no_grad():
                                log_p = pred_policy_logits.detach()
                                entropy = -(torch.exp(log_p) * log_p).sum(dim=1).mean()
                                pv_det = pred_value.detach()
                                metrics = torch.stack(
                                    [
                                        total_loss.detach().float(),
                                        policy_loss.detach().float(),
                                        value_loss.detach().float(),
                                        entropy.float(),
                                        pv_det.mean().float(),
                                        pv_det.std().float(),
                                        gpu_val.mean().float(),
                                    ]
                                ).tolist()

                            if use_external_replay:
                                cur_buf_size = int(replay_ch.meta[0])
                                cur_ing_tot = int(replay_ch.meta[1])
                                cur_qsize = int(replay_ch.meta[2])
                            else:
                                cur_buf_size = len(replay_buffer)
                                cur_ing_tot = ingested["total"]
                                cur_qsize = data_queue.qsize()

                            msg = {
                                "type": "train_stats",
                                "step": step,
                                "data": {
                                    "loss/total": metrics[0],
                                    "loss/policy": metrics[1],
                                    "loss/value": metrics[2],
                                    "loss/entropy": metrics[3],
                                    "value/mean_pred": metrics[4],
                                    "value/std_pred": metrics[5],
                                    "value/mean_target": metrics[6],
                                    "buffer/size": cur_buf_size,
                                    "buffer/ingested_total": cur_ing_tot,
                                    "buffer/queue": cur_qsize,
                                    "train/lr": lr_now,
                                    "stats/samples_per_sec": samples_per_sec,
                                    "stats/total_training_time": total_training_time,
                                },
                            }
                            try:
                                log_queue.put_nowait(msg)
                            except Full:
                                pass

                        if step > 0 and step % config["model_save_interval"] == 0 and not config.get("profile", False):
                            if train_stream is not None:
                                train_stream.synchronize()
                            cpu_state = {k: v.detach().cpu() for k, v in raw_net.state_dict().items()}
                            optim_cpu = optimizer.state_dict()
                        else:
                            cpu_state = optim_cpu = None

                    if cpu_state is not None:
                        _put_with_stop(model_update_queue, cpu_state, stop_event)
                        metadata = {
                            "step": step,
                            "config": config,
                            "total_training_time": total_training_time,
                        }
                        save_checkpoint(checkpoint_dir, step, cpu_state, optim_cpu, metadata)

                        if config.get("save_replay_buffer", True):
                            if use_external_replay and replay_cmd_queue is not None:
                                try:
                                    replay_cmd_queue.put_nowait(("save", step))
                                except Full:
                                    pass
                            elif replay_buffer is not None:
                                replay_buffer_path = os.path.join(checkpoint_dir, f"replay_{step:06d}.pkl")
                                try:
                                    with buffer_lock:
                                        _atomic_pickle_dump(replay_buffer, replay_buffer_path)
                                except Exception as e:
                                    print(f"[Trainer] Error saving replay buffer during checkpoint: {e}")

                samples_collected = max(0.0, samples_collected - (num_updates * batch_size / target_ratio))
                time_last_train = time.time()

            if train_stream is not None:
                train_stream.synchronize()

        print(f"\n[Trainer] Shutdown signal received. Saving final state at step {step}...", flush=True)
        if not config.get("profile", False):
            metadata = {
                "step": step,
                "config": config,
                "total_training_time": total_training_time,
            }
            save_checkpoint(checkpoint_dir, step, raw_net.state_dict(), optimizer.state_dict(), metadata)

        try:
            if config.get("save_replay_buffer", True):
                if use_external_replay and replay_cmd_queue is not None:
                    try:
                        replay_cmd_queue.put_nowait(("save", step))
                    except Full:
                        pass
                elif replay_buffer is not None:
                    replay_buffer_path = os.path.join(checkpoint_dir, f"replay_{step:06d}.pkl")
                    with buffer_lock:
                        _atomic_pickle_dump(replay_buffer, replay_buffer_path)
                    print(f"[Trainer] Saved final replay buffer to {replay_buffer_path}")
        except Exception as e:
            print(f"[Trainer] Error saving final replay buffer: {e}")
    finally:
        if replay_shm_reg is not None:
            cudart, _c_buf, ptr = replay_shm_reg
            try:
                cudart.cudaHostUnregister(ctypes.c_void_p(ptr))
            except Exception:
                pass
            del replay_shm_reg, _c_buf
        if replay_ch is not None:
            del ext_bb_t, ext_idx_t, ext_pval_t, ext_val_t
            replay_ch.close()
        print("[Trainer] Shutdown complete.", flush=True)


def gpu_process(shm_names, data_queue, log_queue, stop_event, config, progress=None,
                replay_shm_name=None, replay_cmd_queue=None):
    """Co-locates Inference and Trainer in a single CUDA context (two threads, separate streams).

    Eliminates inter-process GPU context switches and L2 cache flushes between self-play inference
    and training on a single GPU, while delegating replay ingestion & batch sampling to ReplayProcess
    to avoid Python GIL contention.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Tight GIL switch interval prevents TrainerThread's Python/buffer loops from stalling InferenceThread
    sys.setswitchinterval(0.0002)
    torch.set_num_threads(config.get("inference_cpu_threads", 2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pre-compile Triton bitboard expander for both NCHW fp16 (TRT inference) and NHWC bf16 (trainer)
    # on the main thread before spawning worker threads.
    if device.type == "cuda":
        dummy_bb = torch.zeros((64, BITBOARD_WORDS), dtype=torch.int64, device=device)
        expand_bitboards_into(dummy_bb, torch.empty((64, NUM_INPUT_PLANES, 8, 8), dtype=torch.float16, device=device))
        if config.get("arch", "resnet") == "resnet":
            out_tr = torch.empty((64, NUM_INPUT_PLANES, 8, 8), dtype=torch.bfloat16, device=device).to(
                memory_format=torch.channels_last
            )
            expand_bitboards_into(dummy_bb, out_tr)
        else:
            expand_bitboards_into(dummy_bb, torch.empty((64, NUM_INPUT_PLANES, 8, 8), dtype=torch.bfloat16, device=device))
        torch.cuda.synchronize()
        del dummy_bb

    local_weight_q = py_queue.Queue(maxsize=5)
    capture_lock = threading.Lock()
    errors = []

    def _run_inf():
        try:
            inference_process(
                shm_names, None, None, local_weight_q, stop_event, config,
                is_thread=True, capture_lock=capture_lock,
            )
        except Exception:
            traceback.print_exc()
            errors.append("inference")
            stop_event.set()

    def _run_tr():
        try:
            trainer_process(
                data_queue, log_queue, local_weight_q, stop_event, config,
                progress=progress, is_thread=True, capture_lock=capture_lock,
                replay_shm_name=replay_shm_name, replay_cmd_queue=replay_cmd_queue,
            )
        except Exception:
            traceback.print_exc()
            errors.append("trainer")
            stop_event.set()

    t_inf = threading.Thread(target=_run_inf, name="InferenceThread")
    t_tr = threading.Thread(target=_run_tr, name="TrainerThread")
    t_inf.start()
    t_tr.start()
    t_inf.join()
    t_tr.join()
    if errors:
        raise RuntimeError(f"GPU worker thread(s) failed: {errors}")


def select_move_by_sampling(policy, board, temperature):
    legal_moves = board.get_legal_moves()
    if not legal_moves:
        return None

    legal_moves_set = set(legal_moves)
    non_zero_indices = np.where(policy > 0)[0]

    legal_ucis = []
    legal_probs = []

    for idx in non_zero_indices:
        move_uci = get_move_uci_from_index(board, int(idx))
        if move_uci in legal_moves_set:
            legal_ucis.append(move_uci)
            legal_probs.append(policy[idx])

    if not legal_ucis:
        return get_best_legal_move(policy, board)

    probabilities = np.array(legal_probs, dtype=np.float64)
    probabilities = probabilities ** (1.0 / temperature)
    probabilities /= probabilities.sum()

    return np.random.choice(legal_ucis, p=probabilities)


def select_move(policy, board, config):
    move_count = board.move_count
    use_temperature = move_count < config["temperature_drop_move"]

    if use_temperature:
        return select_move_by_sampling(policy, board, config["temperature"])
    else:
        return get_best_legal_move(policy, board)


def get_best_legal_move(policy, board):
    legal_moves = board.get_legal_moves()
    if not legal_moves:
        assert False, f"No legal moves found for board: {board.fen}"

    legal_set = set(legal_moves)
    sorted_indices = np.argsort(policy)[::-1]
    for move_idx in sorted_indices:
        move_uci = get_move_uci_from_index(board, int(move_idx))
        if move_uci in legal_set:
            return move_uci

    assert False, f"Policy from MCTS did not contain any legal moves for FEN: {board.fen}"


def profiled_actor_process(process_id, shm_name, request_ready, response_ready, data_queue, log_queue, stop_event, config, **kw):
    profiler = cProfile.Profile()
    profiler.enable()
    actor_process(process_id, shm_name, request_ready, response_ready, data_queue, log_queue, stop_event, config, **kw)
    profiler.disable()

    print(f"\n--- Actor {process_id} Profile (Top 30) ---")
    stats = pstats.Stats(profiler).sort_stats("cumulative")
    stats.print_stats(50)
    print(f"--- End Actor {process_id} Profile ---\n")


def profiled_trainer_process(data_queue, log_queue, model_update_queue, stop_event, config, **kw):
    profiler = cProfile.Profile()
    profiler.enable()
    trainer_process(data_queue, log_queue, model_update_queue, stop_event, config, **kw)
    profiler.disable()

    print(f"\n--- Trainer Profile (Top 30) ---")
    stats = pstats.Stats(profiler).sort_stats("cumulative")
    stats.print_stats(30)
    print(f"--- End Trainer Profile ---\n")


def run_parallel_training(config):
    duration_seconds = config["duration"]
    profile = config.get("profile", False)

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"[Manager] Found {num_gpus} GPUs.")
    else:
        print("[Manager] No GPUs found, using CPU.")

    data_queue = mp.Queue(maxsize=config["queue_max_size"])
    log_queue = mp.Queue(maxsize=10000)
    model_update_queue = mp.Queue(maxsize=5)
    stop_event = mp.Event()

    def _handle_sigterm(signum, frame):
        print("\n[Manager] SIGTERM received. Signaling processes to stop...", flush=True)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_sigterm)

    num_actors = config["num_actors"]
    games_per_actor = config["games_per_actor"]
    shm_offsets = SharedMemoryChannel.compute_offsets(0, num_actors, games_per_actor)
    shm_size = shm_offsets["total_size"]
    shm_name = f"naz_global_{os.getpid()}"
    global_shm = shared_memory.SharedMemory(name=shm_name, create=True, size=shm_size)
    global_shm.buf[:shm_offsets["header_size"]] = b"\x00" * shm_offsets["header_size"]

    all_processes = []
    actor_processes = []
    trainer = None
    replay_shm = None
    replay_shm_name = None

    try:
        trainer_target = profiled_trainer_process if profile else trainer_process
        actor_target = profiled_actor_process if profile else actor_process

        logger = mp.Process(target=logging_process, name="Logger", args=(log_queue, stop_event, config))
        logger.start()
        all_processes.append(logger)

        progress = mp.Array("q", 2, lock=False)
        colocate = (
            config.get("colocate_gpu", True)
            and not profile
            and torch.cuda.is_available()
            and config.get("inference_backend", "compile") == "trt"
        )
        if colocate:
            r_off = ReplayBatchChannel.compute_offsets(config["training_batch_size"])
            replay_shm_name = f"naz_replay_{os.getpid()}"
            replay_shm = shared_memory.SharedMemory(name=replay_shm_name, create=True, size=r_off["total_size"])
            replay_shm.buf[:r_off["header_size"]] = b"\x00" * r_off["header_size"]
            replay_cmd_queue = mp.Queue(maxsize=16)

            replay_worker = mp.Process(
                target=replay_worker_process,
                name="Replay",
                args=(replay_shm_name, data_queue, replay_cmd_queue, stop_event, config),
                kwargs={"progress": progress},
            )
            replay_worker.start()
            all_processes.append(replay_worker)

            gpu_worker = mp.Process(
                target=gpu_process,
                name="GPU-Worker",
                args=([shm_name], data_queue, log_queue, stop_event, config),
                kwargs={
                    "progress": progress,
                    "replay_shm_name": replay_shm_name,
                    "replay_cmd_queue": replay_cmd_queue,
                },
            )
            gpu_worker.start()
            trainer = gpu_worker
            all_processes.append(gpu_worker)
        else:
            inf_server = mp.Process(
                target=inference_process,
                name="Inference",
                args=([shm_name], None, None, model_update_queue, stop_event, config),
            )
            inf_server.start()
            all_processes.append(inf_server)

            trainer = mp.Process(
                target=trainer_target,
                name="Trainer",
                args=(data_queue, log_queue, model_update_queue, stop_event, config),
                kwargs={"progress": progress},
            )
            trainer.start()
            all_processes.append(trainer)

        for i in range(num_actors):
            actor = mp.Process(
                target=actor_target,
                name=f"Actor-{i}",
                args=(i, shm_name, None, None, data_queue, log_queue, stop_event, config),
                kwargs={"progress": progress},
            )
            actor.start()
            actor_processes.append(actor)
            all_processes.append(actor)

        start_time = time.time()
        try:
            while time.time() - start_time < duration_seconds and not stop_event.is_set():
                for p in all_processes:
                    if not p.is_alive():
                        print(f"[Manager] Process {p.name} (exitcode={p.exitcode}) terminated unexpectedly. Stopping all processes.", flush=True)
                        stop_event.set()
                        break
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[Manager] Keyboard interrupt received. Signaling processes to stop...", flush=True)
            stop_event.set()

        if not stop_event.is_set():
            print("\n[Manager] Time limit reached. Signaling processes to stop...", flush=True)
            stop_event.set()

        print("[Manager] Waiting for processes to shut down gracefully...", flush=True)
        for p in actor_processes:
            p.join(timeout=5.0)

        if trainer is not None:
            trainer.join(timeout=900)

        for p in all_processes:
            if p.is_alive():
                p.join(timeout=5.0)

        for p in all_processes:
            if p.is_alive():
                print(f"[Manager] Force terminating {p.name}...", flush=True)
                p.terminate()
                p.join(timeout=3.0)

        print("[Manager] All processes have shut down.", flush=True)
    finally:
        global_shm.close()
        try:
            global_shm.unlink()
            print(f"[Manager] Unlinked global SHM {shm_name}", flush=True)
        except FileNotFoundError:
            pass
        if replay_shm is not None:
            replay_shm.close()
            try:
                replay_shm.unlink()
                print(f"[Manager] Unlinked replay SHM {replay_shm_name}", flush=True)
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AlphaZero Chess Training")

    # Logging & Runtime
    parser.add_argument("--run", type=str, default=None, help="WandB run name (default: auto-generated dXfY)")
    parser.add_argument("--no-wandb", action="store_true", help="Disable WandB logging")
    parser.add_argument("--duration", type=int, default=3600, help="Training duration in seconds")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints/", help="Dir to save checkpoints")
    parser.add_argument("--log-every", type=int, default=1, help="Steps between logging")
    parser.add_argument("--save-every", type=int, dest="model_save_interval", default=500, help="Steps between checkpoints")
    parser.add_argument("--no-save-replay", action="store_false", dest="save_replay_buffer", help="Disable saving the replay buffer")
    parser.add_argument("--profile", action="store_true", help="Enable profiling (disables checkpoints)")

    # Hyperparameters
    parser.add_argument("--num-actors", type=int, default=1, help="Number of actor processes")
    parser.add_argument("--games-per-actor", type=int, default=512, help="Parallel games per actor")
    parser.add_argument("--batch-size", type=int, dest="training_batch_size", default=256, help="Training batch size")
    parser.add_argument("--min-batch-size", type=int, dest="min_batch_size", default=10000, help="Minimum buffer size before training starts")
    parser.add_argument("--lr", type=float, default=8e-4, help="Learning rate")

    # Optimization & Algorithm
    parser.add_argument("--train-ratio", type=float, default=1.0, help="Ratio of training updates to collected samples")
    parser.add_argument("--draw-penalty", type=float, default=0.0, help="Penalty for draws (0.0 to 1.0)")
    parser.add_argument("--draw-keep-prob", type=float, default=1.0, help="Probability to push a drawn game to the replay buffer")
    parser.add_argument("--warmup-steps", type=int, default=1000, help="Learning rate warmup steps")
    parser.add_argument("--lr-decay-start", type=int, default=None, help="Training step where the learning-rate decay starts (default: no decay)")
    parser.add_argument("--lr-decay-end", type=int, default=None, help="Training step where the decay reaches --lr-min")
    parser.add_argument("--lr-min", type=float, default=None, help="Final learning rate (default: lr / 25)")
    parser.add_argument("--lr-decay-shape", choices=["cosine", "linear"], default="cosine")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--opening-temp-plies", type=int, default=0, help="Sample the first N plies of each self-play game from the search target flattened by --opening-temperature")
    parser.add_argument("--opening-temperature", type=float, default=1.0, help="Temperature T for those plies (target^(1/T))")
    parser.add_argument("--opening-random-moves", type=int, default=0, help="Number of random moves at start of game")
    parser.add_argument("--opening-random-prob", type=float, default=1.0, help="Fraction of games applying --opening-random-moves")
    parser.add_argument("--opening-full-plies", type=int, default=0, help="Always run full search (m=16) on first N plies under playout cap")

    # Gumbel MCTS
    parser.add_argument("--use-gumbel", action="store_true", default=True, help="Use Gumbel AlphaZero logic")
    parser.add_argument("--c-puct", type=float, default=4.0, help="PUCT exploration coefficient")
    parser.add_argument("--dirichlet-epsilon", type=float, default=0.25, help="Dirichlet noise weight")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3, help="Dirichlet noise alpha")
    parser.add_argument("--c-visit", type=float, default=50.0, help="Gumbel c_visit parameter")
    parser.add_argument("--c-scale", type=float, default=0.1, help="Gumbel c_scale parameter (mctx default 0.1)")
    parser.add_argument("--max-considered", type=int, dest="max_num_considered_actions", default=16, help="Gumbel root actions considered by sequential halving")
    parser.add_argument("--mcts-simulations", type=int, default=16, help="MCTS simulations per move")
    parser.add_argument("--eval-cache-size", type=int, default=65536, help="Per-actor Rust NN eval cache entries (0 disables)")
    parser.add_argument("--no-dedup", action="store_false", dest="dedup_batch", default=True, help="Disable in-batch leaf deduplication in Rust MCTS")
    parser.add_argument("--playout-cap-prob", type=float, default=1.0, help="KataGo playout cap randomization: probability of full search (1.0 disables; e.g. 0.25)")
    parser.add_argument("--fast-simulations", type=int, default=8, help="Simulations on fast (unrecorded) moves when --playout-cap-prob < 1.0")
    parser.add_argument("--fast-max-considered", type=int, default=4, help="Gumbel max considered actions on fast moves")
    parser.add_argument("--fast-gumbel-scale", type=float, default=0.0, help="Gumbel root noise scale on fast moves (0.0 = greedy strong play)")
    parser.add_argument("--max-positions-per-step", type=float, default=None, help="pause self-play while it is more than this many positions per training step ahead of the trainer")
    parser.add_argument("--inference-timing", action="store_true", help="log the inference server's GPU time per round (input / network / output / idle)")
    parser.add_argument("--inference-backend", choices=["compile", "trt"], default="compile", help="torch.compile bf16, or TensorRT fp16/fp8/int8 (needs tensorrt-cu13 and onnx)")
    parser.add_argument("--compile-dynamic", action="store_true", help="one dynamic-shape inference graph instead of one per batch size")
    parser.add_argument("--inference-pipeline-depth", type=int, default=2, help="inference rounds in flight at once (1 = no overlap)")
    parser.add_argument("--inference-target-actors", type=int, default=None, help="override actors packed per inference round (default: auto L2-optimal)")
    parser.add_argument("--trt-opt-batch", type=int, default=None, help="override TensorRT optimization-profile batch size (default: auto L2-optimal)")
    parser.add_argument("--trt-opt-level", type=int, default=3, help="TensorRT builder optimization level (0-5)")
    parser.add_argument("--no-trt-cudagraph", action="store_false", dest="trt_cudagraph", default=True, help="disable TensorRT CUDA Graph capture")
    parser.add_argument("--inference-cpu-threads", type=int, default=2, help="torch CPU threads in the inference server")
    parser.add_argument("--no-colocate-gpu", action="store_false", dest="colocate_gpu", default=True, help="run TRT inference and trainer in separate OS processes instead of sharing one CUDA context")
    parser.add_argument("--trainer-compile-mode", choices=["reduce-overhead", "default", "max-autotune-no-cudagraphs"], default="reduce-overhead", help="torch.compile mode for the trainer")
    parser.add_argument("--replay-buffer-size", type=int, default=200000, help="Replay buffer capacity (positions)")

    # Network Architecture
    parser.add_argument("--num-res-blocks", type=int, dest="num_residual_blocks", default=10, help="Number of residual blocks")
    parser.add_argument("--num-filters", type=int, default=256, help="Number of filters in conv layers")
    parser.add_argument("--arch", choices=["resnet", "transformer"], default="resnet")
    parser.add_argument("--se", action="store_true", help="Squeeze-excitation in residual blocks")
    parser.add_argument("--se-every", type=int, default=1, help="Place SE on every Nth residual block when --se is enabled (1=all, 2=every 2nd)")
    parser.add_argument("--se-conv1x1", action="store_true", help="Express SE via 4D AvgPool2d + 1x1 Conv2d (100%% weight-compatible)")
    parser.add_argument("--quant-mode", choices=["none", "fp8", "int8"], default="none", help="Quantization-aware training + TRT explicit Q/DQ mode for residual convs")
    parser.add_argument("--quant-weight-per-tensor", action="store_false", dest="quant_weight_per_channel", default=None, help="Use per-tensor weight quantization scales (default: per-channel for int8, per-tensor for fp8)")
    parser.add_argument("--quant-weight-per-channel", action="store_true", dest="quant_weight_per_channel", default=argparse.SUPPRESS, help="Use per-channel weight quantization scales")
    parser.add_argument("--policy-head", choices=["fc", "conv"], default="fc", help="fc: 1x1 conv + linear; conv: AlphaZero 73 planes per square")
    parser.add_argument("--policy-channels", type=int, default=2, help="Channels before the fc policy layer")
    parser.add_argument("--value-channels", type=int, default=1, help="Channels before the value fc layers")
    parser.add_argument("--tf-layers", type=int, default=8, help="Transformer layers (--arch transformer)")
    parser.add_argument("--tf-dim", type=int, default=128, help="Transformer width (--arch transformer)")
    parser.add_argument("--tf-heads", type=int, default=8, help="Transformer attention heads (--arch transformer)")

    args = parser.parse_args()

    config = DEFAULT_CONFIG.copy()
    config.update(vars(args))

    if config["run"] is None:
        config["run"] = f"d{config['num_residual_blocks']}f{config['num_filters']}"

    config["checkpoint_dir"] = os.path.join(config["checkpoint_dir"], config["run"])

    print_banner()
    print_config(config)

    run_parallel_training(config)
