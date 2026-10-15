
import math
import argparse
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

from .neural_network import AlphaZeroNet, build_net, NUM_INPUT_PLANES, BITBOARD_WORDS, expand_bitboards
from .checkpoint_manager import save_checkpoint, load_checkpoint, find_latest_step
from rust_mcts_core_py import MCTS, ChessBoard, GameStatus, Player, POLICY_SIZE, MAX_LEGAL_MOVES, get_move_uci_from_index, IS_DEBUG_BUILD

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
    print(f"🧠 Architecture: {config['num_residual_blocks']} blocks | {config['num_filters']} filters")
    print(f"👥 Actors: {config['num_actors']} | Batch Size: {config['training_batch_size']}")
    print(f"🎮 Games per Actor: {config['games_per_actor']} | Simulations: {config['mcts_simulations']}")
    print(f"⚙️  Optim: Ratio={config.get('train_ratio', 1.0):.2f} | Warmup={config.get('warmup_steps', 1000)} | DrawPen={config.get('draw_penalty', 0.0):.2f}")
    if config.get("use_gumbel", True):
        print(f"🎲 MCTS: Gumbel AlphaZero (c_visit={config.get('c_visit', 50.0)}, c_scale={config.get('c_scale', 0.1)}, m={config.get('max_num_considered_actions', 16)})")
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
    'min_batch_size': 10000,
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

# Move these into a suppressed block or function
def setup_tf32():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

setup_tf32()

# Silence CUDAGraph dynamic shape warnings as we handle it via padding
try:
    import torch._inductor.config as inductor_config
    inductor_config.triton.cudagraph_dynamic_shape_warn_limit = None
except (ImportError, AttributeError):
    pass

class NumpyReplayBuffer:
    """
    A high-performance replay buffer using a NumPy array for storage.
    """
    def __init__(self, capacity: int):
        self.capacity = capacity
        # Use dtype=object to store tuples of (fen, move_count, policy, value)
        self.buffer = np.empty(self.capacity, dtype=object)
        self.position = 0
        self.size = 0

    def add(self, experience):
        """Adds an experience to the buffer using circular logic."""
        self.buffer[self.position] = experience
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        """Samples a batch with recency-based weighting."""
        if self.size == 0:
            return np.array([])
        
        # Recency weighting: P(age d) ∝ exp(-rate * d), d = distance from the newest entry,
        # decay constant 0.2 of the capacity. Sample the age by inverting the CDF of the
        # exponential truncated to [0, size); flooring gives exactly the discrete weights.
        # O(batch_size) instead of building a weight per entry (46 ms/step at 2M entries).
        rate = 5.0 / self.capacity
        u = np.random.random(batch_size)
        dist = np.floor(-np.log1p(-u * -np.expm1(-rate * self.size)) / rate).astype(np.int64)
        dist = np.minimum(dist, self.size - 1)
        selected_indices = (self.position - 1 - dist) % self.size
        return self.buffer[selected_indices]

    def __len__(self):
        return self.size

class SharedMemoryChannel:
    """Zero-copy shared memory channel using a global contiguous block."""
    
    @staticmethod
    def compute_shm_size(num_actors, games_per_actor):
        """Compute total shared memory size for ALL actors combined."""
        # Header: status (int32) + batch_sizes (int32) per actor
        header_size = (num_actors * 4) + (num_actors * 4)
        
        # Data regions
        total_games = num_actors * games_per_actor
        # Positions travel as 14 int64 words (bitboards + packed flags); the server expands them
        # into the 20 input planes on the GPU.
        feat_bytes = total_games * BITBOARD_WORDS * 8
        # Policies are compact: probabilities at each position's legal-move indices only
        pol_bytes = total_games * MAX_LEGAL_MOVES * 2 # float16
        val_bytes = total_games * 4 # float32
        idx_bytes = total_games * MAX_LEGAL_MOVES * 2 # int16 policy indices of the legal moves

        return header_size + feat_bytes + pol_bytes + val_bytes + idx_bytes

    @staticmethod
    def compute_offsets(actor_id, num_actors, games_per_actor):
        """Returns byte offsets for a specific actor's window in the global block."""
        total_games = num_actors * games_per_actor
        
        status_base = 0
        bs_base = num_actors * 4
        feat_base = (num_actors * 8)
        pol_base = feat_base + (total_games * BITBOARD_WORDS * 8)
        val_base = pol_base + (total_games * MAX_LEGAL_MOVES * 2)
        idx_base = val_base + (total_games * 4)
        
        gpa = games_per_actor
        return {
            'status': status_base + (actor_id * 4),
            'batch_size': bs_base + (actor_id * 4),
            'features': feat_base + (actor_id * gpa * BITBOARD_WORDS * 8),
            'policy': pol_base + (actor_id * gpa * MAX_LEGAL_MOVES * 2),
            'value': val_base + (actor_id * gpa * 4),
            'legal_index': idx_base + (actor_id * gpa * MAX_LEGAL_MOVES * 2),
            # Global views for inference server
            'global_features': feat_base,
            'global_policy': pol_base,
            'global_value': val_base,
            'global_legal_index': idx_base,
            'global_status': status_base,
            'global_bs': bs_base,
        }

    def __init__(self, actor_id, num_actors, games_per_actor, shm_name, stop_event=None):
        self.actor_id = actor_id
        self.num_actors = num_actors
        self.games_per_actor = games_per_actor
        self.stop_event = stop_event

        self.shm = shared_memory.SharedMemory(name=shm_name, create=False)
        offsets = self.compute_offsets(actor_id, num_actors, games_per_actor)

        # Actor's private views into the global block
        self.status_view = np.ndarray((1,), dtype=np.int32, buffer=self.shm.buf, offset=offsets['status'])
        self.batch_size_view = np.ndarray((1,), dtype=np.int32, buffer=self.shm.buf, offset=offsets['batch_size'])
        # The Rust search writes compact positions here (see PyChessBoard.to_bitboards)
        self.bitboard_view = np.ndarray(
            (games_per_actor, BITBOARD_WORDS),
            dtype=np.int64, buffer=self.shm.buf, offset=offsets['features']
        )
        self.policy_view = np.ndarray(
            (games_per_actor, MAX_LEGAL_MOVES),
            dtype=np.float16, buffer=self.shm.buf, offset=offsets['policy']
        )
        # The Rust search writes each position's legal-move policy indices here; its
        # presence switches the search to compact policies (see mcts.rs batch_process).
        self.legal_index_view = np.ndarray(
            (games_per_actor, MAX_LEGAL_MOVES),
            dtype=np.int16, buffer=self.shm.buf, offset=offsets['legal_index']
        )
        self.value_view = np.ndarray(
            (games_per_actor,),
            dtype=np.float32, buffer=self.shm.buf, offset=offsets['value']
        )

        self._wait_s = 0.0
        self._call_count = 0

    def __call__(self, batch_size=None):
        if batch_size is not None:
            self.batch_size_view[0] = batch_size

        self.status_view[0] = 1 # RequestReady
        
        t1 = time.perf_counter()
        # Spin briefly (a response can be ready within microseconds), then back off to
        # short sleeps: inference rounds take milliseconds, and a spinning actor holds a
        # core that the other actors' tree search could use.
        spin = 0
        while self.status_view[0] != 2: # Wait for ResponseReady
            spin += 1
            if spin > 200:
                time.sleep(0.0001)
                if spin % 1000 == 0 and self.stop_event and self.stop_event.is_set():
                    raise RuntimeError("Inf server died")
        
        self.status_view[0] = 0 # Idle
        self._wait_s += time.perf_counter() - t1
        self._call_count += 1
        return self.policy_view, self.value_view

    def close(self):
        self.shm.close()

    def close(self):
        self.shm.close()

def inference_process(shm_names, request_ready_events, response_ready_events, model_update_queue, stop_event, config):
    """Pipelined inference server with Selective Batching and CUDA Streams."""
    print("[Inference] Starting (Pipelined Selective Mode).")
    # The server's CPU work is a few memcpys per round; extra intra-op threads only
    # spin between them and take cores from the actors' tree search.
    torch.set_num_threads(config.get("inference_cpu_threads", 2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_net(config).to(device)
    dynamic = config.get("compile_dynamic", False)
    use_trt = config.get("inference_backend", "compile") == "trt"
    if use_trt:
        # TensorRT fp16: engines are built from each weight update in a child process
        from .trt_backend import builder_process, TrtRunner
        trt_requests, trt_results = mp.Queue(), mp.Queue()
        trt_builder = mp.Process(target=builder_process, args=(config, trt_requests, trt_results,
                                 os.path.join(config["checkpoint_dir"], "trt_timing.cache")), daemon=True)
        trt_builder.start()
        trt_runner = None
    elif device.type == 'cuda':
        # Static shapes: one graph per batch size (1..num_actors x games_per_actor), each autotuned for
        # its size. A single dynamic-shape graph loses ~1.4x at the usual 4096 positions.
        if not dynamic:
            for name in ("recompile_limit", "cache_size_limit"):
                if hasattr(torch._dynamo.config, name):
                    setattr(torch._dynamo.config, name, max(getattr(torch._dynamo.config, name), config["num_actors"] + 4))
        net = torch.compile(net, mode='max-autotune', fullgraph=True, dynamic=None if dynamic else False)
    net.eval()
    
    num_actors = config["num_actors"]
    games_per_actor = config["games_per_actor"]
    total_games = num_actors * games_per_actor
    use_amp = (device.type == 'cuda' and torch.cuda.is_bf16_supported())

    shm = shared_memory.SharedMemory(name=shm_names[0], create=False)
    offsets = SharedMemoryChannel.compute_offsets(0, num_actors, games_per_actor)
    
    status_global = np.ndarray((num_actors,), dtype=np.int32, buffer=shm.buf, offset=offsets['global_status'])
    bitboards_global = np.ndarray((total_games, BITBOARD_WORDS), dtype=np.int64, buffer=shm.buf, offset=offsets['global_features'])
    policy_global = np.ndarray((total_games, MAX_LEGAL_MOVES), dtype=np.float16, buffer=shm.buf, offset=offsets['global_policy'])
    value_global = np.ndarray((total_games,), dtype=np.float32, buffer=shm.buf, offset=offsets['global_value'])
    legal_index_global = np.ndarray((total_games, MAX_LEGAL_MOVES), dtype=np.int16, buffer=shm.buf, offset=offsets['global_legal_index'])

    # Rounds in flight at once. Each has its own pinned buffers; all run on one CUDA
    # stream, so the GPU executes them in order, but gathering the next round's inputs
    # and returning the previous round's outputs overlap with GPU compute.
    depth = max(1, config.get("inference_pipeline_depth", 2))
    # --inference-timing: CUDA events split each round's GPU time into input / network / output, and
    # measure how long the GPU sat idle between rounds
    timing = config.get("inference_timing", False)
    gpu_t = {"in": 0.0, "net": 0.0, "out": 0.0, "idle": 0.0, "n": 0, "rows": 0}
    last_done = [None]
    slots = [{
        "bb": torch.empty(total_games, BITBOARD_WORDS, dtype=torch.int64, pin_memory=True),
        "idx": torch.empty(total_games, MAX_LEGAL_MOVES, dtype=torch.int16, pin_memory=True),
        "pol": torch.empty(total_games, MAX_LEGAL_MOVES, dtype=torch.float16, pin_memory=True),
        "val": torch.empty(total_games, 1, dtype=torch.float32, pin_memory=True),
        "done": torch.cuda.Event(),
        "ev": [torch.cuda.Event(enable_timing=True) for _ in range(3)] if timing else None,
    } for _ in range(depth)]
    free_slots = deque(slots)
    in_flight = deque()  # (slot, actor ids, rows)
    IN_PROGRESS = 3      # status: request taken by the server, response pending

    # GPU buffers (rounds are serialised on s_comp, so one set is enough)
    gpu_bb = torch.empty(total_games, BITBOARD_WORDS, dtype=torch.int64, device=device)
    gpu_feats = torch.empty(total_games, NUM_INPUT_PLANES, 8, 8, dtype=torch.float32 if use_trt else torch.bfloat16, device=device)
    gpu_idx = torch.empty(total_games, MAX_LEGAL_MOVES, dtype=torch.int16, device=device)
    s_comp = torch.cuda.Stream()

    stats = {"rounds": 0, "actors": 0, "gather_s": 0.0, "wait_s": 0.0, "scatter_s": 0.0}
    stats_t0 = time.perf_counter()

    def launch(actor_ids):
        t0 = time.perf_counter()
        slot = free_slots.popleft()
        status_global[actor_ids] = IN_PROGRESS
        rows = len(actor_ids) * games_per_actor
        for k, aid in enumerate(actor_ids):
            src, dst = aid * games_per_actor, k * games_per_actor
            slot["bb"][dst:dst+games_per_actor].copy_(torch.from_numpy(bitboards_global[src:src+games_per_actor]))
            slot["idx"][dst:dst+games_per_actor].copy_(torch.from_numpy(legal_index_global[src:src+games_per_actor]))
        with torch.cuda.stream(s_comp):
            if timing: slot["ev"][0].record(s_comp)
            gpu_bb[:rows].copy_(slot["bb"][:rows], non_blocking=True)
            gpu_feats[:rows].copy_(expand_bitboards(gpu_bb[:rows]))
            gpu_idx[:rows].copy_(slot["idx"][:rows], non_blocking=True)
            if timing: slot["ev"][1].record(s_comp)
            if use_trt:
                p, v = trt_runner(gpu_feats[:rows], s_comp)
            else:
                with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                    p, v = net(gpu_feats[:rows], output_policy_in_prob=True)
            if timing: slot["ev"][2].record(s_comp)
            # D2H Transfer: only the probabilities at each position's legal moves
            p = torch.gather(p, 1, gpu_idx[:rows].long())
            slot["pol"][:rows].copy_(p.half(), non_blocking=True)
            slot["val"][:rows].copy_(v.float(), non_blocking=True)
            slot["done"].record(s_comp)
            if timing:
                slot["end"] = torch.cuda.Event(enable_timing=True)   # fresh: read after this slot is reused
                slot["end"].record(s_comp)
        in_flight.append((slot, actor_ids, rows))
        stats["rounds"] += 1
        stats["actors"] += len(actor_ids)
        stats["gather_s"] += time.perf_counter() - t0

    def finish():
        slot, actor_ids, rows = in_flight.popleft()
        t0 = time.perf_counter()
        slot["done"].synchronize()
        t1 = time.perf_counter()
        if timing:
            e = slot["ev"]
            gpu_t["in"] += e[0].elapsed_time(e[1]); gpu_t["net"] += e[1].elapsed_time(e[2])
            gpu_t["out"] += e[2].elapsed_time(slot["end"]); gpu_t["n"] += 1; gpu_t["rows"] += rows
            if last_done[0] is not None:   # GPU idle = previous round's end to this round's start
                gpu_t["idle"] += max(0.0, last_done[0].elapsed_time(e[0]))
            last_done[0] = slot["end"]
        res_pol = slot["pol"][:rows].numpy()
        res_val = slot["val"][:rows].numpy().reshape(-1)
        for k, aid in enumerate(actor_ids):
            src, dst = k * games_per_actor, aid * games_per_actor
            policy_global[dst:dst+games_per_actor] = res_pol[src:src+games_per_actor]
            value_global[dst:dst+games_per_actor] = res_val[src:src+games_per_actor]
            status_global[aid] = 2 # Signal ResponseReady
        free_slots.append(slot)
        stats["wait_s"] += t1 - t0
        stats["scatter_s"] += time.perf_counter() - t1

    def trt_poll(block):
        """Swap in a newly built engine, if one is ready. Returns True if swapped."""
        nonlocal trt_runner
        try:
            status, payload, secs = trt_results.get(timeout=1.0) if block else trt_results.get_nowait()
        except Empty:
            return False
        if status != "ok":
            print(f"[Inference] TensorRT build failed after {secs:.1f}s, keeping the previous engine: {payload}", flush=True)
            return False
        while in_flight:   # rounds in flight use the old engine's output buffers
            finish()
        trt_runner = TrtRunner(payload, total_games, device)
        print(f"[Inference] TensorRT engine updated (built in {secs:.1f}s)", flush=True)
        return True

    # Wait for initial model weights
    while not stop_event.is_set():
        try:
            state_dict = model_update_queue.get(timeout=1.0)
            if use_trt:
                trt_requests.put(state_dict)
            else:
                net.load_state_dict(state_dict)
            break
        except Empty: continue
    if use_trt:
        while not stop_event.is_set() and trt_runner is None:
            trt_poll(block=True)
            if not trt_builder.is_alive() and trt_runner is None:
                raise RuntimeError("TensorRT builder process died")

    if device.type == 'cuda' and not dynamic and not use_trt:
        # Compile every batch size now rather than stalling self-play the first time each one occurs
        t0 = time.perf_counter()
        with torch.cuda.stream(s_comp), torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            gpu_feats.zero_()
            for k in range(1, num_actors + 1):
                net(gpu_feats[:k * games_per_actor], output_policy_in_prob=True)
        s_comp.synchronize()
        print(f"[Inference] Compiled {num_actors} batch sizes in {time.perf_counter() - t0:.0f}s", flush=True)

    while not stop_event.is_set():
        if use_trt:
            # New weights go to the engine builder; the current engine keeps serving meanwhile
            try:
                while True:
                    trt_requests.put(model_update_queue.get_nowait())
            except Empty: pass
            trt_poll(block=False)
        # Check for model updates (weights are copied in place: drain in-flight rounds first)
        elif not model_update_queue.empty():
            while in_flight:
                finish()
            try:
                while True:
                    state_dict = model_update_queue.get_nowait()
                    net.load_state_dict(state_dict)
            except Empty: pass

        now = time.perf_counter()
        if now - stats_t0 >= 30.0:
            dt = now - stats_t0
            r = max(1, stats["rounds"])
            print(f"[Inference] rounds/s={stats['rounds']/dt:.1f} actors/round={stats['actors']/r:.2f} "
                  f"gather={1000*stats['gather_s']/r:.2f}ms wait_gpu={1000*stats['wait_s']/r:.2f}ms "
                  f"scatter={1000*stats['scatter_s']/r:.2f}ms depth={depth}", flush=True)
            if timing and gpu_t["n"]:
                n = gpu_t["n"]
                busy = gpu_t["in"] + gpu_t["net"] + gpu_t["out"]
                print(f"[Inference] GPU per round: input={gpu_t['in']/n:.2f}ms net={gpu_t['net']/n:.2f}ms "
                      f"output={gpu_t['out']/n:.2f}ms idle_between={gpu_t['idle']/n:.2f}ms rows/round={gpu_t['rows']/n:.0f} "
                      f"busy={100*busy/(busy+gpu_t['idle']):.1f}%", flush=True)
                gpu_t.update(dict.fromkeys(gpu_t, 0.0))
            stats = dict.fromkeys(stats, 0)
            stats_t0 = now

        # Return finished rounds first, so their actors can start their next simulation
        if in_flight and (in_flight[0][0]["done"].query() or not free_slots):
            finish()
            continue

        ready_indices = np.flatnonzero(status_global == 1)
        if len(ready_indices) == 0 or not free_slots:
            time.sleep(0)
            continue

        if not in_flight:
            # GPU idle: wait briefly for more actors to batch with (short wait for small models)
            if len(ready_indices) < (num_actors // 2):
                t_w = time.perf_counter()
                while len(ready_indices) < (num_actors // 2) and (time.perf_counter() - t_w < 0.0004):
                    ready_indices = np.flatnonzero(status_global == 1)
            launch(ready_indices)
        elif len(ready_indices) >= num_actors // 2:
            # GPU busy: queue the next round behind the current one
            launch(ready_indices)
        else:
            time.sleep(0)

    if use_trt:
        trt_requests.put(None)
        trt_builder.join(timeout=10)
    shm.close()
    print("[Inference] Shutdown complete.")

    # for ch in channels:
    #     ch.close()
    # print("[Inference] Shutdown complete.")

def logging_process(log_queue, stop_event, config):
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
            with open(stats_path, 'rb') as f:
                saved_stats = pickle.load(f)
                total_checkmates = saved_stats.get('total_checkmates', 0)
                total_stalemates = saved_stats.get('total_stalemates', 0)
                total_draw_max_moves = saved_stats.get('total_draw_max_moves', 0)
                total_draw_fifty_moves = saved_stats.get('total_draw_fifty_moves', 0)
                total_draw_threefold = saved_stats.get('total_draw_threefold', 0)
                total_draw_material = saved_stats.get('total_draw_material', 0)
                total_draws_other = saved_stats.get('total_draws_other', 0)
                total_moves_played = saved_stats.get('total_moves_played', 0)
                white_first_moves = saved_stats.get('white_first_moves', Counter())
                black_first_moves = saved_stats.get('black_first_moves', Counter())
                wandb_id = saved_stats.get('wandb_id')
            print(f"[Logger] Resumed statistics from {stats_path}")
        except Exception as e:
            print(f"[Logger] Could not load stats from {stats_path}: {e}")

    use_wandb = not config.get("no_wandb", False)
    # If a run ID was deleted on WandB web UI, we'll get a 409 error if we keep trying to use it as an ID.
    # By default, use config["run"] as the ID for first-time runs.
    if wandb_id is None:
        wandb_id = config["run"]

    wandb_run = wandb.init(
        project="nano-alpha-zero", 
        name=config["run"], 
        id=wandb_id, 
        resume="allow", 
        config=config
    ) if use_wandb else None
    
    # Store the actual ID (WandB might generate one if we didn't provide one)
    if wandb_run:
        wandb_id = wandb_run.id

    THROUGHPUT_EVERY_S = 30.0
    tp_t0 = time.time()
    tp_moves = 0
    tp_first_t = tp_last_t = None    # report timestamps bounding this window's moves
    tp_search_s = tp_loop_s = tp_wait_s = 0.0
    tp_step0 = last_train_step = None
    tp_ingest0 = last_ingested = None

    while True:
        now = time.time()
        if now - tp_t0 >= THROUGHPUT_EVERY_S:
            dt = now - tp_t0
            busy = tp_search_s + tp_loop_s
            stats = {
                # moves over the time the reports span, not the window length, so a window
                # boundary falling between reports does not over- or under-count
                "throughput/selfplay_moves_per_sec": tp_moves / (tp_last_t - tp_first_t) if tp_first_t and tp_last_t > tp_first_t else 0.0,
                "throughput/train_steps_per_sec": (last_train_step - tp_step0) / dt if tp_step0 is not None else 0.0,
                "throughput/trainer_intake_per_sec": (last_ingested - tp_ingest0) / dt if tp_ingest0 is not None else 0.0,
                # fractions of actor wall time
                "throughput/actor_nn_wait_frac": tp_wait_s / busy if busy else 0.0,
                "throughput/actor_search_cpu_frac": (tp_search_s - tp_wait_s) / busy if busy else 0.0,
                "throughput/actor_python_loop_frac": tp_loop_s / busy if busy else 0.0,
            }
            print("[Throughput] " + "  ".join(f"{k.split('/')[1]}={v:.3f}" for k, v in stats.items()), flush=True)
            if wandb_run and last_train_step is not None:
                if last_train_step >= wandb_run.step:
                    wandb_run.log(stats, step=last_train_step)
            tp_t0, tp_moves, tp_search_s, tp_loop_s, tp_wait_s = now, 0, 0.0, 0.0, 0.0
            tp_first_t = tp_last_t      # the next window's moves are those reported after this point
            tp_step0 = last_train_step
            tp_ingest0 = last_ingested
        try:
            msg = log_queue.get(timeout=1.0)
            if msg['type'] == 'actor_progress':
                if tp_first_t is None:          # first report ever: it only opens the interval
                    tp_first_t = tp_last_t = msg['t']
                else:
                    tp_moves += msg['moves']
                    tp_last_t = msg['t']
                tp_search_s += msg['search_s']
                tp_loop_s += msg['loop_s']
                tp_wait_s += msg['nn_wait_s']
            elif msg['type'] == 'game_result':
                status = msg.get('status', 'Unknown')
                if status == 'Checkmate' or msg.get('checkmate'):
                    total_checkmates += 1
                    if 'game_length' in msg:
                        checkmate_lengths.append(msg['game_length'])
                elif status == 'Stalemate':
                    total_stalemates += 1
                elif status == 'DrawMaxMoves':
                    total_draw_max_moves += 1
                elif status == 'DrawFiftyMoveRule':
                    total_draw_fifty_moves += 1
                elif status == 'DrawThreefoldRepetition':
                    total_draw_threefold += 1
                elif status == 'DrawInsufficientMaterial':
                    total_draw_material += 1
                else:
                    total_draws_other += 1
                if 'game_length' in msg:
                    game_lengths.append(msg['game_length'])
                if 'white_first_move' in msg:
                    white_first_moves[msg['white_first_move']] += 1
                if 'black_first_move' in msg:
                    black_first_moves[msg['black_first_move']] += 1
            elif msg['type'] == 'actor_shutdown':
                total_moves_played += msg.get('moves', 0)
            elif msg['type'] == 'train_stats':
                step = msg.get('step')
                last_train_step = step
                last_ingested = msg['data'].get("buffer/ingested_total")
                if tp_step0 is None:
                    tp_step0 = step
                    tp_ingest0 = last_ingested
                log_dict = msg.get('data', {})
                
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
                    log_dict["game/checkmate_avg_length"] = np.mean(checkmate_lengths)
                    log_dict["game/checkmate_std_length"] = np.std(checkmate_lengths)
                    checkmate_lengths = []
                
                # Log top 10 first moves for white and black
                for move, count in white_first_moves.most_common(10):
                    log_dict[f"opening/white_{move}"] = count
                for move, count in black_first_moves.most_common(10):
                    log_dict[f"opening/black_{move}"] = count
                
                if wandb_run:
                    if step > wandb_run.step or wandb_run.step == 0:
                        wandb_run.log(log_dict, step=step)
                else:
                    if "game/checkmate_avg_length" in log_dict:
                        print(f"[Logger Checkpoints] Step {step} | Checkmate stats: avg={log_dict['game/checkmate_avg_length']:.2f}, std={log_dict['game/checkmate_std_length']:.2f}")
        except Empty:
            if stop_event.is_set():
                break
            continue

    total_games = total_checkmates + total_stalemates + total_draw_max_moves + total_draw_fifty_moves + total_draw_threefold + total_draw_material + total_draws_other
    print(f"\n[Logger] Run finished. Total games played by actors: {total_games}")
    print(f"[Logger] Total individual moves generated across all active boards: {total_moves_played}")
    print(f"[Logger] Checkmates: {total_checkmates}, Stalemates: {total_stalemates}, MaxMove: {total_draw_max_moves}, 50Move: {total_draw_fifty_moves}, 3Fold: {total_draw_threefold}, Material: {total_draw_material}")
    
    # Save statistics for resume (skipped when --no-wandb for clean benchmark runs)
    if persist_stats:
        try:
            saved_stats = {
                'total_checkmates': total_checkmates,
                'total_stalemates': total_stalemates,
                'total_draw_max_moves': total_draw_max_moves,
                'total_draw_fifty_moves': total_draw_fifty_moves,
                'total_draw_threefold': total_draw_threefold,
                'total_draw_material': total_draw_material,
                'total_draws_other': total_draws_other,
                'total_moves_played': total_moves_played,
                'white_first_moves': white_first_moves,
                'black_first_moves': black_first_moves,
                'wandb_id': wandb_id,
            }
            with open(stats_path, 'wb') as f:
                pickle.dump(saved_stats, f)
            print(f"[Logger] Saved persistent statistics to {stats_path}")
        except Exception as e:
            print(f"[Logger] Error saving stats to {stats_path}: {e}")

    if wandb_run:
        wandb_run.finish()
    print("[Logger] Shutdown complete.")

def actor_process(process_id, shm_name, request_ready, response_ready, data_queue, log_queue, stop_event, config, progress=None):
    """Actor process: CPU-only, uses SharedMemoryChannel for zero-copy inference."""
    torch.set_num_threads(1)

    # Limit rayon threads
    num_actors = config["num_actors"]
    rayon_threads = max(2, os.cpu_count() // max(1, num_actors))
    os.environ['RAYON_NUM_THREADS'] = str(rayon_threads)

    mcts = MCTS(
        c_puct=config.get("c_puct", 4.0),
        dirichlet_epsilon=config.get("dirichlet_epsilon", 0.25),
        dirichlet_alpha=config.get("dirichlet_alpha", 0.3),
        use_gumbel=config.get("use_gumbel", False),
        c_visit=config.get("c_visit", 50.0),
        c_scale=config.get("c_scale", 0.1),
        max_num_considered_actions=config.get("max_num_considered_actions", 16),
    )
    use_gumbel = config.get("use_gumbel", False)
    
    nn_evaluator = SharedMemoryChannel(process_id, num_actors, config["games_per_actor"], shm_name, stop_event)

    num_parallel_games = config["games_per_actor"]
    boards = [ChessBoard() for _ in range(num_parallel_games)]
    game_histories = [[] for _ in range(num_parallel_games)]
    first_moves = [{} for _ in range(num_parallel_games)]
    total_games_played_by_actor = 0
    mcts_search_calls = 0

    t_search_total = 0.0
    t_move_total = 0.0
    steps_count = 0

    # Wait briefly for inference server to be ready
    time.sleep(2)

    max_per_step = config.get("max_positions_per_step")
    while not stop_event.is_set():
        if max_per_step and progress is not None:
            # Throttle: stay within max_per_step positions per training step (progress = [ingested, steps])
            while (progress[0] > config["min_batch_size"] + max_per_step * progress[1]) and not stop_event.is_set():
                time.sleep(0.01)
        batch_to_search = boards
        t0_search = time.perf_counter()
        try:
            target_idx, target_val, target_offsets, search_actions = mcts.search_sparse(batch_to_search, config["mcts_simulations"], nn_evaluator)
            mcts_search_calls += 1
            # Where this actor's time went since the last report (for throughput logging).
            # Reported every search: the actors move in lockstep, so coarser reports arrive
            # in bursts that quantise the logger's 30 s rate windows.
            log_queue.put({
                'type': 'actor_progress',
                'moves': num_parallel_games, 't': time.time(),
                'search_s': t_search_total, 'loop_s': t_move_total, 'nn_wait_s': nn_evaluator._wait_s,
            })
            t_search_total = t_move_total = nn_evaluator._wait_s = 0.0
        except Exception as e:
            if stop_event.is_set():
                break
            print(f"[Actor {process_id}] Error during MCTS search: {e}.")
            stop_event.set()
            break
        
        t1_search = time.perf_counter()
        t_search_total += (t1_search - t0_search)

        num_random_moves = config.get("opening_random_moves", 0)
        opening_temp_plies = config.get("opening_temp_plies", 0)
        opening_temperature = config.get("opening_temperature", 1.0)
        for i in range(num_parallel_games):
            current_board = boards[i]

            # Store the SPARSE policy target + lightweight metadata (slices of the flat
            # arrays returned by the search; pickling a slice sends only its elements).
            start, end = target_offsets[i], target_offsets[i + 1]
            nz_idx = target_idx[start:end]
            nz_val = target_val[start:end]
            game_histories[i].append((current_board.fen, current_board.move_count, current_board.halfmove_clock, nz_idx, nz_val))

            move_uci = None
            if num_random_moves > 0 and current_board.move_count < num_random_moves:
                # Opening Randomization (First N moves)
                move_uci = np.random.choice(current_board.get_legal_moves())
                new_board = current_board.make_move(move_uci)
            elif use_gumbel and current_board.move_count < opening_temp_plies and len(nz_idx) > 0:
                # Opening diversity: once the policy is near-certain, Gumbel sampling replays
                # the same opening. Sample the first plies from the target flattened by a
                # temperature (target^(1/T)); the stored training target is unchanged.
                w = nz_val.astype(np.float64) ** (1.0 / opening_temperature)
                k = np.random.choice(len(w), p=w / w.sum())
                move_uci = get_move_uci_from_index(current_board, int(nz_idx[k]))
                new_board = current_board.make_move_index(int(nz_idx[k]))
            elif use_gumbel:
                # Gumbel noise at the root already provides exploration: play the
                # sequential-halving winner rather than sampling from the target.
                new_board = current_board.make_move_index(int(search_actions[i]))
            else:
                policy = np.zeros(POLICY_SIZE, dtype=np.float32)
                policy[nz_idx] = nz_val
                move_uci = select_move(policy, current_board, config)
                new_board = current_board.make_move(move_uci)

            # Track first moves
            if current_board.move_count <= 1:
                if move_uci is None:
                    move_uci = get_move_uci_from_index(current_board, int(search_actions[i]))
                first_moves[i]['white' if current_board.move_count == 0 else 'black'] = move_uci

            boards[i] = new_board
            status = new_board.get_game_status()

            if status != GameStatus.Ongoing:
                total_games_played_by_actor += 1
                
                terminal_value = 0.0
                # print(f"[Actor {process_id}] Game {total_games_played_by_actor} finished. Status: {status}")

                log_queue.put({
                    'type': 'game_result', 
                    'status': str(status).split('.')[-1],
                    'actor_id': process_id,
                    'game_length': len(game_histories[i]),
                    'white_first_move': first_moves[i].get('white', ''),
                    'black_first_move': first_moves[i].get('black', ''),
                })
                if status == GameStatus.Checkmate:
                    terminal_value = 1.0
                else:
                    terminal_value = 0.0
                
                # Undersample draws if requested
                if status != GameStatus.Checkmate:
                    keep_prob = config.get("draw_keep_prob", 1.0)
                    if keep_prob < 1.0 and np.random.rand() > keep_prob:
                        boards[i] = ChessBoard()
                        game_histories[i] = []
                        first_moves[i] = {}
                        continue

                # Batch entire game into a single queue put (avoids 500 blocking puts)
                # Send sparse policies through the queue (~250 bytes vs 18.7KB per move)
                game_data = []
                current_value = terminal_value
                for fen, move_count, halfmove_clock, nz_i, nz_v in reversed(game_histories[i]):
                    game_data.append((fen, move_count, halfmove_clock, nz_i, nz_v, current_value))
                    current_value = -current_value
                data_queue.put(game_data)
                
                boards[i] = ChessBoard()
                game_histories[i] = []
                first_moves[i] = {}
        
        t_move_total += (time.perf_counter() - t1_search)
        steps_count += 1
        # if steps_count % 100 == 0:
        #     print(f"[Actor {process_id} Python Profiling] Over 100 steps: mcts.search={t_search_total*1000/100:.2f}ms/step, board_updates={t_move_total*1000/100:.2f}ms/step")
        #     t_search_total = 0.0
        #     t_move_total = 0.0
    log_queue.put({
        'type': 'actor_shutdown',
        'actor_id': process_id,
        'moves': mcts_search_calls * num_parallel_games
    })
    nn_evaluator.close()
    data_queue.cancel_join_thread()
    
    log_queue.cancel_join_thread()
    print(f"[Actor {process_id}] Shutting down. Played {total_games_played_by_actor} games and called mcts.search {mcts_search_calls} times.")

def learning_rate(step, config):
    """Warmup-stable-decay: linear warmup, constant `lr`, then decay to `lr_min` between
    `lr_decay_start` and `lr_decay_end` (absolute training steps, so a resumed run keeps
    the same schedule). Without a decay window the rate stays constant after warmup."""
    base = config.get("lr", 8e-4)
    warmup = config.get("warmup_steps", 1000)
    if step < warmup:
        return base * (step + 1) / warmup
    start, end = config.get("lr_decay_start"), config.get("lr_decay_end")
    if start is None or end is None or step < start:
        return base
    lr_min = config.get("lr_min", base / 25)
    t = min(1.0, (step - start) / max(1, end - start))
    if config.get("lr_decay_shape", "cosine") == "linear":
        return base + (lr_min - base) * t
    return lr_min + (base - lr_min) * 0.5 * (1 + math.cos(math.pi * t))


def trainer_process(data_queue, log_queue, model_update_queue, stop_event, config, progress=None):
    print("[Trainer] Starting.")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = False
    if device.type == 'cuda':
        if torch.cuda.is_bf16_supported():
            use_amp = True

    net = build_net(config).to(device)
    if device.type == 'cuda':
        print("[Trainer] Compiling model for training...")
        net = torch.compile(net, mode='max-autotune-no-cudagraphs')

    optimizer = optim.AdamW(net.parameters(), lr=config.get("lr", 2e-4), weight_decay=config.get("weight_decay", 1e-4))

    checkpoint_dir = config["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    replay_buffer = NumpyReplayBuffer(capacity=config["replay_buffer_size"])
    step = 0
    total_training_time = 0

    latest_step = find_latest_step(checkpoint_dir)
    if latest_step is not None:
        try:
            print(f"[Trainer] Resuming training from step {latest_step}")
            model_state, optimizer_state, metadata = load_checkpoint(checkpoint_dir, latest_step, device)
            net.load_state_dict(model_state)
            if optimizer_state:
                optimizer.load_state_dict(optimizer_state)
            step = latest_step
            total_training_time = metadata.get("total_training_time", 0)
            print(f"[Trainer] Loaded model and optimizer state from step {step}. Total training time: {total_training_time:.2f}s")

            if config.get("save_replay_buffer", True):
                replay_buffer_path = os.path.join(checkpoint_dir, f"replay_{latest_step:06d}.pkl")
                if os.path.exists(replay_buffer_path):
                    with open(replay_buffer_path, 'rb') as f:
                        replay_buffer = pickle.load(f)
                    print(f"[Trainer] Loaded replay buffer with {len(replay_buffer)} experiences.")
                else:
                    print(f"[Trainer] No replay buffer found at {replay_buffer_path}.")

        except Exception as e:
            print(f"[Trainer] Could not load checkpoint, starting from scratch. Error: {e}")
            step = 0
            replay_buffer = NumpyReplayBuffer(capacity=config["replay_buffer_size"])

    if step == 0 and not config.get("profile", False):
        print("[Trainer] Starting new training run. Saving initial state.")
        metadata = {
            "step": 0,
            "config": config,
        }
        save_checkpoint(checkpoint_dir, 0, net.state_dict(), optimizer.state_dict(), metadata)

    # Push initial weights to inference server
    model_update_queue.put({k: v.cpu() for k, v in net.state_dict().items()})

    batch_size = config["training_batch_size"]
    min_batch_size = config["min_batch_size"]
    training_started = False
    
    samples_collected_since_last_train = 0
    time_last_train = time.time()
    last_fill_report = time.time()

    # Drain the data queue continuously in a background thread. Polling it between
    # training steps only picked up what fit in the queue's pipe (a couple of games),
    # so finished games backed up in the actors' memory and reached the buffer late.
    buffer_lock = threading.Lock()
    ingested = {"pending": 0, "total": 0}

    def ingest_games():
        while not stop_event.is_set():
            try:
                game_data = data_queue.get(timeout=0.5)
            except Empty:
                continue
            # Each item is a batched game: list of (fen, move_count, halfmove_clock, nz_i, nz_v, value)
            # Store SPARSE policies in buffer (~300 bytes vs 18.7KB dense per entry)
            with buffer_lock:
                for fen, move_count, halfmove_clock, nz_i, nz_v, value in game_data:
                    replay_buffer.add([fen, move_count, halfmove_clock, nz_i, nz_v, value])
                ingested["pending"] += len(game_data)
                ingested["total"] += len(game_data)
                if progress is not None:
                    progress[0] += len(game_data)

    threading.Thread(target=ingest_games, name="ingest", daemon=True).start()

    while not stop_event.is_set():
        with buffer_lock:
            new_samples = ingested["pending"]
            ingested["pending"] = 0

        if not training_started:
            if len(replay_buffer) >= min_batch_size:
                print("[Trainer] Minimum buffer size reached. Starting training.")
                training_started = True
                time_last_train = time.time() # Reset timer when training actually starts
                samples_collected_since_last_train = 0 # Reset counter to avoid initial spike
            else:
                if time.time() - last_fill_report >= 30:
                    print(f"[Trainer] Filling replay buffer: {len(replay_buffer):,} / {min_batch_size:,} positions")
                    last_fill_report = time.time()
                time.sleep(1)
                continue

        samples_collected_since_last_train += new_samples
        if samples_collected_since_last_train < batch_size:
            time.sleep(0.005)

        if samples_collected_since_last_train >= batch_size:
            target_ratio = config.get("train_ratio", 1.0)
            num_updates = int(samples_collected_since_last_train * target_ratio // batch_size)
            num_updates = max(1, num_updates)

            train_dt = time.time() - time_last_train
            samples_per_sec = samples_collected_since_last_train / train_dt if train_dt > 0 else 0

            for i in range(num_updates):
                update_t0 = time.time() # Bug 3: local timer for each update
                with buffer_lock:
                    samples = replay_buffer.sample(batch_size)
                fen_states, move_counts, halfmove_clocks, nz_indices, nz_values, values = zip(*samples)

                state_array = ChessBoard.batch_to_feature_planes(list(fen_states), list(move_counts), list(halfmove_clocks))
                # Reconstruct dense policies only for the training batch (512 entries, not 200K)
                policy_array = np.zeros((batch_size, POLICY_SIZE), dtype=np.float32)
                for j in range(batch_size):
                    policy_array[j, nz_indices[j]] = nz_values[j]
                value_array = np.array(values, dtype=np.float32)

                state_batch = torch.from_numpy(state_array).to(device, non_blocking=True)
                policy_batch = torch.from_numpy(policy_array).to(device, non_blocking=True)
                value_batch = torch.from_numpy(value_array).view(-1, 1).to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    pred_policy_logits, pred_value = net(state_batch)
                    # Cross-entropy: -(target * log_pred).sum() — handles zero targets safely
                    policy_loss = -(policy_batch * pred_policy_logits).sum(dim=1).mean()
                    value_loss = F.mse_loss(pred_value, value_batch)
                    total_loss = policy_loss + value_loss

                for pg in optimizer.param_groups:
                    pg['lr'] = learning_rate(step, config)

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=config.get("grad_clip", 1.0))
                optimizer.step()
                step += 1
                if progress is not None:
                    progress[1] += 1

                dt = time.time() - update_t0
                total_training_time += dt

                if step % config["log_every"] == 0:
                    # Phase 6: Calculate additional stats for logging
                    with torch.no_grad():
                        policy_probs = torch.exp(pred_policy_logits)
                        entropy = -(policy_probs * pred_policy_logits).sum(dim=1).mean()
                        
                    # print(f"step {step:06d} | loss: {total_loss.item():.4f} | policy_loss: {policy_loss.item():.4f} | value_loss: {value_loss.item():.4f} | entropy: {entropy.item():.2f} | samples/sec: {samples_per_sec:.2f}")
                    
                    # Never let the trainer wait on logging: drop this step's stats if the queue is full
                    msg = {
                        'type': 'train_stats',
                        'step': step,
                        'data': {
                            "loss/total": total_loss.item(),
                            "loss/policy": policy_loss.item(),
                            "loss/value": value_loss.item(),
                            "loss/entropy": entropy.item(),
                            "value/mean_pred": pred_value.mean().item(),
                            "value/std_pred": pred_value.std().item(),
                            "value/mean_target": value_batch.mean().item(),
                            "buffer/size": len(replay_buffer),
                            "buffer/ingested_total": ingested["total"],
                            "buffer/queue": data_queue.qsize(),
                            "train/lr": optimizer.param_groups[0]['lr'],
                            "stats/samples_per_sec": samples_per_sec,
                            "stats/total_training_time": total_training_time,
                        }
                    }
                    try:
                        log_queue.put_nowait(msg)
                    except Full:
                        pass

                if step > 0 and step % config["model_save_interval"] == 0 and not config.get("profile", False):
                    metadata = {
                        "step": step,
                        "config": config,
                        "total_training_time": total_training_time,
                    }
                    save_checkpoint(checkpoint_dir, step, net.state_dict(), optimizer.state_dict(), metadata)
                    # Push updated weights to inference server
                    model_update_queue.put({k: v.cpu() for k, v in net.state_dict().items()})
                    
                    if config.get("save_replay_buffer", True):
                        replay_buffer_path = os.path.join(checkpoint_dir, f"replay_{step:06d}.pkl")
                        try:
                            with open(replay_buffer_path, 'wb') as f, buffer_lock:
                                pickle.dump(replay_buffer, f)
                            # print(f"[Trainer] Saved replay buffer to {replay_buffer_path}")
                        except Exception as e:
                            print(f"[Trainer] Error saving replay buffer during checkpoint: {e}")

            samples_collected_since_last_train %= batch_size
            time_last_train = time.time()

    print(f"\n[Trainer] Shutdown signal received. Saving final state at step {step}...")
    if not config.get("profile", False):
        metadata = {
            "step": step,
            "config": config,
            "total_training_time": total_training_time,
        }
        save_checkpoint(checkpoint_dir, step, net.state_dict(), optimizer.state_dict(), metadata)
    
    try:
        if config.get("save_replay_buffer", True):
            replay_buffer_path = os.path.join(checkpoint_dir, f"replay_{step:06d}.pkl")
            with open(replay_buffer_path, 'wb') as f, buffer_lock:
                pickle.dump(replay_buffer, f)
            print(f"[Trainer] Saved final replay buffer to {replay_buffer_path}")
    except Exception as e:
        print(f"[Trainer] Error saving final replay buffer: {e}")

    print("[Trainer] Shutdown complete.")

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
        assert False, f"No legal moves found for board: {board.fen()}"
        
    sorted_indices = np.argsort(policy)[::-1]
    for move_idx in sorted_indices:
        move_uci = get_move_uci_from_index(board, int(move_idx))
        if move_uci in legal_moves:
            return move_uci
            
    assert False, f"Policy from MCTS did not contain any legal moves for FEN: {board.fen()}"

def profiled_actor_process(process_id, shm_name, request_ready, response_ready, data_queue, log_queue, stop_event, config, **kw):
    profiler = cProfile.Profile()
    profiler.enable()
    actor_process(process_id, shm_name, request_ready, response_ready, data_queue, log_queue, stop_event, config, **kw)
    profiler.disable()
    
    print(f"\n--- Actor {process_id} Profile (Top 30) ---")
    stats = pstats.Stats(profiler).sort_stats('cumulative')
    stats.print_stats(50)
    print(f"--- End Actor {process_id} Profile ---\n")

def profiled_trainer_process(data_queue, log_queue, model_update_queue, stop_event, config, **kw):
    profiler = cProfile.Profile()
    profiler.enable()
    trainer_process(data_queue, log_queue, model_update_queue, stop_event, config, **kw)
    profiler.disable()

    print(f"\n--- Trainer Profile (Top 30) ---")
    stats = pstats.Stats(profiler).sort_stats('cumulative')
    stats.print_stats(30)
    print(f"--- End Trainer Profile ---\n")


def run_parallel_training(config):
    duration_seconds = config["duration"]
    profile = config.get("profile", False)
    
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"[Manager] Found {num_gpus} GPUs.")
    else:
        num_gpus = 0
        print("[Manager] No GPUs found, using CPU.")

    data_queue = mp.Queue(maxsize=config["queue_max_size"])
    log_queue = mp.Queue(maxsize=10000)
    model_update_queue = mp.Queue(maxsize=5)
    stop_event = mp.Event()

    # Global shared memory for actor<>inference communication
    num_actors = config["num_actors"]
    games_per_actor = config["games_per_actor"]
    shm_size = SharedMemoryChannel.compute_shm_size(num_actors, games_per_actor)
    shm_name = f"naz_global_{os.getpid()}"
    global_shm = shared_memory.SharedMemory(name=shm_name, create=True, size=shm_size)

    all_processes = []
    
    trainer_target = profiled_trainer_process if profile else trainer_process
    actor_target = profiled_actor_process if profile else actor_process

    logger = mp.Process(target=logging_process, args=(log_queue, stop_event, config))
    logger.start()
    all_processes.append(logger)

    # Start inference server (uses the single global SHM)
    inf_server = mp.Process(target=inference_process, args=([shm_name], None, None, model_update_queue, stop_event, config))
    inf_server.start()
    all_processes.append(inf_server)

    # Start trainer
    # [positions ingested, training steps] this session, for --max-positions-per-step
    progress = mp.Array('q', 2, lock=False)
    trainer = mp.Process(target=trainer_target, args=(data_queue, log_queue, model_update_queue, stop_event, config),
                         kwargs={"progress": progress})
    trainer.start()
    all_processes.append(trainer)

    # Start CPU-only actors (all use same SHM name but different actor_ids)
    for i in range(num_actors):
        actor = mp.Process(target=actor_target, args=(i, shm_name, None, None, data_queue, log_queue, stop_event, config),
                           kwargs={"progress": progress})
        actor.start()
        all_processes.append(actor)
    
    start_time = time.time()
    try:
        while time.time() - start_time < duration_seconds and not stop_event.is_set():
            for p in all_processes:
                if not p.is_alive():
                    print(f"[Manager] A process ({p.name}) terminated unexpectedly. Stopping all processes.")
                    stop_event.set()
                    break
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[Manager] Keyboard interrupt received. Signaling processes to stop...")
        stop_event.set()

    if not stop_event.is_set():
        print("\n[Manager] Time limit reached. Signaling processes to stop...")
        stop_event.set()

    print("[Manager] Waiting for processes to shut down gracefully...")
    # Join actors first to ensure they finish sending data
    for p in all_processes:
        if "Process-" in p.name or "actor" in p.name.lower(): # Crude way to identify actors if name not set
             p.join(timeout=5.0)
             
    # The trainer pickles the replay buffer on shutdown, which takes minutes for millions of
    # positions: give it time instead of killing it mid-write (that leaves a truncated file)
    trainer.join(timeout=900)

    # Join everything else
    for p in all_processes:
        if p.is_alive():
            p.join(timeout=3.0)

    for p in all_processes:
        if p.is_alive():
            print(f"[Manager] Force terminating {p.name}...")
            p.terminate()
            p.join()
    
    print("[Manager] All processes have shut down.")

    # Cleanup global shared memory
    global_shm.close()
    try:
        global_shm.unlink()
        print(f"[Manager] Unlinked global SHM {shm_name}")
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
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping norm norm")
    parser.add_argument("--opening-temp-plies", type=int, default=0, help="Sample the first N plies of each self-play game from the search target flattened by --opening-temperature")
    parser.add_argument("--opening-temperature", type=float, default=1.0, help="Temperature T for those plies (target^(1/T))")
    parser.add_argument("--opening-random-moves", type=int, default=0, help="Number of random moves at start of game")
    
    # Gumbel MCTS
    parser.add_argument("--use-gumbel", action="store_true", default=True, help="Use Gumbel AlphaZero logic")
    parser.add_argument("--c-puct", type=float, default=4.0, help="PUCT exploration coefficient")
    parser.add_argument("--dirichlet-epsilon", type=float, default=0.25, help="Dirichlet noise weight")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3, help="Dirichlet noise alpha")
    parser.add_argument("--c-visit", type=float, default=50.0, help="Gumbel c_visit parameter")
    parser.add_argument("--c-scale", type=float, default=0.1, help="Gumbel c_scale parameter (mctx default 0.1)")
    parser.add_argument("--max-considered", type=int, dest="max_num_considered_actions", default=16, help="Gumbel root actions considered by sequential halving")
    parser.add_argument("--mcts-simulations", type=int, default=16, help="MCTS simulations per move")
    parser.add_argument("--max-positions-per-step", type=float, default=None, help="pause self-play while it is more than this many positions per training step ahead of the trainer (fixes data per step across hardware/code speeds)")
    parser.add_argument("--inference-timing", action="store_true", help="log the inference server's GPU time per round (input / network / output / idle)")
    parser.add_argument("--inference-backend", choices=["compile", "trt"], default="compile", help="torch.compile bf16, or TensorRT fp16 (needs tensorrt-cu13 and onnx)")
    parser.add_argument("--compile-dynamic", action="store_true", help="one dynamic-shape inference graph instead of one per batch size (slower, faster startup)")
    parser.add_argument("--inference-pipeline-depth", type=int, default=2, help="inference rounds in flight at once (1 = no overlap)")
    parser.add_argument("--inference-cpu-threads", type=int, default=2, help="torch CPU threads in the inference server")
    parser.add_argument("--replay-buffer-size", type=int, default=200000, help="Replay buffer capacity (positions)")

    # Network Architecture
    parser.add_argument("--num-res-blocks", type=int, dest="num_residual_blocks", default=10, help="Number of residual blocks")
    parser.add_argument("--num-filters", type=int, default=256, help="Number of filters in conv layers")
    parser.add_argument("--arch", choices=["resnet", "transformer"], default="resnet")
    parser.add_argument("--se", action="store_true", help="Squeeze-excitation in every residual block")
    parser.add_argument("--policy-head", choices=["fc", "conv"], default="fc", help="fc: 1x1 conv + linear; conv: AlphaZero 73 planes per square")
    parser.add_argument("--policy-channels", type=int, default=2, help="Channels before the fc policy layer")
    parser.add_argument("--value-channels", type=int, default=1, help="Channels before the value fc layers")
    parser.add_argument("--tf-layers", type=int, default=8, help="Transformer layers (--arch transformer)")
    parser.add_argument("--tf-dim", type=int, default=128, help="Transformer width (--arch transformer)")
    parser.add_argument("--tf-heads", type=int, default=8, help="Transformer attention heads (--arch transformer)")
    
    args = parser.parse_args()
    
    # Merge with default config
    config = DEFAULT_CONFIG.copy()
    config.update(vars(args))
    
    # Auto-generate run name if not provided
    if config["run"] is None:
        config["run"] = f"d{config['num_residual_blocks']}f{config['num_filters']}"
    
    # Organize checkpoints into subdirectories by run name
    config["checkpoint_dir"] = os.path.join(config["checkpoint_dir"], config["run"])
    
    print_banner()
    print_config(config)
    
    run_parallel_training(config)
