
import math
import argparse
import wandb
from collections import Counter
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
from queue import Empty
from multiprocessing import shared_memory

import cProfile
import pstats
import io

from .neural_network import AlphaZeroNet, NUM_INPUT_PLANES
from .checkpoint_manager import save_checkpoint, load_checkpoint, find_latest_step
from rust_mcts_core_py import MCTS, ChessBoard, GameStatus, Player, POLICY_SIZE, get_move_uci_from_index, IS_DEBUG_BUILD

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
        print(f"🎲 MCTS: Gumbel AlphaZero (c_visit={config.get('c_visit', 50.0)}, c_scale={config.get('c_scale', 1.0)})")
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
    "c_scale": 1.0,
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
        
        # Step 4.4: Simple recency weighting. 
        # Since it's a circular buffer, the most recent samples are near self.position-1
        # We'll use a linear weighting based on distance from self.position
        indices = np.arange(self.size)
        # Distance from the 'newest' element
        dist = (self.position - 1 - indices) % self.size
        weights = np.exp(-dist / self.capacity * 5.0) # Decay constant of 0.2 buffer size
        weights /= weights.sum()
        
        selected_indices = np.random.choice(self.size, size=batch_size, p=weights, replace=True)
        return self.buffer[selected_indices]

    def __len__(self):
        return self.size

class SharedMemoryChannel:
    """Zero-copy shared memory channel between an actor and the inference server.
    
    Replaces queue-based ProxyEvaluator with direct shared memory reads/writes
    and lightweight mp.Event synchronization for the actor<>inference hot path.
    """
    
    @staticmethod
    def compute_shm_size(games_per_actor):
        """Compute total shared memory size in bytes for one actor."""
        features_count = games_per_actor * NUM_INPUT_PLANES * 8 * 8
        policy_count = games_per_actor * POLICY_SIZE
        value_count = games_per_actor
        meta_count = 1  # batch size (int32)
        # features and policy stored as float16 (2 bytes), value/meta as float32/int32 (4 bytes)
        return (features_count + policy_count) * 2 + value_count * 4 + meta_count * 4

    @staticmethod
    def compute_offsets(games_per_actor):
        """Returns byte offsets for each region in the shared memory block."""
        feat_bytes = games_per_actor * NUM_INPUT_PLANES * 8 * 8 * 2  # float16
        pol_bytes = games_per_actor * POLICY_SIZE * 2  # float16
        val_bytes = games_per_actor * 4
        return {
            'features': 0,
            'policy': feat_bytes,
            'value': feat_bytes + pol_bytes,
            'batch_size': feat_bytes + pol_bytes + val_bytes,
        }

    def __init__(self, actor_id, games_per_actor, shm_name, request_ready, response_ready, stop_event=None):
        self.actor_id = actor_id
        self.games_per_actor = games_per_actor
        self.request_ready = request_ready
        self.response_ready = response_ready
        self.stop_event = stop_event

        self.shm = shared_memory.SharedMemory(name=shm_name, create=False)
        offsets = self.compute_offsets(games_per_actor)

        self.features_view = np.ndarray(
            (games_per_actor, NUM_INPUT_PLANES, 8, 8),
            dtype=np.float16, buffer=self.shm.buf, offset=offsets['features']
        )
        self.policy_view = np.ndarray(
            (games_per_actor, POLICY_SIZE),
            dtype=np.float16, buffer=self.shm.buf, offset=offsets['policy']
        )
        self.value_view = np.ndarray(
            (games_per_actor,),
            dtype=np.float32, buffer=self.shm.buf, offset=offsets['value']
        )
        self.batch_size_view = np.ndarray(
            (1,), dtype=np.int32, buffer=self.shm.buf, offset=offsets['batch_size']
        )

        self._call_count = 0
        self._write_s = 0.0
        self._wait_s = 0.0
        self._log_every = 250

    def __call__(self, board_features_batch):
        """Actor-side: write features to shm, signal, wait for response."""
        batch_size = board_features_batch.shape[0]

        t0 = time.perf_counter()
        self.features_view[:batch_size] = board_features_batch
        self.batch_size_view[0] = batch_size
        self._write_s += time.perf_counter() - t0

        # Signal inference server
        self.request_ready.set()

        # Wait for response
        t1 = time.perf_counter()
        if self.stop_event is not None:
            while not self.response_ready.wait(timeout=0.1):
                if self.stop_event.is_set():
                    raise RuntimeError("Inference server exited")
        else:
            self.response_ready.wait()
        self.response_ready.clear()
        self._wait_s += time.perf_counter() - t1

        self._call_count += 1
        # if self._call_count % self._log_every == 0:
        #     avg_write = self._write_s / self._call_count * 1000
        #     avg_wait = self._wait_s / self._call_count * 1000
        #     print(f"[Actor {self.actor_id}] write={avg_write:.2f}ms  wait={avg_wait:.2f}ms  total={avg_write+avg_wait:.2f}ms  over {self._call_count} calls")

        # Copy out before next write overwrites them
        policy = self.policy_view[:batch_size].copy()
        value = self.value_view[:batch_size].copy()
        return policy, value

    def close(self):
        self.shm.close()

def inference_process(shm_names, request_ready_events, response_ready_events, model_update_queue, stop_event, config):
    """Centralized inference server using shared memory for zero-copy communication."""
    print("[Inference] Starting.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = AlphaZeroNet(num_residual_blocks=config["num_residual_blocks"], num_filters=config["num_filters"]).to(device)
    if device.type == 'cuda':
        print("[Inference] Compiling model...")
        net = torch.compile(net, mode='max-autotune', fullgraph=True)
    net.eval()
    use_amp = (device.type == 'cuda' and torch.cuda.is_bf16_supported())

    num_actors = config["num_actors"]
    games_per_actor = config["games_per_actor"]

    # Open shared memory views for all actors
    channels = []
    for i in range(num_actors):
        ch = SharedMemoryChannel(i, games_per_actor, shm_names[i],
                                 request_ready_events[i], response_ready_events[i])
        channels.append(ch)

    # Wait for initial model weights from trainer
    while not stop_event.is_set():
        try:
            state_dict = model_update_queue.get(timeout=1.0)
            net.load_state_dict(state_dict)
            print("[Inference] Initial model weights loaded.")
            break
        except Empty:
            continue

    _infer_call_count = 0
    _total_forward_s = 0.0
    _total_batch_collect_s = 0.0
    _total_prep_s = 0.0
    _total_post_s = 0.0
    _total_post_copy_gpu_s = 0.0
    _total_post_sync_s = 0.0
    _total_post_numpy_s = 0.0
    _total_post_shm_s = 0.0
    _batch_size_counts = {}
    _log_every = 250

    # Pre-allocate buffers to avoid per-iteration allocations
    max_batch_sz = num_actors * games_per_actor
    padded_input = np.empty((max_batch_sz, NUM_INPUT_PLANES, 8, 8), dtype=np.float16)
    # Fill entire buffer with padding; active region overwritten each iteration
    padded_input[:] = PADDING_TENSOR_SINGLE
    if device.type == 'cuda':
        input_pinned = torch.empty(max_batch_sz, NUM_INPUT_PLANES, 8, 8, dtype=torch.float16, pin_memory=True)
        policy_staging = torch.empty(max_batch_sz, POLICY_SIZE, dtype=torch.float16, pin_memory=True)
        value_staging = torch.empty(max_batch_sz, 1, dtype=torch.float32, pin_memory=True)
    else:
        input_pinned = None
        policy_staging = torch.empty(max_batch_sz, POLICY_SIZE, dtype=torch.float16)
        value_staging = torch.empty(max_batch_sz, 1, dtype=torch.float32)

    while not stop_event.is_set():
        # Check for model updates (non-blocking)
        try:
            while True:
                state_dict = model_update_queue.get_nowait()
                net.load_state_dict(state_dict)
        except Empty:
            pass

        # Poll for ready actors
        t_collect_start = time.perf_counter()
        ready_actors = []
        while not ready_actors and not stop_event.is_set():
            for i in range(num_actors):
                if request_ready_events[i].is_set():
                    ready_actors.append(i)
                    request_ready_events[i].clear()
            if not ready_actors:
                time.sleep(0.0001)  # 100us spin

        if not ready_actors:
            continue

        # Quick drain: check for more actors that are already ready (no waiting)
        ready_set = set(ready_actors)
        for i in range(num_actors):
            if i not in ready_set and request_ready_events[i].is_set():
                ready_actors.append(i)
                request_ready_events[i].clear()

        _total_batch_collect_s += time.perf_counter() - t_collect_start

        # Read features from shared memory directly into pre-allocated padded buffer
        t_prep_start = time.perf_counter()
        batch_sizes = []
        offset = 0
        for actor_id in ready_actors:
            ch = channels[actor_id]
            bs = int(ch.batch_size_view[0])
            batch_sizes.append(bs)
            padded_input[offset:offset + bs] = ch.features_view[:bs]
            offset += bs

        actual_size = offset
        _batch_size_counts[actual_size] = _batch_size_counts.get(actual_size, 0) + 1

        # Pad to nearest power of 2 to keep CUDAGraph compilations bounded
        # (avoids padding to full max_batch_sz=12288 when actual=2048)
        padded_size = 1 << (actual_size - 1).bit_length() if actual_size > 0 else games_per_actor
        padded_size = min(padded_size, max_batch_sz)

        if device.type == 'cuda':
            tensor_batch = input_pinned[:padded_size].copy_(torch.from_numpy(padded_input[:padded_size]))
            tensor_batch = tensor_batch.to(device, non_blocking=True, dtype=torch.bfloat16)
        else:
            tensor_batch = torch.from_numpy(padded_input[:padded_size].copy()).to(torch.bfloat16)
        _total_prep_s += time.perf_counter() - t_prep_start

        t_forward_start = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            policy, value = net(tensor_batch, output_policy_in_prob=True)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        _total_forward_s += time.perf_counter() - t_forward_start

        # Write results directly to shared memory
        # Key: .float() on GPU is ~0.1ms vs ~25ms on CPU for bf16→f32
        t_post_start = time.perf_counter()

        policy_staging[:actual_size].copy_(policy[:actual_size].half(), non_blocking=True)
        value_staging[:actual_size].copy_(value[:actual_size].float(), non_blocking=True)
        t_post_copy_gpu = time.perf_counter()

        if device.type == 'cuda':
            torch.cuda.synchronize()
        t_post_sync = time.perf_counter()

        policy_np = policy_staging[:actual_size].numpy()
        value_np = value_staging[:actual_size].numpy().reshape(-1)
        t_post_numpy = time.perf_counter()

        offset = 0
        for idx, actor_id in enumerate(ready_actors):
            ch = channels[actor_id]
            bs = batch_sizes[idx]
            ch.policy_view[:bs] = policy_np[offset:offset + bs]
            ch.value_view[:bs] = value_np[offset:offset + bs]
            offset += bs
            response_ready_events[actor_id].set()
        t_post_shm = time.perf_counter()

        _total_post_s += t_post_shm - t_post_start
        _total_post_copy_gpu_s  = _total_post_copy_gpu_s  + (t_post_copy_gpu - t_post_start)
        _total_post_sync_s      = _total_post_sync_s      + (t_post_sync     - t_post_copy_gpu)
        _total_post_numpy_s     = _total_post_numpy_s     + (t_post_numpy    - t_post_sync)
        _total_post_shm_s       = _total_post_shm_s       + (t_post_shm      - t_post_numpy)

        _infer_call_count += 1
        # if _infer_call_count % _log_every == 0:
        #     n = _infer_call_count
        #     top_sizes = sorted(_batch_size_counts.items(), key=lambda x: -x[1])[:3]
        #     print(
        #         f"[Inference] calls={n}"
        #         f" | collect={_total_batch_collect_s/n*1000:.2f}ms"
        #         f" | prep={_total_prep_s/n*1000:.2f}ms"
        #         f" | forward={_total_forward_s/n*1000:.2f}ms"
        #         f" | post={_total_post_s/n*1000:.2f}ms"
        #         f"  (copy_gpu={_total_post_copy_gpu_s/n*1000:.2f}ms"
        #         f"  sync={_total_post_sync_s/n*1000:.2f}ms"
        #         f"  numpy={_total_post_numpy_s/n*1000:.2f}ms"
        #         f"  shm_write={_total_post_shm_s/n*1000:.2f}ms)"
        #         f" | batch sizes: {top_sizes}"
        #     )

    for ch in channels:
        ch.close()
    print("[Inference] Shutdown complete.")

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

    while True:
        try:
            msg = log_queue.get(timeout=1.0)
            if msg['type'] == 'game_result':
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

def actor_process(process_id, shm_name, request_ready, response_ready, data_queue, log_queue, stop_event, config):
    """Actor process: CPU-only, uses SharedMemoryChannel for zero-copy inference."""
    torch.set_num_threads(1)

    # Limit rayon threads to prevent contention: N actors × 24 default threads = disaster
    num_actors = config["num_actors"]
    rayon_threads = max(2, os.cpu_count() // max(1, num_actors))
    os.environ['RAYON_NUM_THREADS'] = str(rayon_threads)

    mcts = MCTS(
        c_puct=config.get("c_puct", 4.0),
        dirichlet_epsilon=config.get("dirichlet_epsilon", 0.25),
        dirichlet_alpha=config.get("dirichlet_alpha", 0.3),
        use_gumbel=config.get("use_gumbel", False),
        c_visit=config.get("c_visit", 50.0),
        c_scale=config.get("c_scale", 1.0)
    )
    
    nn_evaluator = SharedMemoryChannel(process_id, config["games_per_actor"], shm_name, request_ready, response_ready, stop_event)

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

    while not stop_event.is_set():
        batch_to_search = boards
        t0_search = time.perf_counter()
        try:
            policies = mcts.search(batch_to_search, config["mcts_simulations"], nn_evaluator)
            mcts_search_calls += 1
        except Exception as e:
            if stop_event.is_set():
                break
            print(f"[Actor {process_id}] Error during MCTS search: {e}.")
            stop_event.set()
            break
        
        t1_search = time.perf_counter()
        t_search_total += (t1_search - t0_search)

        for i in range(num_parallel_games):
            current_board = boards[i]
            policy = policies[i]

            # Store SPARSE policy + lightweight metadata instead of full board + dense policy.
            # Dense policy = 4672 × 4 bytes = 18.7KB per entry.
            # Sparse: ~20 nonzero entries × 6 bytes = ~120 bytes per entry. (~150× smaller)
            nz_idx = policy.nonzero()[0].astype(np.int16)
            nz_val = policy[nz_idx].copy()  # .copy() to detach from parent array
            game_histories[i].append((current_board.fen, current_board.move_count, current_board.halfmove_clock, nz_idx, nz_val))

            # Opening Randomization (First N moves)
            num_random_moves = config.get("opening_random_moves", 0)
            if num_random_moves > 0 and current_board.move_count < num_random_moves:
                legal_moves = current_board.get_legal_moves()
                move_uci = np.random.choice(legal_moves)
            else:
                move_uci = select_move(policy, current_board, config)

            assert move_uci is not None, f"No legal move found for board: {current_board.fen}"
            
            # Track first moves
            if current_board.move_count == 0:
                first_moves[i]['white'] = move_uci
            elif current_board.move_count == 1:
                first_moves[i]['black'] = move_uci

            new_board = current_board.make_move(move_uci)
            boards[i] = new_board
            
            if new_board.get_game_status() != GameStatus.Ongoing:
                total_games_played_by_actor += 1
                
                terminal_value = 0.0
                status = new_board.get_game_status()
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

def trainer_process(data_queue, log_queue, model_update_queue, stop_event, config):
    print("[Trainer] Starting.")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = False
    if device.type == 'cuda':
        if torch.cuda.is_bf16_supported():
            use_amp = True

    net = AlphaZeroNet(num_residual_blocks=config["num_residual_blocks"], num_filters=config["num_filters"]).to(device)
    if device.type == 'cuda':
        print("[Trainer] Compiling model for training...")
        net = torch.compile(net, mode='max-autotune')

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

    while not stop_event.is_set():
        new_samples = 0
        while True:
            try:
                game_data = data_queue.get_nowait()
                # Each item is a batched game: list of (fen, move_count, halfmove_clock, nz_i, nz_v, value)
                # Store SPARSE policies in buffer (~300 bytes vs 18.7KB dense per entry)
                for fen, move_count, halfmove_clock, nz_i, nz_v, value in game_data:
                    replay_buffer.add([fen, move_count, halfmove_clock, nz_i, nz_v, value])
                    new_samples += 1
            except Empty:
                break
        
        if not training_started:
            if len(replay_buffer) >= min_batch_size:
                print("[Trainer] Minimum buffer size reached. Starting training.")
                training_started = True
                time_last_train = time.time() # Reset timer when training actually starts
                samples_collected_since_last_train = 0 # Reset counter to avoid initial spike
            else:
                time.sleep(1)
                continue
        
        samples_collected_since_last_train += new_samples

        if samples_collected_since_last_train >= batch_size:
            target_ratio = config.get("train_ratio", 1.0)
            num_updates = int(samples_collected_since_last_train * target_ratio // batch_size)
            num_updates = max(1, num_updates)

            train_dt = time.time() - time_last_train
            samples_per_sec = samples_collected_since_last_train / train_dt if train_dt > 0 else 0

            for i in range(num_updates):
                update_t0 = time.time() # Bug 3: local timer for each update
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

                # Step 4.2: Learning Rate Warmup
                warmup_steps = config.get("warmup_steps", 1000)
                if step < warmup_steps:
                    lr_scale = min(1.0, (step + 1) / warmup_steps)
                    for pg in optimizer.param_groups:
                        pg['lr'] = config.get("lr", 2e-4) * lr_scale

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=config.get("grad_clip", 1.0))
                optimizer.step()
                step += 1

                dt = time.time() - update_t0
                total_training_time += dt

                if step % config["log_every"] == 0:
                    # Phase 6: Calculate additional stats for logging
                    with torch.no_grad():
                        policy_probs = torch.exp(pred_policy_logits)
                        entropy = -(policy_probs * pred_policy_logits).sum(dim=1).mean()
                        
                    # print(f"step {step:06d} | loss: {total_loss.item():.4f} | policy_loss: {policy_loss.item():.4f} | value_loss: {value_loss.item():.4f} | entropy: {entropy.item():.2f} | samples/sec: {samples_per_sec:.2f}")
                    
                    log_queue.put({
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
                            "buffer/queue": data_queue.qsize(),
                            "train/lr": optimizer.param_groups[0]['lr'],
                            "stats/samples_per_sec": samples_per_sec,
                            "stats/total_training_time": total_training_time,
                        }
                    })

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
                            with open(replay_buffer_path, 'wb') as f:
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
            with open(replay_buffer_path, 'wb') as f:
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

def profiled_actor_process(process_id, shm_name, request_ready, response_ready, data_queue, log_queue, stop_event, config):
    profiler = cProfile.Profile()
    profiler.enable()
    actor_process(process_id, shm_name, request_ready, response_ready, data_queue, log_queue, stop_event, config)
    profiler.disable()
    
    print(f"\n--- Actor {process_id} Profile (Top 30) ---")
    stats = pstats.Stats(profiler).sort_stats('cumulative')
    stats.print_stats(50)
    print(f"--- End Actor {process_id} Profile ---\n")

def profiled_trainer_process(data_queue, log_queue, model_update_queue, stop_event, config):
    profiler = cProfile.Profile()
    profiler.enable()
    trainer_process(data_queue, log_queue, model_update_queue, stop_event, config)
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

    # Shared memory for actor<>inference communication (replaces queues)
    games_per_actor = config["games_per_actor"]
    shm_size = SharedMemoryChannel.compute_shm_size(games_per_actor)
    shm_prefix = f"naz_{os.getpid()}"

    shm_objects = []
    shm_names = []
    request_ready_events = []
    response_ready_events = []

    for i in range(config["num_actors"]):
        name = f"{shm_prefix}_actor_{i}"
        shm = shared_memory.SharedMemory(name=name, create=True, size=shm_size)
        shm_objects.append(shm)
        shm_names.append(name)
        request_ready_events.append(mp.Event())
        response_ready_events.append(mp.Event())
    
    all_processes = []
    
    trainer_target = profiled_trainer_process if profile else trainer_process
    actor_target = profiled_actor_process if profile else actor_process

    logger = mp.Process(target=logging_process, args=(log_queue, stop_event, config))
    logger.start()
    all_processes.append(logger)

    # Start inference server (owns the GPU for inference)
    inf_server = mp.Process(target=inference_process, args=(shm_names, request_ready_events, response_ready_events, model_update_queue, stop_event, config))
    inf_server.start()
    all_processes.append(inf_server)

    # Start trainer (owns its own GPU model for training)
    trainer = mp.Process(target=trainer_target, args=(data_queue, log_queue, model_update_queue, stop_event, config))
    trainer.start()
    all_processes.append(trainer)

    # Start CPU-only actors
    for i in range(config["num_actors"]):
        actor = mp.Process(target=actor_target, args=(i, shm_names[i], request_ready_events[i], response_ready_events[i], data_queue, log_queue, stop_event, config))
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

    # Cleanup shared memory
    for shm in shm_objects:
        shm.close()
        try:
            shm.unlink()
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
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping norm norm")
    parser.add_argument("--opening-random-moves", type=int, default=0, help="Number of random moves at start of game")
    
    # Gumbel MCTS
    parser.add_argument("--use-gumbel", action="store_true", default=True, help="Use Gumbel AlphaZero logic")
    parser.add_argument("--c-puct", type=float, default=4.0, help="PUCT exploration coefficient")
    parser.add_argument("--dirichlet-epsilon", type=float, default=0.25, help="Dirichlet noise weight")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3, help="Dirichlet noise alpha")
    parser.add_argument("--c-visit", type=float, default=50.0, help="Gumbel c_visit parameter")
    parser.add_argument("--c-scale", type=float, default=1.0, help="Gumbel c_scale parameter")

    # Network Architecture
    parser.add_argument("--num-res-blocks", type=int, dest="num_residual_blocks", default=10, help="Number of residual blocks")
    parser.add_argument("--num-filters", type=int, default=256, help="Number of filters in conv layers")
    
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
