import argparse
import wandb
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

import cProfile
import pstats
import io

from .neural_network import AlphaZeroNet, NUM_INPUT_PLANES
from .checkpoint_manager import save_checkpoint, load_checkpoint, find_latest_step
from rust_mcts_core_py import MCTS, ChessBoard, GameStatus, POLICY_SIZE, get_move_uci_from_index, IS_DEBUG_BUILD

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
    "replay_buffer_size": 50000,
    "training_batch_size": 256,
    'min_batch_size': 10000,
    "mcts_simulations": 50,
    "temperature": 1.0,
    "temperature_drop_move": 40,
    
    "checkpoint_dir": "./checkpoints/",
    "save_replay_buffer": True,
    "model_save_interval": 50,
    "log_every": 1,

    "queue_max_size": 40000, 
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

class NNEvaluator:
    def __init__(self, model, device, config):
        self.model = model
        self.device = device
        self.config = config
        self.max_batch_size = config["games_per_actor"]
        self.model.eval()
        self.use_amp_inference = (device.type == 'cuda' and torch.cuda.is_bf16_supported())
        
        # Step 5.4: CUDA Graph Setup
        self.use_cuda_graph = config.get("use_cuda_graph", True) and device.type == 'cuda'
        self.graph_captured = False
        self.static_input = None
        self.static_policy = None
        self.static_value = None
        self.graph = None

    def __call__(self, board_features_batch):
        current_batch_size = board_features_batch.shape[0]

        if current_batch_size < self.max_batch_size:
            padded_batch = np.zeros((self.max_batch_size, *board_features_batch.shape[1:]), dtype=board_features_batch.dtype)
            padded_batch[:current_batch_size] = board_features_batch
            board_features_batch = padded_batch

        tensor_batch = torch.from_numpy(board_features_batch)
        tensor_batch = self.moveToGpu(tensor_batch)
        tensor_batch = tensor_batch.to(torch.bfloat16)

        if self.use_cuda_graph:
            if not self.graph_captured:
                # Capture the graph
                self.static_input = torch.zeros_like(tensor_batch)
                self.graph = torch.cuda.CUDAGraph()
                
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp_inference):
                    # Warmup
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            self.model(self.static_input, output_policy_in_prob=True)
                    torch.cuda.current_stream().wait_stream(s)
                    
                    # Capture
                    with torch.cuda.graph(self.graph):
                        self.static_policy, self.static_value = self.model(self.static_input, output_policy_in_prob=True)
                self.graph_captured = True

            self.static_input.copy_(tensor_batch)
            self.graph.replay()
            policy = self.static_policy[:current_batch_size].clone()
            value = self.static_value[:current_batch_size].clone()
        else:
            with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp_inference):
                policy, value = self.model(tensor_batch, output_policy_in_prob=True)
                policy = policy[:current_batch_size]
                value = value[:current_batch_size]

        policy_async = self.moveToCpu(policy)
        value_async = self.moveToCpu(value)

        policy_float32 = policy_async.to(torch.float32, non_blocking=False)
        value_float32 = value_async.to(torch.float32, non_blocking=False)

        return policy_float32.numpy(), value_float32.numpy()
    
    def moveToGpu(self, tensor):
        if self.device.type == 'cuda':
            return tensor.pin_memory().to(self.device, non_blocking=True)
        else:
            return tensor.to(self.device)

    def moveToCpu(self, tensor):
        return tensor.to('cpu', non_blocking=True)

def logging_process(log_queue, stop_event, config):
    print("[Logger] Starting.")
    use_wandb = not config.get("no_wandb", False)
    wandb_run = wandb.init(project="nano-alpha-zero", name=config["run"], config=config) if use_wandb else None

    total_checkmates = 0
    total_draws = 0
    game_lengths = []

    while not stop_event.is_set():
        try:
            msg = log_queue.get(timeout=1.0)
            if msg['type'] == 'game_result':
                if msg.get('checkmate'):
                    total_checkmates += 1
                else:
                    total_draws += 1
                if 'game_length' in msg:
                    game_lengths.append(msg['game_length'])
            elif msg['type'] == 'train_stats':
                step = msg.get('step')
                log_dict = msg.get('data', {})
                
                log_dict["game/checkmates"] = total_checkmates
                log_dict["game/draws"] = total_draws
                if game_lengths:
                    log_dict["game/avg_length"] = sum(game_lengths) / len(game_lengths)
                    log_dict["game/max_length"] = max(game_lengths)
                    log_dict["game/min_length"] = min(game_lengths)
                    game_lengths = []
                
                if wandb_run:
                    wandb_run.log(log_dict, step=step)
        except Empty:
            continue

    if wandb_run:
        wandb_run.finish()
    print("[Logger] Shutdown complete.")

def actor_process(process_id, device_id, data_queue, log_queue, stop_event, config):
    """
    Actor process now loads the model from the consolidated training state checkpoint.
    """
    os.environ['RAYON_NUM_THREADS'] = '10'
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    net = AlphaZeroNet(num_residual_blocks=config["num_residual_blocks"], num_filters=config["num_filters"]).to(device)
    if device.type == 'cuda':
        net = torch.compile(net, mode='max-autotune', fullgraph=True)

    mcts = MCTS(
        c_puct=config.get("c_puct", 4.0),
        dirichlet_epsilon=config.get("dirichlet_epsilon", 0.25),
        dirichlet_alpha=config.get("dirichlet_alpha", 0.3),
        use_gumbel=config.get("use_gumbel", False),
        c_visit=config.get("c_visit", 50.0),
        c_scale=config.get("c_scale", 1.0)
    )
    
    num_parallel_games = config["games_per_actor"]
    boards = [ChessBoard() for _ in range(num_parallel_games)]
    game_histories = [[] for _ in range(num_parallel_games)]
    total_games_played_by_actor = 0
    mcts_search_calls = 0

    last_model_mtime = -1
    nn_evaluator = None

    while not stop_event.is_set():
        try:
            latest_step = find_latest_step(config["checkpoint_dir"])
            if latest_step is not None and latest_step > last_model_mtime:
                # Load from the consolidated checkpoint
                model_state, _, _ = load_checkpoint(config["checkpoint_dir"], latest_step, device)
                net.load_state_dict(model_state)
                nn_evaluator = NNEvaluator(net, device, config)
                last_model_mtime = latest_step
            
            if nn_evaluator is None:
                time.sleep(1)
                continue
        except Exception as e:
            print(f"[Actor {process_id}] Error loading model: {e}. Retrying...")
            continue

        batch_to_search = boards
        try:
            policies = mcts.search(batch_to_search, config["mcts_simulations"], nn_evaluator)
            mcts_search_calls += 1
        except Exception as e:
            print(f"[Actor {process_id}] Error during MCTS search: {e}.")
            stop_event.set()
            break
        
        for i in range(num_parallel_games):
            current_board = boards[i]
            policy = policies[i]
            
            game_histories[i].append([current_board, policy])

            # Step 3.4: Opening Randomization (First N moves)
            num_random_moves = config.get("opening_random_moves", 0)
            if num_random_moves > 0 and current_board.move_count < num_random_moves:
                legal_moves = current_board.get_legal_moves()
                move_uci = np.random.choice(legal_moves)
            else:
                move_uci = select_move(policy, current_board, config)

            assert move_uci is not None, f"No legal move found for board: {current_board.fen()}"
            
            new_board = current_board.make_move(move_uci)
            boards[i] = new_board
            
            if new_board.get_game_status() != GameStatus.Ongoing:
                total_games_played_by_actor += 1
                
                terminal_value = 0.0
                status = new_board.get_game_status()

                log_queue.put({
                    'type': 'game_result', 
                    'checkmate': status == GameStatus.Checkmate,
                    'actor_id': process_id,
                    'game_length': len(game_histories[i])
                })
                if status == GameStatus.Checkmate:
                    terminal_value = 1.0
                else:
                    draw_penalty = config.get("draw_penalty", 0.0)
                    terminal_value = -draw_penalty
                
                current_value = terminal_value
                for board_state, pol in reversed(game_histories[i]):
                    data_queue.put([board_state.fen, board_state.move_count, pol, current_value])
                    current_value = -current_value
                
                boards[i] = ChessBoard()
                game_histories[i] = []

    data_queue.cancel_join_thread()
    log_queue.cancel_join_thread()
    print(f"[Actor {process_id}] Shutting down. Played {total_games_played_by_actor} games and called mcts.search {mcts_search_calls} times.")

def trainer_process(data_queue, log_queue, stop_event, config):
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

    batch_size = config["training_batch_size"]
    min_batch_size = config["min_batch_size"]
    training_started = False
    
    samples_collected_since_last_train = 0
    time_last_train = time.time()

    while not stop_event.is_set():
        new_samples = 0
        while True:
            try:
                sample = data_queue.get_nowait()
                replay_buffer.add(sample)
                new_samples += 1
            except Empty:
                break
        
        if not training_started:
            if len(replay_buffer) >= min_batch_size:
                print("[Trainer] Minimum buffer size reached. Starting training.")
                training_started = True
                time_last_train = time.time() # Reset timer when training actually starts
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
                fen_states, move_counts, policies, values = zip(*samples)

                state_array = ChessBoard.batch_to_feature_planes(list(fen_states), list(move_counts))
                policy_array = np.array(policies, dtype=np.float32)
                value_array = np.array(values, dtype=np.float32)

                state_batch = torch.from_numpy(state_array).to(device, non_blocking=True)
                policy_batch = torch.from_numpy(policy_array).to(device, non_blocking=True)
                value_batch = torch.from_numpy(value_array).view(-1, 1).to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    pred_policy_logits, pred_value = net(state_batch)
                    # Use KL Divergence for better numerical stability
                    policy_loss = F.kl_div(pred_policy_logits, policy_batch, reduction='batchmean')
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
                        
                    print(f"step {step:06d} | loss: {total_loss.item():.4f} | policy_loss: {policy_loss.item():.4f} | value_loss: {value_loss.item():.4f} | entropy: {entropy.item():.2f} | samples/sec: {samples_per_sec:.2f}")
                    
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
                    
                    if config.get("save_replay_buffer", True):
                        replay_buffer_path = os.path.join(checkpoint_dir, f"replay_{step:06d}.pkl")
                        try:
                            with open(replay_buffer_path, 'wb') as f:
                                pickle.dump(replay_buffer, f)
                            print(f"[Trainer] Saved replay buffer to {replay_buffer_path}")
                        except Exception as e:
                            print(f"[Trainer] Error saving replay buffer during checkpoint: {e}")

            samples_collected_since_last_train %= batch_size
            time_last_train = time.time()
        else:
            time.sleep(0.01)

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

def profiled_actor_process(process_id, device_id, data_queue, log_queue, stop_event, config):
    profiler = cProfile.Profile()
    profiler.enable()
    actor_process(process_id, device_id, data_queue, log_queue, stop_event, config)
    profiler.disable()
    
    print(f"\n--- Actor {process_id} Profile (Top 30) ---")
    stats = pstats.Stats(profiler).sort_stats('cumulative')
    stats.print_stats(50)
    print(f"--- End Actor {process_id} Profile ---\n")

def profiled_trainer_process(data_queue, log_queue, stop_event, config):
    profiler = cProfile.Profile()
    profiler.enable()
    trainer_process(data_queue, log_queue, stop_event, config)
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
    stop_event = mp.Event()
    
    all_processes = []
    
    trainer_target = profiled_trainer_process if profile else trainer_process
    actor_target = profiled_actor_process if profile else actor_process

    logger = mp.Process(target=logging_process, args=(log_queue, stop_event, config))
    logger.start()
    all_processes.append(logger)

    trainer = mp.Process(target=trainer_target, args=(data_queue, log_queue, stop_event, config))
    trainer.start()
    all_processes.append(trainer)

    for i in range(config["num_actors"]):
        device_id = i % num_gpus if num_gpus > 0 else "cpu"
        actor = mp.Process(target=actor_target, args=(i, device_id, data_queue, log_queue, stop_event, config))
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
    for p in all_processes:
        p.join(timeout=3.0)

    for p in all_processes:
        if p.is_alive():
            print(f"[Manager] Force terminating {p.name}...")
            p.terminate()
            p.join()
    
    print("[Manager] All processes have shut down.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AlphaZero Chess Training")
    
    # Logging & Runtime
    parser.add_argument("--run", type=str, default=None, help="WandB run name (default: auto-generated dXfY)")
    parser.add_argument("--no-wandb", action="store_true", help="Disable WandB logging")
    parser.add_argument("--duration", type=int, default=3600, help="Training duration in seconds")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints/", help="Dir to save checkpoints")
    parser.add_argument("--log-every", type=int, default=100, help="Steps between logging")
    parser.add_argument("--save-every", type=int, dest="model_save_interval", default=500, help="Steps between checkpoints")
    parser.add_argument("--no-save-replay", action="store_false", dest="save_replay_buffer", help="Disable saving the replay buffer")
    parser.add_argument("--profile", action="store_true", help="Enable profiling (disables checkpoints)")
    
    # Hyperparameters
    parser.add_argument("--num-actors", type=int, default=1, help="Number of actor processes")
    parser.add_argument("--games-per-actor", type=int, default=512, help="Parallel games per actor")
    parser.add_argument("--batch-size", type=int, dest="training_batch_size", default=256, help="Training batch size")
    parser.add_argument("--min-batch-size", type=int, dest="min_batch_size", default=10000, help="Minimum buffer size before training starts")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    
    # Optimization & Algorithm
    parser.add_argument("--train-ratio", type=float, default=1.0, help="Ratio of training updates to collected samples")
    parser.add_argument("--draw-penalty", type=float, default=0.0, help="Penalty for draws (0.0 to 1.0)")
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
    parser.add_argument("--no-cuda-graph", action="store_false", dest="use_cuda_graph", help="Disable CUDA graphs")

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
