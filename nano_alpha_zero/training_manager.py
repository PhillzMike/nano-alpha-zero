# alphazero_py/training_manager.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import torch.nn.functional as F
import numpy as np
import time
import os
import pickle
from queue import Empty

import cProfile
import pstats
import io
from torch.utils.tensorboard import SummaryWriter
# --- END NEW ---

from .neural_network import AlphaZeroNet, NUM_INPUT_PLANES
from rust_mcts_core_py import MCTS, ChessBoard, GameStatus, POLICY_SIZE, get_move_uci_from_index, IS_DEBUG_BUILD

print(f"IS_DEBUG_BUILD: {IS_DEBUG_BUILD}")

# --- Shared Configuration ---
CONFIG = {
    "num_actors": 1,
    "games_per_actor": 512,
    "replay_buffer_size": 50000,
    "training_batch_size": 256,
    'min_batch_size': 10000,
    "mcts_simulations": 800,
    "temperature": 1.0,
    "temperature_drop_move": 40,
    
    # --- New/Modified Paths and Settings for Resumability ---
    "resume_training": True,  # Set to True to resume from the latest checkpoint
    "checkpoint_dir": "./checkpoints/",
    "training_state_path": "./checkpoints/lower_lr.pth",
    "replay_buffer_path": "./checkpoints/test_replay_buffer.pkl",
    "model_save_interval": 50,
    # ---------------------------------------------------------

    "queue_max_size": 40000, 
    "mcts_params": {
        "c_puct": 4,
        "dirichlet_epsilon": 0.25,
        "dirichlet_alpha": 0.3
    }
}

PADDING_FEN = "8/k7/8/K7/8/8/8/8 w - - 0 1"
padding_board = ChessBoard(fen=PADDING_FEN)
PADDING_TENSOR_SINGLE = padding_board.to_feature_planes()

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print("TF32 support for CUDA is enabled.")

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
        """Samples a batch using np.random.randint (with replacement)."""
        # Generate random indices from 0 to the current size of the buffer.
        indices = np.random.randint(0, self.size, size=batch_size)
        # Fancy indexing is extremely fast
        return self.buffer[indices]

    def __len__(self):
        return self.size
# --- END NEW ---

class NNEvaluator:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.max_batch_size = CONFIG["games_per_actor"]
        self.model.eval()
        self.use_amp_inference = (device.type == 'cuda' and torch.cuda.is_bf16_supported())

    def __call__(self, board_features_batch):
        # if board_features_batch.shape[0] == 512:
            # print("The current batch length is ", board_features_batch.shape[0]);
        current_batch_size = board_features_batch.shape[0]

        if current_batch_size < self.max_batch_size:
            # 1. Create the final, full-sized array directly
            padded_batch = np.zeros((self.max_batch_size, *board_features_batch.shape[1:]), dtype=board_features_batch.dtype)
            
            # 2. Copy the existing data into the new array
            padded_batch[:current_batch_size] = board_features_batch
            
            # 3. Overwrite the variable for the rest of the function
            board_features_batch = padded_batch

        tensor_batch = torch.from_numpy(board_features_batch)
        tensor_batch = self.moveToGpu(tensor_batch)
        tensor_batch = tensor_batch.to(torch.bfloat16)

        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp_inference):
            policy_logits, value = self.model(tensor_batch, output_policy_in_prob=True)
        

        policy_logits = policy_logits[:current_batch_size]
        value = value[:current_batch_size]

        policy = policy_logits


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


def actor_process(process_id, device_id, data_queue, stop_event, config):
    """
    Actor process now loads the model from the consolidated training state checkpoint.
    """
    os.environ['RAYON_NUM_THREADS'] = '10'
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[Actor {process_id} on GPU {device_id}] Starting.")
    print(f"[Actor {process_id}] Process ID (PID): {os.getpid()}")
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    net = AlphaZeroNet().to(device)
    if device.type == 'cuda':
        print(f"[Actor {process_id}] Compiling model for inference...")
        net = torch.compile(net, mode='max-autotune', fullgraph=True)

    mcts = MCTS(**config["mcts_params"])
    
    num_parallel_games = config["games_per_actor"]
    boards = [ChessBoard() for _ in range(num_parallel_games)]
    game_histories = [[] for _ in range(num_parallel_games)]
    total_games_played_by_actor = 0
    mcts_search_calls = 0

    last_model_mtime = 0
    nn_evaluator = None
    model_path = config["training_state_path"]

    while not stop_event.is_set():
        try:
            if os.path.exists(model_path):
                current_mtime = os.path.getmtime(model_path)
                if current_mtime > last_model_mtime:
                    # Load from the consolidated checkpoint
                    checkpoint = torch.load(model_path, map_location=device)
                    net.load_state_dict(checkpoint['model_state_dict'])
                    nn_evaluator = NNEvaluator(net, device)
                    last_model_mtime = current_mtime
            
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
            
            # quantized_policy = policy.astype(np.float16)
            game_histories[i].append([current_board, policy])

            move_uci = select_move(policy, current_board, config)
            assert move_uci is not None, f"No legal move found for board: {current_board.fen()}"
            
            new_board = current_board.make_move(move_uci)
            boards[i] = new_board
            
            if new_board.get_game_status() != GameStatus.Ongoing:
                total_games_played_by_actor += 1
                
                terminal_value = 0.0
                status = new_board.get_game_status()

                data_queue.put({'type': 'game_result', 'checkmate': status == GameStatus.Checkmate})
                if status == GameStatus.Checkmate:
                    terminal_value = 1.0
                
                # terminal_policy = np.zeros(POLICY_SIZE, dtype=np.float16)
                # game_histories[i].append([new_board, terminal_policy])

                current_value = terminal_value
                for board_state, pol in reversed(game_histories[i]):
                    data_queue.put([board_state.fen, board_state.move_count, pol, current_value])
                    current_value = -current_value
                
                boards[i] = ChessBoard()
                game_histories[i] = []

    print(f"[Actor {process_id}] Shutting down. Played {total_games_played_by_actor} games and called mcts.search {mcts_search_calls} times.")

def trainer_process(data_queue, stop_event, config):
    print("[Trainer] Starting.")
    writer = SummaryWriter('runs/alphazero_chess_experiment_lower_lr')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = False
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("[Trainer] TF32 support for CUDA is enabled.")
        if torch.cuda.is_bf16_supported():
            use_amp = True
            print("[Trainer] BFloat16 is supported. Using mixed-precision training (AMP).")
        else:
            print("[Trainer] BFloat16 not supported. Using standard FP32 training.")

    net = AlphaZeroNet().to(device)
    if device.type == 'cuda':
        print("[Trainer] Compiling model for training...")
        net = torch.compile(net, mode='max-autotune')

    # Recommendation: Use a lower learning rate
    optimizer = optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)

    training_state_path = config["training_state_path"]
    replay_buffer_path = config["replay_buffer_path"]
    temp_state_path = training_state_path + ".tmp"
    os.makedirs(config["checkpoint_dir"], exist_ok=True)

    step = 0
    replay_buffer = NumpyReplayBuffer(capacity=config["replay_buffer_size"])
    total_checkmates = 0
    total_draws = 0

    if config["resume_training"]:
        try:
            if os.path.exists(training_state_path):
                print(f"[Trainer] Resuming training from {training_state_path}")
                checkpoint = torch.load(training_state_path, map_location=device)
                net.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                step = checkpoint['step']
                print(f"[Trainer] Loaded model and optimizer state from step {step}.")

            if os.path.exists(replay_buffer_path):
                with open(replay_buffer_path, 'rb') as f:
                    replay_buffer = pickle.load(f)
                print(f"[Trainer] Loaded replay buffer with {len(replay_buffer)} experiences.")

        except Exception as e:
            print(f"[Trainer] Could not load checkpoint, starting from scratch. Error: {e}")
            step = 0
            replay_buffer = NumpyReplayBuffer(capacity=config["replay_buffer_size"])

    if step == 0:
        print("[Trainer] Starting new training run. Saving initial state.")
        torch.save({
            'step': step,
            'model_state_dict': net.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, temp_state_path)
        os.rename(temp_state_path, training_state_path)

    batch_size = config["training_batch_size"]
    min_batch_size = config["min_batch_size"]
    training_started = False
    
    # Counter for new samples to pace the trainer
    samples_collected_since_last_train = 0

    while not stop_event.is_set():
        new_samples = 0
        while True:
            try:
                sample = data_queue.get_nowait()
                if isinstance(sample, dict) and sample.get('type') == 'game_result':
                    if sample['checkmate']:
                        total_checkmates += 1
                    else:
                        total_draws += 1
                else:
                    replay_buffer.add(sample)
                    new_samples += 1
            except Empty:
                break
        
        # Check if the minimum buffer size has been reached to start training
        if not training_started:
            if len(replay_buffer) >= min_batch_size:
                print("[Trainer] Minimum buffer size reached. Starting training.")
                training_started = True
            else:
                # Wait for more data if not ready to train
                time.sleep(1)
                continue
        
        # --- MODIFIED TRAINING LOOP LOGIC ---
        samples_collected_since_last_train += new_samples

        # Only train if enough NEW samples have been collected for at least one batch
        if samples_collected_since_last_train >= batch_size:
            # Number of training updates is proportional to the new data
            num_updates = (samples_collected_since_last_train // batch_size) * 10

            for i in range(num_updates):
                # net.train()
                
                # Sample from the buffer for this training step
                samples = replay_buffer.sample(batch_size)
                fen_states, move_counts, policies, values = zip(*samples)

                state_array = ChessBoard.batch_to_feature_planes(list(fen_states), list(move_counts))
                policy_array = np.array(policies, dtype=np.float32)
                value_array = np.array(values, dtype=np.float32)

                state_batch = torch.from_numpy(state_array)
                policy_batch = torch.from_numpy(policy_array)
                value_batch = torch.from_numpy(value_array).view(-1, 1)

                if device.type == 'cuda':
                    state_batch, policy_batch, value_batch = (
                        state_batch.to(device, non_blocking=True),
                        policy_batch.to(device, non_blocking=True),
                        value_batch.to(device, non_blocking=True)
                    )
                else:
                    state_batch, policy_batch, value_batch = state_batch.to(device), policy_batch.to(device), value_batch.to(device)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    pred_policy_logits, pred_value = net(state_batch)
                    policy_loss = -torch.sum(policy_batch * pred_policy_logits) / batch_size
                    value_loss = nn.MSELoss()(pred_value, value_batch)
                    total_loss = policy_loss + value_loss

                total_loss.backward()
                optimizer.step()
                step += 1

                # Logging and saving logic (runs inside the update loop)
                if step > 0 and step % 1 == 0:
                    writer.add_scalar('Loss/Total', total_loss.item(), step)
                    writer.add_scalar('Loss/Policy', policy_loss.item(), step)
                    writer.add_scalar('Loss/Value', value_loss.item(), step)
                    writer.add_scalar('Buffer/Replay_Buffer_Size', len(replay_buffer), step)
                    writer.add_scalar('Buffer/Queue_Size', data_queue.qsize(), step)
                    writer.add_scalar('Game/Cumulative_Checkmates', total_checkmates, step)
                    writer.add_scalar('Game/Cumulative_Draws', total_draws, step)

                if step > 0 and step % config["model_save_interval"] == 0:
                    torch.save({
                        'step': step,
                        'model_state_dict': net.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                    }, temp_state_path)
                    os.rename(temp_state_path, training_state_path)

            # Reset the counter, keeping the remainder
            samples_collected_since_last_train %= batch_size
        else:
            # If not enough new data has been gathered, wait to prevent busy-looping
            time.sleep(0.01)
        
        # net.eval()

    # --- Final saving logic on shutdown ---
    print(f"\n[Trainer] Shutdown signal received. Saving final state at step {step}...")
    torch.save({
        'step': step,
        'model_state_dict': net.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, training_state_path)
    print(f"[Trainer] Saved training state to {training_state_path}")
    
    try:
        with open(replay_buffer_path, 'wb') as f:
            pickle.dump(replay_buffer, f)
        print(f"[Trainer] Saved replay buffer with {len(replay_buffer)} experiences to {replay_buffer_path}")
    except Exception as e:
        print(f"[Trainer] Error saving replay buffer: {e}")

    writer.close()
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

def profiled_actor_process(process_id, device_id, data_queue, stop_event, config):
    profiler = cProfile.Profile()
    profiler.enable()
    actor_process(process_id, device_id, data_queue, stop_event, config)
    profiler.disable()
    
    print(f"\n--- Actor {process_id} Profile (Top 30) ---")
    stats = pstats.Stats(profiler).sort_stats('cumulative')
    stats.print_stats(50)
    print(f"--- End Actor {process_id} Profile ---\n")

def profiled_trainer_process(data_queue, stop_event, config):
    profiler = cProfile.Profile()
    profiler.enable()
    trainer_process(data_queue, stop_event, config)
    profiler.disable()

    print(f"\n--- Trainer Profile (Top 30) ---")
    stats = pstats.Stats(profiler).sort_stats('cumulative')
    stats.print_stats(30)
    print(f"--- End Trainer Profile ---\n")


def run_parallel_training(duration_seconds, profile=False):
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

    data_queue = mp.Queue(maxsize=CONFIG["queue_max_size"])
    
    stop_event = mp.Event()
    
    all_processes = []
    
    trainer_target = profiled_trainer_process if profile else trainer_process
    actor_target = profiled_actor_process if profile else actor_process

    trainer = mp.Process(target=trainer_target, args=(data_queue, stop_event, CONFIG))
    trainer.start()
    all_processes.append(trainer)

    for i in range(CONFIG["num_actors"]):
        # Assign a GPU to each actor in a round-robin fashion
        device_id = i % num_gpus if num_gpus > 0 else "cpu"
        actor = mp.Process(target=actor_target, args=(i, device_id, data_queue, stop_event, CONFIG))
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

    for p in all_processes:
        p.join()
    
    print("[Manager] All processes have shut down.")
