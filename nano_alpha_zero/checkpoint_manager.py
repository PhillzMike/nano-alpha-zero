import os
import json
import torch
import glob
import logging

def setup_default_logging():
    logging.basicConfig(level=logging.INFO, format='%(message)s')

setup_default_logging()
logger = logging.getLogger(__name__)

MILESTONE_INTERVAL = 20_000  # keep every checkpoint whose step is a multiple of this (for strength-over-time evals)

def cleanup_old_files(checkpoint_dir, max_keep=5, max_replay_keep=1):
    """
    Prunes old checkpoints keeping only the `max_keep` most recent ones,
    plus any milestone checkpoint whose step is divisible by MILESTONE_INTERVAL
    (so older versions of the agent are preserved for self-play evaluation).
    Replay buffers: keeps only the `max_replay_keep` most recent.
    """
    if not os.path.exists(checkpoint_dir):
        return

    # 1. Prune Models, Optimizers, Metadata
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "model_*.pt"))
    if checkpoint_files:
        steps = []
        for f in checkpoint_files:
            try:
                step = int(os.path.basename(f).split('_')[1].split('.')[0])
                steps.append(step)
            except (ValueError, IndexError):
                pass

        steps.sort(reverse=True)
        steps_to_remove = [
            s for s in steps[max_keep:]
            if s % MILESTONE_INTERVAL != 0
        ]

        for step in steps_to_remove:
            for prefix, ext in [("model", "pt"), ("optim", "pt"), ("meta", "json")]:
                filepath = os.path.join(checkpoint_dir, f"{prefix}_{step:06d}.{ext}")
                try:
                    if os.path.exists(filepath):
                        os.remove(filepath)
                except OSError as e:
                    logger.warning(f"Failed to remove old checkpoint file {filepath}: {e}")

    # 2. Prune Replay Buffers
    replay_files = glob.glob(os.path.join(checkpoint_dir, "replay_*.pkl"))
    if replay_files:
        steps = []
        for f in replay_files:
            try:
                step = int(os.path.basename(f).split('_')[1].split('.')[0])
                steps.append(step)
            except (ValueError, IndexError):
                pass
        
        steps.sort(reverse=True)
        steps_to_remove = steps[max_replay_keep:]
        
        for step in steps_to_remove:
            filepath = os.path.join(checkpoint_dir, f"replay_{step:06d}.pkl")
            try:
                if os.path.exists(filepath):
                    os.remove(filepath)
            except OSError as e:
                logger.warning(f"Failed to remove old replay buffer {filepath}: {e}")

def save_checkpoint(checkpoint_dir, step, model_state, optimizer_state, metadata):
    """
    Saves a checkpoint consisting of model weights, optimizer state, and a metadata JSON.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    torch.save(model_state, model_path)
    # logger.info(f"Saved model to {model_path}")
    
    # Save optimizer
    optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}.pt")
    torch.save(optimizer_state, optimizer_path)
    # logger.info(f"Saved optimizer to {optimizer_path}")
    
    # Save metadata
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)
    # logger.info(f"Saved metadata to {meta_path}")
    
    cleanup_old_files(checkpoint_dir, max_keep=5)

def find_latest_step(checkpoint_dir):
    """
    Looks into checkpoint_dir and finds the largest step from model_XXXXXX.pt files.
    """
    if not os.path.exists(checkpoint_dir):
        return None
    
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "model_*.pt"))
    if not checkpoint_files:
        return None
    
    try:
        steps = [int(os.path.basename(f).split('_')[1].split('.')[0]) for f in checkpoint_files]
        return max(steps)
    except (ValueError, IndexError):
        return None

def load_checkpoint(checkpoint_dir, step, device):
    """
    Loads model, optimizer and metadata for a given step.
    """
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}.pt")
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(f"Checkpoint for step {step} not found at {checkpoint_dir}")
    
    model_state = torch.load(model_path, map_location=device)
    optimizer_state = torch.load(optimizer_path, map_location=device) if os.path.exists(optimizer_path) else None
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
        
    return model_state, optimizer_state, metadata
