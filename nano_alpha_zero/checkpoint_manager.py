import os
import json
import torch
import glob
import logging

def setup_default_logging():
    logging.basicConfig(level=logging.INFO, format='%(message)s')

setup_default_logging()
logger = logging.getLogger(__name__)

def save_checkpoint(checkpoint_dir, step, model_state, optimizer_state, metadata):
    """
    Saves a checkpoint consisting of model weights, optimizer state, and a metadata JSON.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    torch.save(model_state, model_path)
    logger.info(f"Saved model to {model_path}")
    
    # Save optimizer
    optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}.pt")
    torch.save(optimizer_state, optimizer_path)
    logger.info(f"Saved optimizer to {optimizer_path}")
    
    # Save metadata
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)
    logger.info(f"Saved metadata to {meta_path}")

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
