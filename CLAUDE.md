# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

nano-alpha-zero is an AlphaZero chess implementation using Python (PyTorch) + Rust (PyO3). The system trains a neural network to play chess through self-play using Monte Carlo Tree Search (MCTS), supporting both standard PUCT and the Gumbel AlphaZero variant.

## Commands

### Setup

```bash
# Create and activate virtual environment (uses uv)
uv venv
source .venv/bin/activate
uv sync
```

### Build Rust Extension

```bash
cd rust_mcts_core
maturin develop --release
cd ..
```

This must be run after any change to Rust files in `rust_mcts_core/src/`.

### Run Training

```bash
# Quick way (compiles Rust + starts training):
./runs/train.sh

# Manual with custom args:
python -m nano_alpha_zero.training_manager \
    --duration 3600 \
    --num-actors 2 \
    --num-filters 256 \
    --num-res-blocks 10 \
    --batch-size 1024 \
    --min-batch-size 100000 \
    --run my_experiment

# Resume a run (auto-detects latest checkpoint):
python -m nano_alpha_zero.training_manager --run my_experiment --duration 3600
```

### Play Against a Trained Model

```bash
python -m nano_alpha_zero.play
```

## Architecture

### Multi-Process Design

Training runs 4 parallel processes communicating via `multiprocessing.Queue`:

```
Actors (N procs, CPU)  ──req──→  Inference Server (GPU)
                       ←─resp──
       │ data_queue
       ↓
Trainer (GPU) ──model_update_queue──→ Inference Server
       │ log_queue
       ↓
Logger
```

- **Actors** (`actor_process`): Run N parallel chess games per process. Each game step calls MCTS (Rust), which sends batched inference requests to the inference server. Completed games emit `(FEN, policy, value)` samples.
- **Inference Server** (`inference_server_process`): Batches actor requests, pads to fixed size (for CUDA graph compatibility), runs the neural network in bfloat16, returns results.
- **Trainer** (`trainer_process`): Fills a replay buffer from `data_queue`, samples batches with recency weighting, trains the network, pushes updated weights to the inference server.
- **Logger** (`logger_process`): Aggregates stats (game outcomes, lengths) and logs to WandB or CLI.

### Rust ↔ Python Interface

The Rust crate (`rust_mcts_core`) exposes PyO3 bindings:
- `PyChessBoard` — board state, legal moves, feature planes (19×8×8), game status
- `mcts_batch_search` / `gumbel_mcts_batch_search` — parallel MCTS over a batch of boards

The actor communicates with the inference server through a **callback** passed into the Rust MCTS function. Rust calls this Python callback to request neural network evaluations.

### Neural Network (`neural_network.py`)

- **Input:** `(batch, 19, 8, 8)` — 12 piece planes + repetition + side-to-move + 4 castling planes
- **Body:** 1 conv layer → N residual blocks (default 10), with batch norm + ReLU
- **Policy head:** 4672 log-probabilities (64 source squares × 73 move types per AlphaZero encoding)
- **Value head:** scalar in `[-1, 1]` via tanh

### Move Encoding (`move_encoding.rs`)

Policy index space is 64 × 73 = 4672:
- 56 sliding move targets (8 dirs × 7 distances)
- 8 knight moves
- 9 pawn promotions (3 directions × 3 underpromotion piece types; queen promotion implicit in sliding)

### MCTS Variants (`mcts.rs`)

**Standard PUCT:**
```
UCB = Q(s,a) + c_puct * P(a|s) * sqrt(N(s)) / (1 + N(s,a))
```

**Gumbel AlphaZero** (follows mctx `gumbel_muzero_policy`):
- Root: sequential halving over the top-m actions (`--max-considered`, default 16); at each simulation only actions with the scheduled visit count are eligible, scored by `g_a + log π(a) + σ(q̂_a)`.
- Interior: deterministic `argmax π'(a) − N(a)/(1 + ΣN)`, with `π' = softmax(log π + σ(q̂))`.
- `σ(q̂) = (c_visit + max_b N(b)) · c_scale · q̂`. Here q̂ is the completed Q (the mixed value for unvisited actions), min-max rescaled to [0, 1]. Defaults are `c_visit=50`, `c_scale=0.1`.
- Training target: `softmax(log π + σ(q̂))`, without the Gumbel noise. The move played is the sequential-halving winner (`MCTS.search_with_actions`).

Enabled by default (`--use-gumbel`).

### Tactics sanity check

```bash
python -m nano_alpha_zero.tactics_check --oracle                          # search only: must pass 13/13 at 2000 sims
python -m nano_alpha_zero.tactics_check --checkpoint checkpoints/<run>/model_XXXXXX.pt
```
Run this after any MCTS change and before long training runs.

### Value Targets

- **Checkmate:** ±1.0 from winner's perspective, sign flipped each half-move
- **Draw:** `tanh(material_advantage / 10.0)` clamped to `[-0.5, 0.5]`

### Checkpointing (`checkpoint_manager.py`)

Saves to `checkpoints/{run_name}/`. Keeps 5 most recent model/optimizer checkpoints and 1 most recent replay buffer. Checkpoint files: `model_XXXXXX.pt`, `optim_XXXXXX.pt`, `meta_XXXXXX.json`, `replay_XXXXXX.pkl`.

## Key Training Arguments

| Flag | Default | Description |
|------|---------|-------------|
| `--run` | auto | Experiment name (used for checkpoint dir) |
| `--duration` | 3600 | Training duration in seconds |
| `--num-actors` | 1 | Parallel self-play processes |
| `--games-per-actor` | 512 | Parallel games per actor |
| `--mcts-simulations` | 50 | MCTS iterations per move |
| `--num-filters` | 256 | Conv filters in residual blocks |
| `--num-res-blocks` | 10 | Residual block count |
| `--batch-size` | 256 | Training batch size |
| `--min-batch-size` | 10000 | Buffer threshold before training starts |
| `--replay-buffer-size` | 200000 | Max replay buffer capacity |
| `--use-gumbel` | True | Use Gumbel MCTS |
| `--save-every` | 500 | Steps between checkpoints |
| `--no-wandb` | False | Disable WandB logging |

## Known Issues (from `plan.md`)

- **3-fold repetition not detected** — games can loop without terminating; the 200-move hard cutoff is the only guard. This causes excessive draws early in training.
- Terminal nodes are re-evaluated during MCTS selection (minor efficiency issue).
