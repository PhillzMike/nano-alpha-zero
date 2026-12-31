# nano-alpha-zero

![CI](https://github.com/PhillzMike/nano-alpha-zero/actions/workflows/ci.yml/badge.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A from-scratch **AlphaZero** chess engine in **Rust**, **PyTorch**, and **TensorRT**.

A single **3.80M-parameter** (`15.2 MB` PyTorch / `5.4 MB` TensorRT INT8) SE-ResNet trained purely through self-play reaches **~3050 Elo** against Stockfish 19 (`UCI_Elo 3100`, equal `30s+0.5s` clock) and defeated Chess.com's **Maximum (3200)** bot by checkmate (`1-0`, `80. Qg1#`, `1 Brilliant · 8 Great · 32 Best`).

---

## Benchmarks & Featured Games

| Opponent | Config | Result | Notes |
| --- | --- | --- | --- |
| Stockfish 19 `UCI_Elo 2000` | 128 sims | **54.0 / 80** (`67.5%`) | Fixed-node eval |
| Stockfish 19 `UCI_Elo 2600` | 2,048 sims | **49.0 / 100** (`49.0%`) | ~2593 perf |
| Stockfish 19 `UCI_Elo 3100` | Full UCI, `30s+0.5s` equal clock | **8.5 / 20** (`+2 =13 -5`, `42.5%`) | ~3047 perf (95% CI `2952–3135`), avg `148.6k nps` |
| Chess.com Super Grandmaster (`Komodo24`, 2900) | Full UCI, `5s/move` | **Win `1-0`** (Checkmate `61. Qf7#`) | [Game](https://www.chess.com/game/computer/3476662932) |
| Chess.com Maximum (`Komodo25`, 3200) | Full UCI, `5s/move` | **Win `1-0`** (Checkmate `80. Qg1#`) | `1 Brilliant · 8 Great · 32 Best` · [Game](https://www.chess.com/game/computer/3495792114) |

*Measured on an RTX 4090 + Intel i7-13700K.*

---

## Architecture & Optimizations

### Neural Network & Training
- **Backbone:** `10×128` Squeeze-and-Excitation ResNet (`3,795,145` parameters, `15.2 MB` checkpoint).
- **Encoding:** 20 input planes; `73×8×8` (`4,672`) AlphaZero policy head + scalar value head.
- **Training:** Pure self-play (no human games, no tablebases) for `1.71M` steps using **Gumbel AlphaZero**, playout-cap randomization, WSD learning-rate schedule, and **INT8 quantization-aware training (QAT)**.

### GPU Inference (`nano_alpha_zero/trt_backend.py`, `play_evaluator.py`)
- Exports to a cached **TensorRT INT8 `.plan`** (`5.4 MB`, ~`0.4–1.2s` startup after initial build).
- Replays inference via **CUDA Graphs** for minimal launch overhead.
- Automatically falls back to **PyTorch BF16 CUDA Graph** or **CPU** if TensorRT is unavailable.

### Rust MCTS & UCI Engine (`rust_mcts_core/src/uci_search.rs`)
- **Lc0-style compact arena:** Splits nodes into **40-byte `UciNode`**, **8-byte `UciEdge`** (`f16` prior + packed `u16` move), and lazily materialized out-of-line `NodeState` (~`432 B/sim`, ~16× more simulations per GB; default `max_nodes = 2_000_000` visited nodes in ~`864 MB`).
- **Double-buffered virtual-loss batching:** Overlaps Rust CPU leaf selection for batch `N+1` with asynchronous GPU evaluation of batch `N` (`batch=32`, `max_batch=64`).
- **Caching & deduplication:** 262k-entry 2-way associative `EvalCache` plus intra-batch transposition deduplication (`100k–200k+ nps` in middlegames, `300k+ nps` near mate).
- **Subtree reuse & mid-search GC:** Immediate BFS compaction drops dead branches on every move advance, keeping hot nodes contiguous in memory (`~3–10 ms` per move pair). When long searches fill the arena, `try_gc_arena()` drains in-flight GPU batches and prunes cold `depth >= 2` nodes via a visit-count histogram without stalling.
- **Search modes:** Dynamic **PUCT + FPU** (default, with `PolicyTemperature = 1.35`) and anytime **Gumbel** completed-Q selection, selectable live via UCI `setoption`.

---

## Quickstart

### Requirements
- Python `3.10+`
- Rust toolchain (`stable`)
- [`uv`](https://docs.astral.sh/uv/) (recommended)
- NVIDIA GPU + CUDA (TensorRT optional for INT8 `.plan` speed; falls back to PyTorch/CPU)

### 1. Install & Build the Rust Core

```bash
git clone https://github.com/PhillzMike/nano-alpha-zero.git
cd nano-alpha-zero

uv sync
source .venv/bin/activate

cd rust_mcts_core
maturin develop --release
cd ..
```

*(Optional TensorRT support: `uv pip install tensorrt onnx`.)*

### 2. Pretrained Checkpoint

Checkpoints are not committed to git. Download `model_1709531.pt` (`15.2 MB`) from the repository's **GitHub Releases** page and place it at:

```text
checkpoints/d128-se-int8-pcap-wsd-snapshots/model_1709531.pt
```

Or pass any checkpoint explicitly via `--checkpoint /path/to/model.pt`.

### 3. Play via UCI (En Croissant, Arena, Nibbler, cutechess-cli)

Point your chess GUI to the executable launcher:

```bash
./scripts/nano-alpha-zero-uci
```

Useful flags:

```bash
# Pre-build and cache the TensorRT INT8 .plan once
./scripts/nano-alpha-zero-uci --build-plan-only

# Customize backend, search mode, or tree size
./scripts/nano-alpha-zero-uci \
  --checkpoint checkpoints/d128-se-int8-pcap-wsd-snapshots/model_1709531.pt \
  --backend auto \
  --search-mode puct \
  --max-nodes 2000000
```

### 4. Play in Your Browser

```bash
python -m nano_alpha_zero.web_play \
  --checkpoint checkpoints/d128-se-int8-pcap-wsd-snapshots/model_1709531.pt
# Open http://localhost:8000
```

### 5. Train from Scratch & Run Tests

```bash
# Self-play training loop (see runs/train.sh for flags)
./runs/train.sh

# Run Rust unit + move-encoding integration tests
cd rust_mcts_core && cargo test
```

---

## Project Layout

```text
nano-alpha-zero/
├── nano_alpha_zero/
│   ├── uci.py               # Persistent UCI engine, time management, CLI
│   ├── neural_network.py    # SE-ResNet (and transformer) architectures
│   ├── quantization.py      # INT8/FP8 QAT helpers
│   ├── trt_backend.py       # TensorRT INT8/FP16 export & .plan cache
│   ├── play_evaluator.py    # CUDA Graph / TRT / CPU batched evaluator
│   ├── training_manager.py  # Self-play training loop & replay buffer
│   ├── web_play.py          # Lightweight local browser UI
│   ├── tactics_check.py     # Tactical puzzle sanity checks
│   └── checkpoint_manager.py
├── rust_mcts_core/
│   ├── src/
│   │   ├── uci_search.rs    # Compact arena, double-buffered PUCT/Gumbel, GC
│   │   ├── mcts.rs          # Self-play Gumbel MCTS & EvalCache
│   │   ├── chess_board.rs   # Board/bitboard feature encoding
│   │   └── move_encoding.rs # 73-plane AlphaZero move mapping
│   └── tests/
│       └── move_encoding_tests.rs
├── scripts/
│   └── nano-alpha-zero-uci  # UCI launcher wrapper
└── runs/                    # Training, play, and benchmark scripts
```

## License

[MIT](LICENSE)
