# Nano-Alpha-Zero Training Optimization Plan

A step-by-step plan to fix bugs, implement Gumbel MCTS, mitigate the early-training draw problem, and increase throughput.

---

## Phase 1: Bug Fixes & Correctness Issues

These should be fixed first, as they directly affect training quality.

---

### [x] Bug 1: Policy Loss Uses Log-Softmax Targets Against Log-Softmax Predictions

**Files**: [neural_network.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/neural_network.py#L74), [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L391)

**The bug**: The network's `forward()` returns `log_softmax` by default (line 74). The training loop computes:
```python
policy_loss = -torch.sum(policy_batch * pred_policy_logits) / batch_size
```
This is the cross-entropy formula `H(p, q) = -Σ p * log(q)`, which is **correct only if `policy_batch` contains probabilities and `pred_policy_logits` contains log-probabilities**. However, `policy_batch` comes from MCTS visit-count ratios (already probabilities ✓), and `pred_policy_logits` is `log_softmax` output ✓ — so **this is actually correct**.

**BUT**: There's a subtle issue. The variable is named `pred_policy_logits`, but it's actually log-probabilities. This isn't a functional bug, but causes confusion. More importantly, there's no gradient clipping, and the loss is a raw sum divided by batch size rather than using `F.cross_entropy` or `F.kl_div` which have better numerical stability.

**Fix**: Use `F.kl_div` with `log_target=False` for better numerical stability:
```python
# Replace:
policy_loss = -torch.sum(policy_batch * pred_policy_logits) / batch_size
# With:
policy_loss = F.kl_div(pred_policy_logits, policy_batch, reduction='batchmean')
```

> [!NOTE]
> `F.kl_div(log_input, target)` computes `Σ target * (log(target) - log_input)`, which differs from cross-entropy by an entropy constant. Since the entropy of the target is constant w.r.t. model parameters, the gradients are identical.

---

### [x] Bug 2: `games_per_sec` Metric is Meaningless

**File**: [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L404)

```python
games_per_sec = samples_collected_since_last_train / dt if dt > 0 else 0
```

`dt` is the time for **one training step** (not the time to collect samples), and `samples_collected_since_last_train` is the total samples since the last training batch, which doesn't change between individual steps in the `num_updates` loop. This means the metric reports wildly incorrect values. `dt` resets each iteration of the inner loop (line 399–401), but `samples_collected_since_last_train` stays constant until line 429.

**Fix**: Track `samples_per_second` properly in the logging process by measuring time between game completions, or simply remove this metric and track `throughput/samples_per_second` based on buffer growth.

---

### [x] Bug 3: `total_training_time` Accumulates Wrong Intervals

**File**: [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L399-L401)

```python
dt = time.time() - t0
total_training_time += dt
t0 = time.time()
```

`t0` is set at line 352 (top of while loop), which includes queue-draining time. This means the first `dt` in each batch of `num_updates` includes the time spent draining the data queue, not just training. Additionally, `total_training_time` isn't loaded from checkpoints (line 349 resets it to 0 and it's never restored from metadata).

**Fix**: Set `t0 = time.time()` right before the `for i in range(num_updates)` loop, and load `total_training_time` from checkpoint metadata on resume.

---

### [x] Bug 4: No Repetition Detection

**File**: [chess_board.rs](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/rust_mcts_core/src/chess_board.rs#L134-L149)

The `get_game_status()` function only checks for 200-move limit, insufficient material, stalemate, and checkmate. There is **no threefold repetition detection** and **no 50-move rule**. This means games can loop indefinitely (up to 200 moves) in repetitive positions, which is a massive source of draws and wasted compute.

**Fix**: Track position history via a hash set. Add the 50-move rule using a half-move clock. This is critical for both correctness and the draw problem.

> [!IMPORTANT]
> This is arguably the single biggest contributor to the "too many draws" problem. Without repetition detection, the MCTS has no reason to avoid repeating positions, and untrained models will frequently enter back-and-forth loops that burn through all 200 moves.

---

### Bug 5: MCTS Doesn't Handle Terminal Nodes During Selection

**File**: [mcts.rs](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/rust_mcts_core/src/mcts.rs#L179-L188)

During `selection()`, the code follows the best child path until it finds a node without children. But if a terminal node's children were expanded (empty vec due to no legal moves in checkmate), it hits `children.is_empty()` and breaks. This is technically handled, but it means terminal nodes get repeatedly selected and evaluated in `batch_process`, adding overhead. Terminal leaf nodes should be cached or flagged.

---

## [x] Phase 2: Gumbel AlphaZero (Gumbel MuZero without Dynamics)

**Reference**: [Policy improvement by planning with Gumbel (Danihelka et al., 2022)](https://arxiv.org/abs/2104.06303)

Gumbel MCTS is specifically designed to improve sample efficiency early in training, which directly addresses the "model doesn't learn initially" problem.

---

### Step 2.1: Understand the Core Idea

Standard MCTS uses PUCT for action selection, which can be poor when the policy is initially uniform/random. Gumbel MCTS uses:

1. **Gumbel-Top-k trick** at the root: Sample Gumbel noise, add to log-prior for each action, select top-k actions to expand
2. **Sequential halving** to allocate simulations: Progressively narrow down the top-k to the best action using half the remaining budget at each round
3. **Improved policy target**: Instead of visit counts, use the **completed Q-values** to construct a better target policy via `σ(log π + Q̂)`

Key benefits:
- Works with far fewer simulations (8–16 vs 50–800)
- Produces better policy targets from the start
- Monotonic policy improvement guarantee

---

### Step 2.2: Implement Gumbel MCTS in Rust

#### [MODIFY] [mcts.rs](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/rust_mcts_core/src/mcts.rs)

Replace or add alongside the existing MCTS with `GumbelMCTS`:

```
struct GumbelMCTS {
    c_visit: f32,      // Controls exploration (default: 50.0)
    c_scale: f32,      // Controls Q-value scaling (default: 1.0)
    max_num_considered_actions: usize,  // k for top-k (default: 16)
}
```

**Root action selection** (replacing Dirichlet noise + PUCT):
1. Compute log-prior `log π(a)` for each legal action from the NN
2. Sample Gumbel noise `g(a) ~ Gumbel(0,1)` for each action
3. Compute scores: `g(a) + log π(a)` 
4. Select top-k actions by these scores (this is the Gumbel-Top-k trick)
5. Use **sequential halving** to allocate simulations among these k actions:
   - Round 1: Allocate `n/2` sims equally among k actions → keep top k/2
   - Round 2: Allocate `n/4` sims equally among k/2 → keep top k/4
   - Continue until 1 action remains

**Interior node selection** (replacing PUCT):
Use the "completed Q-values" formula from the paper:
```
score(a) = Q_completed(a) + c(N_parent) * π(a)
where c(n) = c_visit * log((n + c_scale + 1) / c_scale)
```

**Policy target** (replacing visit-count ratios):
Instead of `π_improved(a) = N(a) / Σ N(b)`, compute:
```
π_improved(a) = softmax(log π(a) + σ * Q_completed(a))
where σ = c(N_root)
```

---

### Step 2.3: Wire Up the Python Side

#### [MODIFY] [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py)

- Add `gumbel_mcts` config options: `c_visit`, `c_scale`, `max_considered_actions`, `num_sampled_actions`
- Replace `MCTS(**config["mcts_params"])` with `GumbelMCTS(**config["gumbel_mcts_params"])`
- Remove the temperature-based move selection (`select_move_by_sampling`), since Gumbel MCTS's policy target already handles exploration
- The Gumbel MCTS returns improved policies directly — use them as both training targets and for move selection

---

### Step 2.4: Reduce Simulations Count

With Gumbel MCTS, you can safely reduce `mcts_simulations` from 50 to **16 or even 8**, giving a ~3-6x throughput boost per game step while maintaining or improving policy quality.

---

## Phase 3: Draw Mitigation & Reward Shaping

---

### [x] Step 3.1: Reduce Max Game Length

**File**: [chess_board.rs](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/rust_mcts_core/src/chess_board.rs#L13)

```rust
const MAX_MOVES: u16 = 200;
```

200 half-moves is 100 full moves, which is extremely long. Early in training when the model is random, most games will hit this limit. Reduce to **100 half-moves (50 full moves)** initially. This can be gradually increased as the model improves.

> [!TIP]
> A curriculum approach works well here: start at `MAX_MOVES=80`, increase to 120 after 20k steps, then 200 after 50k steps.

---

### [x] Step 3.2: Add Draw Penalty (Negative Reward for Draws)
    
**File**: [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L267-L277)
    
Currently, draws return `terminal_value = 0.0`. For the early training phase, a small negative draw penalty encourages the model to play for decisive games:

```python
if status == GameStatus.Checkmate:
    terminal_value = 1.0
else:
    terminal_value = -0.05  # Small penalty for draws, was 0.0
```

This should be a configurable parameter (e.g., `--draw-penalty 0.05`) that can be annealed to 0 as training progresses.

> [!WARNING]
> Be cautious with draw penalty magnitude. Too large (e.g., -0.5) will cause the model to play recklessly. -0.02 to -0.1 is the sweet spot.

---

### Step 3.3: Add 50-Move Rule and Repetition Detection

**File**: [chess_board.rs](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/rust_mcts_core/src/chess_board.rs)

Add a `halfmove_clock: u16` field to `PyChessBoard` and track position hashes:

```rust
pub struct PyChessBoard {
    pub board: Board,
    pub move_count: u16,
    pub halfmove_clock: u16,       // NEW: resets on pawn move or capture
    pub position_history: Vec<u64>, // NEW: hash of each position
}
```

Update `get_game_status()`:
```rust
pub fn get_game_status(&self) -> GameStatus {
    if self.halfmove_clock >= 100 { return GameStatus::DrawByRule; }  // 50-move rule
    if self.is_threefold_repetition() { return GameStatus::DrawByRule; }
    // ... existing checks
}
```

> [!IMPORTANT]
> The `position_history` must be cloned when creating child nodes in MCTS expansion. This adds memory overhead but is essential for correctness. Consider using a compact hash (Zobrist) which the `chess` crate already provides via `board.get_hash()`.

---

### Step 3.4: Randomize Opening Positions (Optional)

To increase game diversity and reduce draws from symmetric play:

- Play the first N moves (e.g., 4–8 half-moves) from a pre-built opening book or random legal moves
- This breaks the symmetry that causes early-training models to repeatedly play the same openings

---

## Phase 4: Training Loop Improvements

---

### [x] Step 4.1: Fix the Training Ratio

**File**: [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L373)

```python
num_updates = (samples_collected_since_last_train // batch_size) * 10
```

This multiplier of **10x** is extremely aggressive. If 512 new samples come in (2 games worth), this means `(512 // 256) * 10 = 20` gradient updates from the same replay buffer. This leads to:
- Overfitting to replay buffer contents
- Wasted compute on redundant gradient steps
- Staleness — the model trains on old data too many times

**Fix**: Remove the 10x multiplier, or reduce to 1–2x:
```python
num_updates = max(1, samples_collected_since_last_train // batch_size)
```

Alternatively, use a **target training ratio** (e.g., 1 gradient step per N new samples):
```python
target_ratio = config.get("train_ratio", 1.0)  # 1 update per batch_size samples
num_updates = int(samples_collected_since_last_train * target_ratio / batch_size)
```

---

### [x] Step 4.2: Add Learning Rate Warmup + Cosine Decay

**File**: [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L306)

The current constant LR of `2e-4` is fine for steady-state but not optimal for early training:

```python
from torch.optim.lr_scheduler import OneCycleLR

scheduler = OneCycleLR(
    optimizer, 
    max_lr=config.get("lr", 2e-4),
    total_steps=config.get("total_train_steps", 100000),
    pct_start=0.05,  # 5% warmup
)
```

Or simpler linear warmup:
```python
warmup_steps = config.get("warmup_steps", 1000)
if step < warmup_steps:
    for pg in optimizer.param_groups:
        pg['lr'] = config['lr'] * step / warmup_steps
```

---

### [x] Step 4.3: Add Gradient Clipping

**File**: [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L395-L396)

```python
total_loss.backward()
torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)  # ADD THIS
optimizer.step()
```

This prevents training instability from large gradients, especially early in training when the policy head produces near-uniform outputs.

---

### [x] Step 4.4: Use Prioritized Replay or Freshness Weighting

The current replay buffer samples uniformly. Early in training, this causes two problems:
1. Old (low-quality) data drowns out newer (higher-quality) data
2. No preference for decisive games over draws

**Simple fix**: Weight samples by recency:
```python
# In NumpyReplayBuffer.sample():
weights = np.exp(-age_of_sample / decay_constant)
indices = np.random.choice(self.size, size=batch_size, p=weights/weights.sum())
```

Or: Use a smaller replay buffer early in training (e.g., `replay_buffer_size=10000`) and increase it later.

---

## Phase 5: Throughput & Performance

---

### Step 5.1: Reduce NN Evaluation Overhead

**File**: [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L117-L150)

The `NNEvaluator.__call__` does unnecessary work:
1. Creates a padded numpy array by copying (line 122–128) — wasteful
2. Converts to `float32` via numpy → torch → bfloat16 → forward → bfloat16 → float32 → numpy
3. Uses `non_blocking=True` on CPU transfer but then immediately calls `.to(torch.float32, non_blocking=False)` which synchronizes anyway

**Fix**: 
- Use `torch.nn.functional.pad` on the GPU side instead of numpy padding
- Keep computation in bfloat16 until the final return
- Use CUDA graphs for the inference path (fixed batch size makes this easy)

---

### Step 5.2: Batch FEN Conversion on Trainer Side

**File**: [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L379)

```python
state_array = ChessBoard.batch_to_feature_planes(list(fen_states), list(move_counts))
```

This re-parses FEN strings into boards on every training step, which is redundant work. Instead:

**Option A**: Store pre-computed feature tensors in the replay buffer (trades memory for compute)
**Option B**: Parallelize the batch conversion with Rayon in Rust (currently it's single-threaded, see `chess_board.rs` line 174: `// Changed from .par_iter()`)

> [!NOTE]
> The Rayon parallelization was explicitly removed (comments say "Changed from .par_iter()"). This should be restored, since FEN parsing + feature plane generation is CPU-bound and embarrassingly parallel.

---

### Step 5.3: Pin Memory for Training Tensors

**File**: [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L383-L385)

```python
state_batch = torch.from_numpy(state_array).to(device, non_blocking=True)
```

Without pinning memory first, `non_blocking=True` doesn't actually provide async transfer. Fix:

```python
state_batch = torch.from_numpy(state_array).pin_memory().to(device, non_blocking=True)
```

---

### [x] Step 5.4: Use TorchScript or CUDA Graphs for Inference

Since the actor uses a fixed batch size (`games_per_actor`), CUDA graphs can eliminate kernel launch overhead:

```python
# After warmup, capture CUDA graph
if device.type == 'cuda':
    static_input = torch.zeros(max_batch_size, NUM_INPUT_PLANES, 8, 8, device=device, dtype=torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_policy, static_value = model(static_input)
    # Then in __call__:
    static_input.copy_(real_input)
    graph.replay()
    return static_policy.clone(), static_value.clone()
```

---

## [x] Phase 6: Logging & Observability

---

### Step 6.1: Track Draw Rate Over Time

**File**: [training_manager.py](file:///home/timi/deeplearning/tutorial/rLearning/nano-alpha-zero/nano_alpha_zero/training_manager.py#L161-L199)

Add a rolling window draw rate to the logger:
```python
# In logging_process:
recent_results = deque(maxlen=100)
# On each game_result:
recent_results.append(1 if msg.get('checkmate') else 0)
log_dict["game/checkmate_rate_100"] = sum(recent_results) / len(recent_results)
```

This gives instant visibility into whether the draw problem is being addressed.

---

### Step 6.2: Log Value Head Statistics

Track the mean and standard deviation of value predictions during training. If the value head is stuck near 0.0 (which happens when all games are draws), that's a clear signal the model isn't learning:

```python
log_dict["value/mean_pred"] = pred_value.mean().item()
log_dict["value/std_pred"]  = pred_value.std().item()
log_dict["value/mean_target"] = value_batch.mean().item()
```

---

### Step 6.3: Log Policy Entropy

Track the entropy of the policy predictions. Early in training it should be high (uniform), and it should decrease as the model learns. If it stays high, the model isn't learning from the policy targets:

```python
policy_probs = torch.exp(pred_policy_logits)
entropy = -(policy_probs * pred_policy_logits).sum(dim=1).mean()
log_dict["policy/entropy"] = entropy.item()
```

---

## Implementation Order (Recommended)

| Priority | Phase | Impact | Effort |
|----------|-------|--------|--------|
| 🔴 P0 | [x] Bug 4: Repetition detection | Fixes root cause of draws | Medium |
| 🔴 P0 | [x] Step 3.1: Reduce max game length | Immediate draw reduction | Trivial |
| 🔴 P0 | [x] Step 4.1: Fix 10x training ratio | Correct training dynamics | Trivial |
| 🟡 P1 | [x] Phase 2: Gumbel MCTS | Better early learning | High |
| 🟡 P1 | [x] Step 3.2: Draw penalty | Incentivize decisive play | Trivial |
| 🟡 P1 | [x] Step 4.3: Gradient clipping | Training stability | Trivial |
| 🟢 P2 | [x] Step 4.2: LR warmup | Training quality | Low |
| 🟢 P2 | [x] Phase 6: Better logging | Observability | Low |
| 🔵 P3 | [x] Step 5.4: CUDA graphs for actor inference | Actor throughput | Medium |
| 🔵 P3 | [x] Step 4.4: Replay weighting | Sample efficiency | Medium |
| 🔵 P3 | [x] Step 3.4: Opening randomization | Game diversity | Low |
| ⚪ P4 | Step 5.1, 5.2, 5.3: Training-side optimizations | Not bottleneck | Low |

---

## Verification Plan

### Automated Tests
- Run existing Rust tests: `cd rust_mcts_core && cargo test`
- Write a new Python test that verifies threefold repetition detection
- Write a test that verifies Gumbel MCTS produces valid improved policies
- Benchmark MCTS throughput before/after: `python -m nano_alpha_zero.training_manager --profile --duration 60`

### Manual Verification
- Run short training (5 minutes) before changes, log checkmate_rate
- Run same training after Phase 1+3 changes, compare checkmate_rate
- Verify wandb logs show new metrics (value/mean_pred, policy/entropy, game/checkmate_rate_100)
- Verify Gumbel MCTS with 16 sims produces comparable or better policies than PUCT with 50 sims
