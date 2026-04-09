#!/usr/bin/env python3
"""
Throughput sweep: num_actors × games_per_actor.

Measures moves/s for each combination across multiple trials and prints a
ranked leaderboard with mean ± std.

CUDA graph warmup: torch.compile(max-autotune) compiles on first call for each
unique batch shape and caches to disk (~/.cache/torch/inductor/). The script
runs a warmup pass for each games_per_actor value (using max actors to cover
the full shape range) before taking measurements.

Usage:
    python runs/benchmark_sweep.py
    python runs/benchmark_sweep.py --filters 256 --blocks 10  # larger model
"""

import argparse
import os
import re
import subprocess
import sys
import time

# ── Sweep configuration ───────────────────────────────────────────────────────
# Wide initial sweep defaults
ACTORS_LIST     = [8, 16]
GAMES_LIST      = [1024, 2048]

# Narrow follow-up sweep defaults (based on initial sweep results)
NARROW_ACTORS_LIST = [6, 7, 8, 9, 10, 12]
NARROW_GAMES_LIST  = [1024, 2048]

WARMUP_SECS     = 90   # long enough for inductor to compile all shapes
BENCH_SECS      = 60
NUM_TRIALS      = 1

# ── Helpers ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def build_cmd(num_actors, games_per_actor, duration, num_filters, num_res_blocks):
    return [
        sys.executable, "-m", "nano_alpha_zero.training_manager",
        "--num-actors",      str(num_actors),
        "--games-per-actor", str(games_per_actor),
        "--duration",        str(duration),
        "--num-filters",     str(num_filters),
        "--num-res-blocks",  str(num_res_blocks),
        "--min-batch-size",  "999999999",   # prevent trainer from starting
        "--no-save-replay",
        "--no-wandb",
        "--run",             "benchmark",
    ]

def extract_moves(text):
    """Parse 'Total individual moves generated ... : N' from process output."""
    m = re.search(r"Total individual moves generated[^:]*:\s*(\d+)", text)
    return int(m.group(1)) if m else None

def extract_search_calls(text):
    """Sum up 'called mcts.search N times' across all actors for cross-check."""
    return sum(int(n) for n in re.findall(r"called mcts\.search\s+(\d+)\s+times", text))

def run(num_actors, games_per_actor, duration, num_filters, num_res_blocks, label):
    cmd = build_cmd(num_actors, games_per_actor, duration, num_filters, num_res_blocks)
    t0 = time.perf_counter()
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    elapsed = time.perf_counter() - t0
    combined = result.stdout + result.stderr

    moves = extract_moves(combined)
    calls  = extract_search_calls(combined)

    if moves is None:
        print(f"    WARNING: could not parse moves. Tail of output:")
        print(combined[-600:])

    return moves, calls, elapsed

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filters", type=int, default=64,
                        help="num_filters for the model (default: 64)")
    parser.add_argument("--blocks",  type=int, default=6,
                        help="num_res_blocks for the model (default: 6)")
    parser.add_argument("--narrow", action="store_true",
                        help="Run the narrow follow-up sweep (actors 6-12, games 512-2048)")
    parser.add_argument("--actors", type=int, nargs="+",
                        help="Override actor counts, e.g. --actors 6 8 10")
    parser.add_argument("--games",  type=int, nargs="+",
                        help="Override games-per-actor values, e.g. --games 512 1024")
    args = parser.parse_args()

    num_filters    = args.filters
    num_res_blocks = args.blocks

    if args.actors:
        actors_list = args.actors
        games_list  = args.games if args.games else GAMES_LIST
    elif args.narrow:
        actors_list = NARROW_ACTORS_LIST
        games_list  = NARROW_GAMES_LIST
    else:
        actors_list = ACTORS_LIST
        games_list  = GAMES_LIST

    print(f"Benchmark sweep  |  model: {num_filters}f × {num_res_blocks}b  |  "
          f"warmup={WARMUP_SECS}s  bench={BENCH_SECS}s × {NUM_TRIALS} trials")
    print(f"Actors: {actors_list}")
    print(f"Games/actor: {games_list}")
    n_combos = len(actors_list) * len(games_list)
    total_runs = len(games_list) + n_combos * NUM_TRIALS
    print(f"Total runs: {len(games_list)} warmups + {n_combos} combos × {NUM_TRIALS} trials = {total_runs}\n")

    # keyed by (actors, games) → list of moves/s across trials
    trial_results: dict[tuple[int, int], list[float]] = {}
    run_index = 0

    for games in games_list:
        # ── Warmup: max actors to trigger all CUDA graph compilations ──────────
        run_index += 1
        max_actors = max(actors_list)
        print(f"[{run_index}/{total_runs}] WARMUP  actors={max_actors:>2}  games={games:>4}  "
              f"(compiling CUDA graphs for batch shapes up to "
              f"{max_actors * games} boards)  ...", flush=True)
        _, _, elapsed = run(max_actors, games, WARMUP_SECS,
                            num_filters, num_res_blocks, "warmup")
        print(f"  done  ({elapsed:.0f}s actual)")

        # ── Benchmarks ─────────────────────────────────────────────────────────
        for actors in actors_list:
            key = (actors, games)
            trial_results[key] = []
            for trial in range(1, NUM_TRIALS + 1):
                run_index += 1
                print(f"[{run_index}/{total_runs}] BENCH   actors={actors:>2}  games={games:>4}  "
                      f"trial={trial}/{NUM_TRIALS}  ...", end="  ", flush=True)
                moves, calls, elapsed = run(actors, games, BENCH_SECS,
                                            num_filters, num_res_blocks, "bench")
                if moves is not None:
                    moves_s = moves / BENCH_SECS
                    trial_results[key].append(moves_s)
                    print(f"{moves:>10,} moves  ({moves_s:>6.0f}/s)  {elapsed:.0f}s")
                else:
                    print("FAILED")

    # ── Leaderboard ────────────────────────────────────────────────────────────
    import statistics

    summary = []
    for (actors, games), samples in trial_results.items():
        if not samples:
            continue
        mean = statistics.mean(samples)
        std  = statistics.stdev(samples) if len(samples) > 1 else 0.0
        summary.append({"actors": actors, "games": games, "mean": mean, "std": std})

    summary.sort(key=lambda r: r["mean"], reverse=True)

    width = 72
    print(f"\n{'='*width}")
    print(f"  LEADERBOARD — moves/s  mean ± std over {NUM_TRIALS} × {BENCH_SECS}s trials  (best first)")
    print(f"{'='*width}")
    print(f"  {'Rank':<5} {'Actors':<8} {'Games/Actor':<13} {'Mean (moves/s)':<17} {'Std':<10} {'CV%'}")
    print(f"  {'-'*(width-2)}")
    for rank, r in enumerate(summary, 1):
        cv = 100 * r["std"] / r["mean"] if r["mean"] else 0
        marker = "  ◀ best" if rank == 1 else ""
        print(f"  {rank:<5} {r['actors']:<8} {r['games']:<13} "
              f"{r['mean']:<17.0f} {r['std']:<10.0f} {cv:.1f}%{marker}")
    print(f"{'='*width}\n")

if __name__ == "__main__":
    main()
