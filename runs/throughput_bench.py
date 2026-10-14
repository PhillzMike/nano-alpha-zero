#!/usr/bin/env python3
"""
Steady-state throughput benchmark of the full training pipeline.

Copies a checkpoint into a scratch run directory (so the real run is never touched),
runs training_manager with the production config, and averages the logger's
[Throughput] lines after a warmup period (compile, buffer fill).

    python runs/throughput_bench.py --checkpoint checkpoints/gumbel-fix-d6f64/model_153397.pt
"""
import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_RUN = "bench-throughput"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="model_XXXXXX.pt to start from (optim/meta copied alongside)")
    parser.add_argument("--duration", type=int, default=330)
    parser.add_argument("--warmup", type=int, default=150, help="seconds of [Throughput] lines to discard")
    parser.add_argument("--sims", type=int, default=32)
    parser.add_argument("--label", default="")
    parser.add_argument("extra", nargs="*", help="extra args for training_manager")
    args = parser.parse_args()

    src_dir = os.path.dirname(os.path.abspath(args.checkpoint))
    step = re.search(r"model_(\d+)\.pt", args.checkpoint).group(1)
    run_dir = os.path.join(PROJECT_ROOT, "checkpoints", BENCH_RUN)
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir)
    for prefix, ext in [("model", "pt"), ("optim", "pt"), ("meta", "json")]:
        shutil.copy(os.path.join(src_dir, f"{prefix}_{step}.{ext}"), run_dir)

    cmd = [
        sys.executable, "-m", "nano_alpha_zero.training_manager",
        "--run", BENCH_RUN, "--duration", str(args.duration),
        "--num-actors", "8", "--games-per-actor", "1024",
        "--num-filters", "64", "--num-res-blocks", "6",
        "--batch-size", "512", "--min-batch-size", "100000", "--replay-buffer-size", "2000000",
        "--mcts-simulations", str(args.sims), "--save-every", "1000000",
        "--no-save-replay", "--no-wandb", *args.extra,
    ]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    res = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
    out = res.stdout
    os.makedirs(os.path.join(PROJECT_ROOT, "logs"), exist_ok=True)
    with open(os.path.join(PROJECT_ROOT, "logs", f"bench-{args.label or 'bench'}.log"), "w") as f:
        f.write(out + res.stderr)
    shutil.rmtree(run_dir, ignore_errors=True)

    lines = [l for l in out.splitlines() if l.startswith("[Throughput]")]
    keep = lines[args.warmup // 30:]
    if not keep:
        print("no throughput lines after warmup; tail of output:\n" + out[-2000:])
        sys.exit(1)
    rows = [dict((k, float(v)) for k, v in re.findall(r"(\w+)=([\d.]+)", l)) for l in keep]
    print(f"== {args.label or 'bench'}  ({len(rows)} windows of 30 s after {args.warmup} s warmup, {args.sims} sims)")
    for key in rows[0]:
        vals = [r[key] for r in rows]
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"  {key:26s} {statistics.mean(vals):10.3f} ± {sd:.3f}")


if __name__ == "__main__":
    main()
