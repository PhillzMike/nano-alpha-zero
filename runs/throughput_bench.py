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
import signal
import statistics
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_RUN = "bench-throughput"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None, help="model_XXXXXX.pt to start from (optim/meta copied alongside); default: fresh network")
    parser.add_argument("--selfplay-only", action="store_true", help="never start training (measures self-play alone)")
    parser.add_argument("--windows", type=int, default=0, help="stop after this many measured 30 s windows (0 = run --duration)")
    parser.add_argument("--duration", type=int, default=330)
    parser.add_argument("--warmup", type=int, default=150, help="seconds of [Throughput] lines to discard")
    parser.add_argument("--sims", type=int, default=32)
    parser.add_argument("--label", default="")
    parser.add_argument("extra", nargs="*", help="extra args for training_manager")
    args = parser.parse_args()

    run_dir = os.path.join(PROJECT_ROOT, "checkpoints", BENCH_RUN)
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir)
    if args.checkpoint:
        src_dir = os.path.dirname(os.path.abspath(args.checkpoint))
        step = re.search(r"model_(\d+)\.pt", args.checkpoint).group(1)
        for prefix, ext in [("model", "pt"), ("optim", "pt"), ("meta", "json")]:
            shutil.copy(os.path.join(src_dir, f"{prefix}_{step}.{ext}"), run_dir)

    cmd = [
        sys.executable, "-m", "nano_alpha_zero.training_manager",
        "--run", BENCH_RUN, "--duration", str(args.duration),
        "--num-actors", "8", "--games-per-actor", "1024",
        "--num-filters", "64", "--num-res-blocks", "6",
        "--batch-size", "512", "--min-batch-size", "100000", "--replay-buffer-size", "2000000",
        "--mcts-simulations", str(args.sims), "--save-every", "1000000",
        "--no-save-replay", "--no-wandb",
        *(["--min-batch-size", "1000000000"] if args.selfplay_only else []), *args.extra,
    ]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # Compile time varies a lot by architecture: skip windows until self-play has started,
    # then one more (partial) window, and at least --warmup seconds in total.
    def measured(lines):
        started = next((i for i, l in enumerate(lines) if not l.startswith("[Throughput] selfplay_moves_per_sec=0.000")), len(lines))
        return lines[max(args.warmup // 30, started + 1):]

    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    out_lines, lines = [], []
    for line in proc.stdout:
        out_lines.append(line)
        if line.startswith("[Throughput]"):
            lines.append(line.rstrip())
            if args.windows and len(measured(lines)) >= args.windows and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)    # graceful stop of the whole pipeline
                break
    try:
        rest, _ = proc.communicate(timeout=120)
        out_lines.append(rest or "")
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
    out = "".join(out_lines)
    os.makedirs(os.path.join(PROJECT_ROOT, "logs"), exist_ok=True)
    with open(os.path.join(PROJECT_ROOT, "logs", f"bench-{args.label or 'bench'}.log"), "w") as f:
        f.write(out)
    shutil.rmtree(run_dir, ignore_errors=True)

    keep = measured(lines)
    if not keep:
        print("no throughput lines after warmup; tail of output:\n" + out[-2000:])
        sys.exit(1)
    rows = [dict((k, float(v)) for k, v in re.findall(r"(\w+)=([\d.]+)", l)) for l in keep]
    print(f"== {args.label or 'bench'}  ({len(rows)} windows of 30 s after {args.warmup} s warmup, {args.sims} sims)")
    for key in dict.fromkeys(k for r in rows for k in r):   # not every window reports every field
        vals = [r[key] for r in rows if key in r]
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"  {key:26s} {statistics.mean(vals):10.3f} ± {sd:.3f}")


if __name__ == "__main__":
    main()
