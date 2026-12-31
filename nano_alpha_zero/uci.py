"""UCI (Universal Chess Interface) engine for nano-alpha-zero.

Combines:
- Persistent Rust MCTS (`UciSearch`) with virtual-loss mini-batching (16–64 leaves/batch)
  and true subtree reuse across moves.
- Both `gumbel` (anytime completed-Q, default) and `puct` (Leela dynamic PUCT + FPU) modes,
  selectable live via `setoption name SearchMode value gumbel|puct`.
- Pre-serialized TensorRT INT8/FP16 `.plan` caching (~0.4s startup) + CUDA Graph replay
  via `PlayEvaluator`, with automatic PyTorch BF16 Graph and CPU fallbacks.
- Chess time management (dynamic allocation, unbeatable-lead early stop, unstable-PV
  panic extension) and live UCI `info` reporting (depth, seldepth, nodes, nps, cp, pv).

Usage:
    python -m nano_alpha_zero.uci --checkpoint checkpoints/d128-se-int8-pcap-wsd-snapshots/model_1709531.pt
"""
import argparse
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

from rust_mcts_core_py import UciSearch

from .play_evaluator import PlayEvaluator

DEFAULT_CHECKPOINT = (
    "checkpoints/d128-se-int8-pcap-wsd-snapshots/model_1709531.pt"
)


def q_to_cp(q: float) -> int:
    """Convert expected game value `q in [-1, 1]` to centipawns (Leela tan mapping)."""
    q_c = max(-0.9985, min(0.9985, float(q)))
    cp = 111.714640912 * math.tan(1.5620688421 * q_c)
    return max(-10000, min(10000, int(round(cp))))


@dataclass
class GoParams:
    wtime: Optional[int] = None
    btime: Optional[int] = None
    winc: int = 0
    binc: int = 0
    movestogo: Optional[int] = None
    movetime: Optional[int] = None
    nodes: Optional[int] = None
    infinite: bool = False


def parse_go_command(tokens: List[str]) -> GoParams:
    params = GoParams()
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "infinite":
            params.infinite = True
            i += 1
        elif tok in ("wtime", "btime", "winc", "binc", "movestogo", "movetime", "nodes") and i + 1 < n:
            try:
                setattr(params, tok, int(tokens[i + 1]))
            except ValueError:
                pass
            i += 2
        else:
            i += 1
    return params


def compute_time_budget(
    go: GoParams,
    side_to_move: str,
    ply_count: int,
    overhead_ms: int = 60,
):
    """Compute `(soft_s, hard_s, allow_early_stop)` in seconds (`None` = unlimited)."""
    if go.infinite:
        return None, None, False
    if go.movetime is not None:
        t = max(0.01, (go.movetime - overhead_ms) / 1000.0)
        return t, t, False
    my_time_ms = go.wtime if side_to_move == "white" else go.btime
    my_inc_ms = go.winc if side_to_move == "white" else go.binc
    if my_time_ms is None:
        if go.nodes is not None:
            return None, None, False
        return 1.0, 1.5, True

    rem_s = max(0.02, (my_time_ms - overhead_ms) / 1000.0)
    inc_s = max(0.0, my_inc_ms / 1000.0)
    if go.movestogo and go.movestogo > 0:
        moves_left = max(1, go.movestogo)
    else:
        # Allocate a bit more time in sharp middlegames, conserve slightly in openings/endgames
        moves_left = max(18, 36 - min(18, ply_count // 4))

    base = rem_s / moves_left + 0.80 * inc_s
    soft_s = max(0.015, min(rem_s * 0.35, base))
    hard_s = max(soft_s, min(rem_s * 0.65, soft_s * 2.2))
    return soft_s, hard_s, True


class UciEngine:
    def __init__(
        self,
        checkpoint: str,
        backend: str = "auto",
        quant_mode: str = "auto",
        search_mode: str = "puct",
        batch_size: int = 32,
        max_batch: int = 64,
        eval_cache_size: int = 262144,
        max_nodes: int = 2_000_000,
        c_puct: float = 1.75,
        fpu_reduction: float = 0.33,
        c_visit: float = 50.0,
        c_scale: float = 0.1,
        policy_temperature: float = 1.35,
        double_buffer: bool = True,
        virtual_loss: float = 1.0,
        move_overhead_ms: int = 60,
        tree_reuse: bool = True,
        plan_path: Optional[str] = None,
        se_conv1x1: bool = True,
        trt_opt_level: int = 5,
        out=None,
    ):
        self.checkpoint = checkpoint
        self.backend = backend
        self.quant_mode = quant_mode
        self.search_mode = search_mode.lower()
        self.batch_size = max(1, int(batch_size))
        self.max_batch = max(self.batch_size, int(max_batch))
        self.eval_cache_size = int(eval_cache_size)
        self.max_nodes = int(max_nodes)
        self.c_puct = float(c_puct)
        self.fpu_reduction = float(fpu_reduction)
        self.c_visit = float(c_visit)
        self.c_scale = float(c_scale)
        self.policy_temperature = max(0.05, float(policy_temperature))
        self.double_buffer = bool(double_buffer)
        self.virtual_loss = float(virtual_loss)
        self.move_overhead_ms = int(move_overhead_ms)
        self.tree_reuse = bool(tree_reuse)
        self.plan_path = plan_path
        self.se_conv1x1 = bool(se_conv1x1)
        self.trt_opt_level = int(trt_opt_level)

        self._out = out or sys.stdout
        self._out_lock = threading.Lock()
        self._eval: Optional[PlayEvaluator] = None
        self._search: Optional[UciSearch] = None
        self._eval_dirty = True
        self._search_dirty = True

        self._side_to_move = "white"
        self._ply_count = 0
        self._cur_fen: Optional[str] = None
        self._cur_moves: List[str] = []

        self._stop_event = threading.Event()
        self._search_thread: Optional[threading.Thread] = None

    def send(self, line: str):
        with self._out_lock:
            self._out.write(line + "\n")
            self._out.flush()

    def ensure_ready(self):
        if self._eval_dirty or self._eval is None:
            t0 = time.perf_counter()
            self._eval = PlayEvaluator(
                ckpt_path=self.checkpoint,
                max_batch=max(self.max_batch, self.batch_size),
                opt_batch=self.batch_size,
                backend=self.backend,
                quant_mode=self.quant_mode,
                plan_path=self.plan_path,
                se_conv1x1=self.se_conv1x1,
                trt_opt_level=self.trt_opt_level,
            )
            dt = time.perf_counter() - t0
            self._eval_dirty = False
            self.send(
                f"info string ready backend={self._eval.backend} quant={self._eval.quant_mode} "
                f"mode={self.search_mode} ptemp={self.policy_temperature:.2f} "
                f"dblbuf={int(self.double_buffer)} batch={self.batch_size} load={dt:.2f}s"
            )

        if self._search_dirty or self._search is None:
            self._search = UciSearch(
                c_puct=self.c_puct,
                fpu_reduction=self.fpu_reduction,
                virtual_loss=self.virtual_loss,
                use_gumbel=(self.search_mode == "gumbel"),
                c_visit=self.c_visit,
                c_scale=self.c_scale,
                policy_temperature=self.policy_temperature,
                double_buffer=self.double_buffer,
                eval_cache_size=self.eval_cache_size,
                max_nodes=self.max_nodes,
            )
            self._search.set_position(self._cur_fen, self._cur_moves)
            self._search_dirty = False

    def stop_search(self):
        self._stop_event.set()
        t = self._search_thread
        if t is not None and t.is_alive():
            t.join()
        self._search_thread = None

    def handle_uci(self):
        name = os.path.basename(self.checkpoint)
        self.send(f"id name nano-alpha-zero ({name})")
        self.send("id author Timilehin Fasipe")
        self.send(f"option name Checkpoint type string default {self.checkpoint}")
        self.send(
            f"option name SearchMode type combo default {self.search_mode} var gumbel var puct"
        )
        self.send(f"option name BatchSize type spin default {self.batch_size} min 1 max 128")
        self.send(
            f"option name EvalCacheSize type spin default {self.eval_cache_size} min 0 max 4194304"
        )
        self.send(f"option name MaxNodes type spin default {self.max_nodes} min 1000 max 20000000")
        self.send(f"option name Cpuct type string default {self.c_puct}")
        self.send(f"option name FpuReduction type string default {self.fpu_reduction}")
        self.send(f"option name CVisit type string default {self.c_visit}")
        self.send(f"option name CScale type string default {self.c_scale}")
        self.send(f"option name PolicyTemperature type string default {self.policy_temperature}")
        self.send(
            f"option name DoubleBuffer type check default {'true' if self.double_buffer else 'false'}"
        )
        self.send(f"option name VirtualLoss type string default {self.virtual_loss}")
        self.send(
            f"option name MoveOverheadMs type spin default {self.move_overhead_ms} min 0 max 5000"
        )
        self.send(
            f"option name TreeReuse type check default {'true' if self.tree_reuse else 'false'}"
        )
        self.send(
            f"option name Backend type combo default {self.backend} var auto var trt var graph var cpu"
        )
        self.send(
            f"option name QuantMode type combo default {self.quant_mode} var auto var int8 var none"
        )
        self.send("uciok")

    def handle_setoption(self, tokens: List[str]):
        # setoption name <Name...> [value <Val...>]
        try:
            name_idx = tokens.index("name") + 1
        except ValueError:
            return
        if "value" in tokens[name_idx:]:
            val_idx = tokens.index("value", name_idx)
            opt_name = " ".join(tokens[name_idx:val_idx]).strip().lower()
            opt_val = " ".join(tokens[val_idx + 1 :]).strip()
        else:
            opt_name = " ".join(tokens[name_idx:]).strip().lower()
            opt_val = ""

        self.stop_search()

        if opt_name == "checkpoint" and opt_val:
            self.checkpoint = opt_val
            self._eval_dirty = True
            self._search_dirty = True
        elif opt_name == "backend" and opt_val.lower() in ("auto", "trt", "graph", "cpu"):
            self.backend = opt_val.lower()
            self._eval_dirty = True
        elif opt_name == "quantmode" and opt_val.lower() in ("auto", "int8", "none"):
            self.quant_mode = opt_val.lower()
            self._eval_dirty = True
        elif opt_name == "searchmode" and opt_val.lower() in ("gumbel", "puct"):
            self.search_mode = opt_val.lower()
            if self._search is not None:
                self._search.use_gumbel = self.search_mode == "gumbel"
        elif opt_name == "batchsize":
            bs = max(1, min(128, int(opt_val)))
            self.batch_size = bs
            if bs > self.max_batch:
                self.max_batch = bs
                self._eval_dirty = True
        elif opt_name == "evalcachesize":
            self.eval_cache_size = max(0, int(opt_val))
            self._search_dirty = True
        elif opt_name == "maxnodes":
            self.max_nodes = max(1000, int(opt_val))
            if self._search is not None:
                self._search.max_nodes = self.max_nodes
        elif opt_name == "cpuct":
            self.c_puct = float(opt_val)
            if self._search is not None:
                self._search.c_puct = self.c_puct
        elif opt_name == "fpureduction":
            self.fpu_reduction = float(opt_val)
            if self._search is not None:
                self._search.fpu_reduction = self.fpu_reduction
        elif opt_name == "cvisit":
            self.c_visit = float(opt_val)
            if self._search is not None:
                self._search.c_visit = self.c_visit
        elif opt_name == "cscale":
            self.c_scale = float(opt_val)
            if self._search is not None:
                self._search.c_scale = self.c_scale
        elif opt_name == "policytemperature":
            self.policy_temperature = max(0.05, float(opt_val))
            if self._search is not None:
                self._search.policy_temperature = self.policy_temperature
                self._search.clear_cache()
                self._search.clear_tree()
        elif opt_name == "doublebuffer":
            self.double_buffer = opt_val.lower() in ("true", "1", "yes", "on")
            if self._search is not None:
                self._search.double_buffer = self.double_buffer
        elif opt_name == "virtualloss":
            self.virtual_loss = float(opt_val)
            if self._search is not None:
                self._search.virtual_loss = self.virtual_loss
        elif opt_name == "moveoverheadms":
            self.move_overhead_ms = max(0, int(opt_val))
        elif opt_name == "treereuse":
            self.tree_reuse = opt_val.lower() in ("true", "1", "yes", "on")

    def handle_ucinewgame(self):
        self.stop_search()
        self._cur_fen = None
        self._cur_moves = []
        self._side_to_move = "white"
        self._ply_count = 0
        if self._search is not None:
            self._search.set_position(None, [])
            self._search.clear_tree()
            self._search.clear_cache()

    def handle_position(self, tokens: List[str]):
        self.stop_search()
        if not tokens:
            return
        idx = 0
        if tokens[0] == "startpos":
            start_fen = None
            base_turn = "white"
            base_ply = 0
            idx = 1
        elif tokens[0] == "fen":
            idx = 1
            fen_parts = []
            while idx < len(tokens) and tokens[idx] != "moves":
                fen_parts.append(tokens[idx])
                idx += 1
            start_fen = " ".join(fen_parts)
            base_turn = "black" if (len(fen_parts) > 1 and fen_parts[1] == "b") else "white"
            try:
                fullmove = max(1, int(fen_parts[5])) if len(fen_parts) > 5 else 1
            except ValueError:
                fullmove = 1
            base_ply = (fullmove - 1) * 2 + (1 if base_turn == "black" else 0)
        else:
            return

        moves: List[str] = []
        if idx < len(tokens) and tokens[idx] == "moves":
            moves = [m.strip().lower() for m in tokens[idx + 1 :] if m.strip()]

        self._cur_fen = start_fen
        self._cur_moves = moves
        self._ply_count = base_ply + len(moves)
        flip = len(moves) % 2 == 1
        self._side_to_move = ("black" if base_turn == "white" else "white") if flip else base_turn

        if self._search is not None:
            reused, _ = self._search.set_position(start_fen, moves)
            if not self.tree_reuse and reused:
                self._search.clear_tree()

    def _emit_info(self, new_sims: int, elapsed_s: float):
        root_v, root_q, best_mv, best_v, second_v, pv, avg_d, max_d = self._search.root_info()
        ms = max(1, int(elapsed_s * 1000))
        nps = int(new_sims / max(elapsed_s, 1e-4))
        depth = max(1, int(round(avg_d)))
        seldepth = max(depth, int(max_d))
        cp = q_to_cp(root_q)
        pv_str = " ".join(pv) if pv else (best_mv or "")
        self.send(
            f"info depth {depth} seldepth {seldepth} nodes {new_sims} nps {nps} "
            f"time {ms} score cp {cp} pv {pv_str}".rstrip()
        )
        return root_v, best_mv, best_v, second_v

    def _search_worker(self, go: GoParams):
        try:
            self.ensure_ready()
            legal = self._search.root_legal_moves()
            if not legal:
                self.send("bestmove 0000")
                return

            # Fast path: single forced legal move under a real clock (don't waste time!)
            if len(legal) == 1 and not go.infinite and go.nodes is None and go.movetime is None:
                self.send(f"info depth 1 seldepth 1 nodes 1 nps 1000 time 1 score cp 0 pv {legal[0]}")
                self.send(f"bestmove {legal[0]}")
                return

            soft_s, hard_s, allow_early = compute_time_budget(
                go, self._side_to_move, self._ply_count, self.move_overhead_ms
            )
            target_s = soft_s
            node_limit = go.nodes
            t0 = time.perf_counter()
            last_info_t = t0

            new_sims = 0
            last_best_mv: Optional[str] = None
            extended = False
            last_gc_count = self._search.gc_stats()[0]

            # Run 8 overlapped batches per Rust call on GPU (~2.5ms) to amortize double-buffer startup
            batches_per_chunk = 1 if self._eval.backend == "cpu" else 8

            while not self._stop_event.is_set():
                if node_limit is not None:
                    rem_nodes = node_limit - new_sims
                    if rem_nodes <= 0:
                        break
                    bs = min(self.batch_size, rem_nodes)
                    chunks = 1 if rem_nodes <= self.batch_size * 2 else batches_per_chunk
                else:
                    bs = self.batch_size
                    chunks = batches_per_chunk

                sims, _, _, _ = self._search.run_batches(chunks, bs, self._eval)
                new_sims += int(sims)
                now = time.perf_counter()
                elapsed = now - t0

                gc_count, _ = self._search.gc_stats()
                if gc_count > last_gc_count:
                    last_gc_count = gc_count
                    self.send(
                        f"info string arena gc #{gc_count} "
                        f"({self._search.tree_size()}/{self.max_nodes} nodes, {self._search.edge_count()} edges)"
                    )

                if self._search.is_arena_full():
                    self.send(
                        f"info string arena full ({self._search.tree_size()}/{self.max_nodes} nodes), stopping search"
                    )
                    break

                if node_limit is not None and new_sims >= node_limit:
                    break

                if target_s is not None:
                    _, _, cur_best, best_v, second_v, _, _, _ = self._search.root_info()
                    if elapsed >= target_s:
                        # Panic extension if best move just changed near end of soft budget
                        if (
                            allow_early
                            and not extended
                            and hard_s is not None
                            and hard_s > target_s
                            and last_best_mv is not None
                            and cur_best is not None
                            and cur_best != last_best_mv
                        ):
                            target_s = min(hard_s, soft_s * 1.6)
                            extended = True
                        else:
                            break
                    elif (
                        allow_early
                        and elapsed >= soft_s * 0.45
                        and new_sims >= max(64, self.batch_size * 2)
                        and len(legal) > 1
                    ):
                        # Smart early stop: #2 move cannot mathematically catch #1 in remaining soft budget
                        nps = new_sims / max(elapsed, 1e-4)
                        rem_est = nps * max(0.0, target_s - elapsed)
                        if best_v > second_v + rem_est * 1.15:
                            break
                    if cur_best is not None:
                        if last_best_mv is not None and cur_best != last_best_mv:
                            if allow_early and not extended and hard_s is not None and elapsed >= soft_s * 0.65:
                                target_s = min(hard_s, soft_s * 1.5)
                                extended = True
                        last_best_mv = cur_best

                if now - last_info_t >= 0.20:
                    self._emit_info(new_sims, elapsed)
                    last_info_t = now

                if sims == 0:
                    break

            elapsed = time.perf_counter() - t0
            _, best_mv, _, _ = self._emit_info(max(1, new_sims), elapsed)
            if not best_mv or best_mv not in legal:
                best_mv = legal[0]
            self.send(f"bestmove {best_mv}")
        except Exception as e:
            self.send(f"info string error: {type(e).__name__}: {e}")
            try:
                legal = self._search.root_legal_moves() if self._search is not None else []
                self.send(f"bestmove {legal[0] if legal else '0000'}")
            except Exception:
                self.send("bestmove 0000")

    def handle_go(self, tokens: List[str]):
        self.stop_search()
        go = parse_go_command(tokens)
        self._stop_event.clear()
        self._search_thread = threading.Thread(target=self._search_worker, args=(go,), daemon=True)
        self._search_thread.start()

    def process_line(self, raw_line: str) -> bool:
        line = raw_line.strip()
        if not line:
            return True
        tokens = line.split()
        cmd = tokens[0]
        if cmd == "uci":
            self.handle_uci()
        elif cmd == "isready":
            self.ensure_ready()
            self.send("readyok")
        elif cmd == "setoption":
            self.handle_setoption(tokens[1:])
        elif cmd == "ucinewgame":
            self.handle_ucinewgame()
        elif cmd == "position":
            self.handle_position(tokens[1:])
        elif cmd == "go":
            self.handle_go(tokens[1:])
        elif cmd == "stop":
            self.stop_search()
        elif cmd == "quit":
            self.stop_search()
            return False
        elif cmd == "d":
            # Helpful non-standard debug command (prints top moves as info strings)
            if self._search is not None:
                top = self._search.top_moves(5)
                self.send(
                    "info string top: "
                    + ", ".join(f"{m}(N={v},Q={q:+.3f},P={p:.2f})" for m, v, q, p in top)
                )
        return True

    def run_loop(self, inp=None):
        stream = inp or sys.stdin
        for line in stream:
            if not self.process_line(line):
                break


def main():
    parser = argparse.ArgumentParser(description="nano-alpha-zero UCI Chess Engine")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Model checkpoint (.pt)")
    parser.add_argument("--backend", choices=["auto", "trt", "graph", "cpu"], default="auto")
    parser.add_argument("--quant-mode", choices=["auto", "int8", "none"], default="auto")
    parser.add_argument("--search-mode", choices=["gumbel", "puct"], default="puct")
    parser.add_argument("--policy-temp", type=float, default=1.35, help="Softmax temperature on raw policy logits")
    parser.add_argument("--no-double-buffer", action="store_true", help="Disable overlapped 2-slot GPU virtual loss")
    parser.add_argument("--batch-size", type=int, default=32, help="Virtual-loss mini-batch size")
    parser.add_argument("--max-batch", type=int, default=64, help="Max TRT/CUDA-graph batch size")
    parser.add_argument("--eval-cache-size", type=int, default=262144)
    parser.add_argument("--max-nodes", type=int, default=2_000_000, help="Maximum materialized MCTS tree nodes (mid-search GC reclaims cold nodes)")
    parser.add_argument("--plan-path", type=str, default=None, help="Optional TensorRT .plan cache path")
    parser.add_argument("--no-se-conv1x1", action="store_true", help="Disable 1x1-conv SE TRT export")
    parser.add_argument("--trt-opt-level", type=int, default=5)
    parser.add_argument("--no-tree-reuse", action="store_true")
    parser.add_argument("--build-plan-only", action="store_true", help="Compile/cache TRT .plan and exit")
    args = parser.parse_args()

    if args.build_plan_only:
        from .trt_backend import build_or_load_play_engine

        t0 = time.perf_counter()
        _, path, built, qm = build_or_load_play_engine(
            args.checkpoint,
            plan_path=args.plan_path,
            min_batch=1,
            opt_batch=args.batch_size,
            max_batch=max(args.max_batch, args.batch_size),
            quant_mode=args.quant_mode,
            se_conv1x1=not args.no_se_conv1x1,
            opt_level=args.trt_opt_level,
        )
        status = "built" if built else "loaded cached"
        print(f"[UCI] {status} TRT plan ({qm}) in {time.perf_counter() - t0:.2f}s: {path}", flush=True)
        return

    engine = UciEngine(
        checkpoint=args.checkpoint,
        backend=args.backend,
        quant_mode=args.quant_mode,
        search_mode=args.search_mode,
        policy_temperature=args.policy_temp,
        double_buffer=not args.no_double_buffer,
        batch_size=args.batch_size,
        max_batch=args.max_batch,
        eval_cache_size=args.eval_cache_size,
        max_nodes=args.max_nodes,
        tree_reuse=not args.no_tree_reuse,
        plan_path=args.plan_path,
        se_conv1x1=not args.no_se_conv1x1,
        trt_opt_level=args.trt_opt_level,
    )
    engine.run_loop()


if __name__ == "__main__":
    main()
