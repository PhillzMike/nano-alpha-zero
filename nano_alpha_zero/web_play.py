"""Play against a trained checkpoint in the browser.

    python -m nano_alpha_zero.web_play --checkpoint checkpoints/<run>/model_XXXXXX.pt
    # then open http://localhost:8000

Single-process HTTP server (standard library only). The engine uses the same Gumbel
search as self-play, with the root noise turned off so it plays its best move.
"""
import argparse
import datetime
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import chess
import chess.pgn
import numpy as np
import torch

from .neural_network import NUM_INPUT_PLANES
from .tactics_check import load_net
from rust_mcts_core_py import MCTS, ChessBoard, GameStatus, MAX_LEGAL_MOVES, get_move_uci_from_index

PAGE = os.path.join(os.path.dirname(__file__), "web", "index.html")


class Evaluator:
    """Network on the GPU in bf16, returning only legal-move probabilities (compact protocol)."""

    def __init__(self, net, capacity=1):
        self.net = net
        self.features_view = np.zeros((capacity, NUM_INPUT_PLANES, 8, 8), np.float16)
        self.legal_index_view = np.zeros((capacity, MAX_LEGAL_MOVES), np.int16)
        self.policy = np.zeros((capacity, MAX_LEGAL_MOVES), np.float16)
        self.value = np.zeros(capacity, np.float32)

    def __call__(self, n):
        feats = torch.from_numpy(self.features_view[:n]).cuda()
        idx = torch.from_numpy(self.legal_index_view[:n]).cuda().long()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            p, v = self.net(feats, output_policy_in_prob=True)
            p = torch.gather(p, 1, idx)
        self.policy[:n] = p.half().cpu().numpy()
        self.value[:n] = v.float().cpu().numpy().ravel()
        return self.policy, self.value

    def position_value(self, board):
        """Value of `board` for the side to move, in [-1, 1]."""
        x = torch.from_numpy(np.asarray(board.to_feature_planes(), np.float16)[None]).cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, v = self.net(x)
        return float(v.float().item())


class GraphEvaluator(Evaluator):
    """Same results as Evaluator, but the network runs as a CUDA graph per batch-size bucket.

    For the small batches of interactive play and matches, most of an eager network call is
    kernel-launch and sync overhead; replaying a captured graph is one launch. Batches are
    padded up to the next bucket size.
    """

    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)

    def __init__(self, net, capacity=1):
        super().__init__(net, capacity)
        self.graphs = {}
        for size in self.BUCKETS:
            if size > max(capacity, 1) * 2 and size > 1:
                break
            self.graphs[size] = self._capture(size)

    def _capture(self, size):
        feats = torch.zeros(size, NUM_INPUT_PLANES, 8, 8, dtype=torch.float16, device="cuda")
        idx = torch.zeros(size, MAX_LEGAL_MOVES, dtype=torch.long, device="cuda")

        def run():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                p, v = self.net(feats, output_policy_in_prob=True)
                return torch.gather(p, 1, idx).half(), v.float().view(-1)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):  # warm up (cuDNN algorithm selection) before capture
                run()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pol, val = run()
        return graph, feats, idx, pol, val

    def __call__(self, n):
        size = next((b for b in self.graphs if b >= n), None)
        if size is None:
            return super().__call__(n)
        graph, feats, idx, pol, val = self.graphs[size]
        feats[:n].copy_(torch.from_numpy(self.features_view[:n]), non_blocking=True)
        idx[:n].copy_(torch.from_numpy(self.legal_index_view[:n]), non_blocking=True)
        graph.replay()
        self.policy[:n] = pol[:n].cpu().numpy()
        self.value[:n] = val[:n].cpu().numpy()
        return self.policy, self.value


class Game:
    def __init__(self, evaluator, sims):
        self.evaluator = evaluator
        self.mcts = MCTS(use_gumbel=True, max_num_considered_actions=16, gumbel_scale=0.0)
        self.sims = sims
        self.model_name = ""
        self.new("white")

    def new(self, human_color):
        self.human = chess.WHITE if human_color == "white" else chess.BLACK
        self.boards = [ChessBoard()]          # engine boards (carry repetition history)
        self.pc = chess.Board()               # python-chess board for SAN and legal moves
        self.thinking = None                  # info about the engine's last move
        if self.pc.turn != self.human:
            self.engine_move()

    def status(self):
        st = self.boards[-1].get_game_status()
        return str(st).split(".")[-1]

    def play(self, uci):
        mv = chess.Move.from_uci(uci)
        if mv not in self.pc.legal_moves:
            raise ValueError(f"illegal move {uci}")
        self.pc.push(mv)
        self.boards.append(self.boards[-1].make_move(uci))

    def engine_move(self):
        if self.status() != "Ongoing":
            return
        t0 = time.perf_counter()
        board = self.boards[-1]
        if self.sims == 0:
            uci, top = self.network_move(board)
        else:
            policies, actions = self.mcts.search_with_actions([board], self.sims, self.evaluator)
            policy = np.asarray(policies[0])
            uci = get_move_uci_from_index(board, int(actions[0]))
            top = []
            for i in np.argsort(policy)[::-1][:5]:
                if policy[i] <= 0:
                    break
                m = chess.Move.from_uci(get_move_uci_from_index(board, int(i)))
                top.append({"san": self.pc.san(m), "p": round(float(policy[i]), 3)})
        san = self.pc.san(chess.Move.from_uci(uci))
        self.play(uci)
        self.thinking = {"move": san, "top": top, "sims": self.sims, "ms": round(1000 * (time.perf_counter() - t0))}

    def network_move(self, board):
        """No search: the legal move with the highest policy-network probability."""
        x = torch.from_numpy(np.asarray(board.to_feature_planes(), np.float16)[None]).cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            p, _ = self.evaluator.net(x, output_policy_in_prob=True)
        p = p[0].float().cpu().numpy()
        legal = set(board.get_legal_moves())
        probs = {}
        for i in np.nonzero(p)[0]:
            u = get_move_uci_from_index(board, int(i))
            if u in legal:
                probs[u] = probs.get(u, 0.0) + float(p[i])
        if not probs:                       # every legal move underflowed to 0
            probs = {u: 1.0 for u in legal}
        total = sum(probs.values())
        ranked = sorted(probs, key=probs.get, reverse=True)
        top = [{"san": self.pc.san(chess.Move.from_uci(u)), "p": round(probs[u] / total, 3)} for u in ranked[:5]]
        return ranked[0], top

    def undo(self):
        # go back to just before the human's last move (taking back the engine's reply too)
        while self.pc.move_stack:
            mover = not self.pc.turn
            self.boards.pop()
            self.pc.pop()
            if mover == self.human:
                break
        self.thinking = None
        if self.pc.turn != self.human:
            self.engine_move()

    def state(self):
        status = self.status()
        over = status != "Ongoing"
        result = None
        if over:
            if status == "Checkmate":
                result = "You win" if self.pc.turn != self.human else "Engine wins"
            else:
                result = "Draw"
        # engine's evaluation of the current position, as White's winning chances
        v = self.evaluator.position_value(self.boards[-1]) if not over else 0.0
        v_white = v if self.pc.turn == chess.WHITE else -v
        if over and status == "Checkmate":
            v_white = 1.0 if self.pc.turn == chess.BLACK else -1.0
        legal = [m.uci() for m in self.pc.legal_moves] if (not over and self.pc.turn == self.human) else []
        moves_san, b = [], self.pc.root()
        for m in self.pc.move_stack:
            moves_san.append(b.san(m))
            b.push(m)
        last = self.pc.move_stack[-1].uci() if self.pc.move_stack else None
        return {
            "fen": self.pc.fen(),
            "human": "white" if self.human == chess.WHITE else "black",
            "turn": "white" if self.pc.turn == chess.WHITE else "black",
            "legal": legal,
            "moves": moves_san,
            "last": last,
            "check": self.pc.is_check(),
            "status": status,
            "result": result,
            "eval_white": round(v_white, 3),
            "thinking": self.thinking,
            "sims": self.sims,
            "model": self.model_name,
            "pgn": self.pgn(result),
        }

    def pgn(self, result_text):
        game = chess.pgn.Game.from_board(self.pc)
        engine = f"nano-alpha-zero {self.model_name.replace('.pt', '')} ({f'{self.sims} sims' if self.sims else 'no search'})"
        status = self.status()
        if status == "Checkmate":
            result = "1-0" if self.pc.turn == chess.BLACK else "0-1"
        elif status != "Ongoing":
            result = "1/2-1/2"
        else:
            result = "*"
        game.headers.update({
            "Event": "Human vs nano-alpha-zero", "Site": "local",
            "Date": datetime.date.today().strftime("%Y.%m.%d"),
            "White": "Human" if self.human == chess.WHITE else engine,
            "Black": "Human" if self.human == chess.BLACK else engine,
            "Result": result,
        })
        return str(game)


def make_handler(game):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    self.send(200, f.read(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self.send(200, game.state())
            else:
                self.send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length) or b"{}")
            try:
                if self.path == "/api/new":
                    if "sims" in req:
                        game.sims = int(req["sims"])
                    game.new(req.get("color", "white"))
                elif self.path == "/api/move":
                    if game.status() != "Ongoing" or game.pc.turn != game.human:
                        raise ValueError("not your turn")
                    game.play(req["uci"])
                    if game.status() == "Ongoing":
                        game.engine_move()
                elif self.path == "/api/undo":
                    game.undo()
                elif self.path == "/api/sims":
                    game.sims = max(0, min(2000, int(req["sims"])))
                else:
                    return self.send(404, {"error": "not found"})
                self.send(200, game.state())
            except (ValueError, KeyError) as e:
                self.send(400, {"error": str(e)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sims", type=int, default=128, help="0 = no search, network only")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="localhost")
    args = parser.parse_args()

    game = Game(Evaluator(load_net(args.checkpoint)), args.sims)
    game.model_name = os.path.basename(args.checkpoint)
    print(f"Playing {args.checkpoint} at {args.sims} sims. Open http://{args.host}:{args.port}", flush=True)
    HTTPServer((args.host, args.port), make_handler(game)).serve_forever()


if __name__ == "__main__":
    main()
