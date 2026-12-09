"""Tactics sanity check for the MCTS + network.

Grades moves on simple tactical positions by rule rather than by a fixed answer:
  mate  - the move must deliver checkmate
  win   - the move must win at least 3 points of material net of the opponent's best recapture
  safe  - the move must not hang 2+ points of material to an immediate capture

Two modes:
  --oracle            uniform prior + material-count value. Tests the search alone:
                      a correct search must pass every position.
  --checkpoint PATH   a trained model (also reports the raw network's top move).

    python -m nano_alpha_zero.tactics_check --oracle
    python -m nano_alpha_zero.tactics_check --checkpoint checkpoints/<run>/model_XXXXXX.pt --sims 16 64
"""
import argparse

import chess
import numpy as np
import torch

from .neural_network import AlphaZeroNet, NUM_INPUT_PLANES
from rust_mcts_core_py import MCTS, ChessBoard, POLICY_SIZE, get_move_uci_from_index

POSITIONS = [
    ("mate", "back-rank Ra8#", "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"),
    ("mate", "back-rank Ra1# (black)", "r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1"),
    ("mate", "scholar's mate Qxf7#", "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"),
    ("mate", "fool's mate Qh4# (black)", "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"),
    ("mate", "back-rank Qd8#", "6k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1"),
    ("mate", "K+Q vs K Qg8#", "k7/8/1K6/8/8/8/8/6Q1 w - - 0 1"),
    ("win", "free queen Nxe5", "rnb1kbnr/pppp1ppp/8/4q3/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1"),
    ("win", "free queen Nxe4 (black)", "rnbqkb1r/pppppppp/5n2/8/4Q3/8/PPPP1PPP/RNB1KBNR b KQkq - 0 1"),
    ("win", "free rook Bxg5", "4k3/8/8/6r1/8/8/8/2B1K3 w - - 0 1"),
    ("win", "free rook Nxa1 (black)", "4k3/8/8/8/8/1n6/8/R3K3 b - - 0 1"),
    ("safe", "queen attacked by pawn", "rnbqkbnr/ppp1pppp/8/3p4/4Q3/8/PPPP1PPP/RNB1KBNR w KQkq - 0 1"),
    ("safe", "knight attacked by pawn (black)", "r1bqkbnr/pppppppp/2n5/1P6/8/8/P1PPPPPP/RNBQKBNR b KQkq - 0 1"),
    ("safe", "rook attacked by bishop", "4k3/8/8/8/3b4/8/8/R3K3 w - - 0 1"),
]

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}


def best_capture_gain(board):
    """Material the side to move wins with its best immediate capture (1-ply static exchange)."""
    best = 0
    for mv in board.legal_moves:
        if not board.is_capture(mv):
            continue
        victim = board.piece_at(mv.to_square)
        gain = PIECE_VALUES[victim.piece_type] if victim else 1  # en passant
        attacker = PIECE_VALUES[board.piece_at(mv.from_square).piece_type]
        after = board.copy(stack=False)
        after.push(mv)
        if after.is_attacked_by(after.turn, mv.to_square):
            gain -= attacker
        best = max(best, gain)
    return best


def grade(kind, fen, uci):
    board = chess.Board(fen)
    mv = chess.Move.from_uci(uci)
    victim = board.piece_at(mv.to_square)
    captured = PIECE_VALUES[victim.piece_type] if victim else 0
    board.push(mv)
    if board.is_checkmate():
        return True
    if kind == "mate":
        return False
    lost = best_capture_gain(board)
    if kind == "win":
        return captured - lost >= 3
    return captured - lost > -2


def validate_positions():
    """Every position must have at least one passing and one failing move."""
    for kind, name, fen in POSITIONS:
        results = [grade(kind, fen, mv.uci()) for mv in chess.Board(fen).legal_moves]
        assert any(results) and not all(results), f"bad test position: {name}"


class Evaluator:
    """Implements the evaluator protocol the Rust MCTS expects (features_view + __call__)."""

    def __init__(self, net=None, capacity=64):
        self.net = net
        self.features_view = np.zeros((capacity, NUM_INPUT_PLANES, 8, 8), np.float16)
        self.policy = np.zeros((capacity, POLICY_SIZE), np.float16)
        self.value = np.zeros(capacity, np.float32)

    def __call__(self, n):
        feats = self.features_view[:n].astype(np.float32)
        if self.net is None:
            # Oracle: uniform prior, value = material balance for the side to move.
            # Planes 0-5 are the mover's pieces, 6-11 the opponent's (P, N, B, R, Q, K).
            weights = np.array([1, 3, 3, 5, 9, 0], np.float32)
            mine = (feats[:, 0:6].sum(axis=(2, 3)) * weights).sum(axis=1)
            theirs = (feats[:, 6:12].sum(axis=(2, 3)) * weights).sum(axis=1)
            self.policy[:n] = 1.0 / POLICY_SIZE
            self.value[:n] = np.tanh((mine - theirs) / 5.0)
        else:
            dev = next(self.net.parameters()).device
            with torch.no_grad():
                p, v = self.net(torch.from_numpy(feats).to(dev), output_policy_in_prob=True)
            self.policy[:n] = p.cpu().numpy()
            self.value[:n] = v.float().cpu().numpy().ravel()
        return self.policy, self.value


def load_net(path, device=None, quant_mode="none"):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = torch.load(path, map_location=device, weights_only=False)
    sd = sd.get("model_state_dict", sd)
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    # The architecture is read off the weights: per-block SE layers, policy head type and head widths
    num_filters = sd["initial_conv.weight"].shape[0]
    num_blocks = len({k.split(".")[1] for k in sd if k.startswith("residual_blocks.")})
    se_blocks = {int(k.split(".")[1]) for k in sd if ".se." in k}
    conv_head = "policy_out.weight" in sd
    net = AlphaZeroNet(
        num_residual_blocks=num_blocks,
        num_filters=num_filters,
        se=bool(se_blocks),
        se_blocks=se_blocks,
        quant_mode=quant_mode,
        policy_head="conv" if conv_head else "fc",
        policy_channels=2 if conv_head else sd["policy_conv.weight"].shape[0],
        value_channels=sd["value_conv.weight"].shape[0],
    ).to(device).eval()
    from .quantization import load_weights_compat
    load_weights_compat(net, sd)
    return net


def search_move(mcts, board, sims, evaluator):
    _, actions = mcts.search_with_actions([board], sims, evaluator)
    return get_move_uci_from_index(board, int(actions[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--sims", type=int, nargs="+", default=None)
    parser.add_argument("--max-considered", type=int, default=16)
    parser.add_argument("--puct", action="store_true", help="Use PUCT instead of Gumbel")
    args = parser.parse_args()
    if not args.oracle and not args.checkpoint:
        parser.error("pass --oracle or --checkpoint")

    validate_positions()
    net = None if args.oracle else load_net(args.checkpoint)
    # The oracle has a uniform prior, so every legal move must be considered at the root.
    max_considered = 256 if args.oracle else args.max_considered
    sims_list = args.sims or ([64, 256] if args.oracle else [16, 64, 256])
    mcts = MCTS(use_gumbel=not args.puct, dirichlet_epsilon=0.0,
                max_num_considered_actions=max_considered, gumbel_scale=0.0)
    evaluator = Evaluator(net)

    columns = (["raw net"] if net is not None else []) + [f"{s} sims" for s in sims_list]
    print(f"{'position':38s}" + "".join(f"{c:>12s}" for c in columns))
    totals = np.zeros(len(columns), int)
    for kind, name, fen in POSITIONS:
        board = ChessBoard(fen=fen)
        moves = []
        if net is not None:
            evaluator.features_view[0] = np.asarray(board.to_feature_planes(), np.float16)
            policy, _ = evaluator(1)
            legal = set(board.get_legal_moves())
            ranked = (get_move_uci_from_index(board, int(i)) for i in np.argsort(policy[0])[::-1])
            moves.append(next(m for m in ranked if m in legal))
        moves += [search_move(mcts, board, s, evaluator) for s in sims_list]
        passed = [grade(kind, fen, m) for m in moves]
        totals += passed
        cells = "".join(f"{('ok ' if p else 'X  ') + m:>12s}" for m, p in zip(moves, passed))
        print(f"{kind + ': ' + name:38s}{cells}")
    print(f"{'passed':38s}" + "".join(f"{f'{t}/{len(POSITIONS)}':>12s}" for t in totals))


if __name__ == "__main__":
    main()
