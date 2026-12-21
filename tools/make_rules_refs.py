"""Reference answers for leela-chess.js from python-chess: for many positions the
legal moves and how the game stands, and perft counts.

  python -I -B make_rules_refs.py <folder with mixed-*.json puzzle packs> <out.json> [seed]
"""
import json
import random
import sys
from pathlib import Path

import chess

packs = Path(sys.argv[1])
out = sys.argv[2]
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 20261221)


def standing(board):
    if board.is_checkmate():
        return "mate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient"
    if board.halfmove_clock >= 100:
        return "fifty"
    return None


def castling_as_two_steps(board, move):
    return move.uci()  # python-chess prints standard castling as the king's two-step move


def entry(board):
    return {
        "fen": board.fen(en_passant="fen"),
        "legal": sorted(m.uci() for m in board.legal_moves),
        "status": standing(board),
    }


cases = []
# real positions: puzzle starts and the position after the first move
fens = []
for pack in sorted(packs.glob("mixed-*.json")):
    for p in json.load(open(pack, encoding="utf-8"))["puzzles"]:
        fens.append((p[1], p[2].split()))
for fen, moves in rng.sample(fens, 2500):
    b = chess.Board(fen)
    cases.append(entry(b))
    b.push_uci(moves[0])
    cases.append(entry(b))
# random games, with a lean towards captures, promotions and castling
for _ in range(300):
    b = chess.Board()
    for _ in range(rng.randint(20, 160)):
        legal = list(b.legal_moves)
        if not legal:
            break
        special = [m for m in legal if b.is_capture(m) or m.promotion or b.is_castling(m)]
        m = rng.choice(special) if special and rng.random() < 0.45 else rng.choice(legal)
        b.push(m)
        if rng.random() < 0.08:
            cases.append(entry(b))
# the classic perft positions
perft = []
for fen, depth in [
    (chess.STARTING_FEN, 4),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 3),
    ("8/P6k/8/8/8/8/p6K/8 w - - 0 1", 4),
    ("4k3/8/8/2pP4/8/8/8/4K3 w - c6 0 1", 3),
]:
    b = chess.Board(fen)

    def count(board, d):
        if d == 0:
            return 1
        if d == 1:
            return board.legal_moves.count()
        n = 0
        for m in list(board.legal_moves):
            board.push(m)
            n += count(board, d - 1)
            board.pop()
        return n

    perft.append({"fen": fen, "depth": depth, "nodes": count(b, depth)})
json.dump({"cases": cases, "perft": perft}, open(out, "w"))
print(len(cases), "positions,", len(perft), "perft cases")
