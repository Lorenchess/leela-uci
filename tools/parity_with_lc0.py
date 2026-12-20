"""Leela T1-256x10 (ONNX) against lc0 itself, on the raw network output.

Run (venv python with python-chess, numpy, onnxruntime):
  python -I -B parity.py <root> <onnx file> <count> <out.json> [seed]

Reference: lc0 at one node, temperature 1, so its printed P is the plain softmax
of the policy over the legal moves, and its WDL is the root evaluation.
Ours: the 112-plane classical input built here, the 1858-move table built here.
"""
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import chess
import numpy as np
import onnxruntime as ort

ROOT = Path(sys.argv[1])
ONNX = sys.argv[2]
COUNT = int(sys.argv[3])
OUT = sys.argv[4]
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 20261220

LC0 = ROOT / "downloads" / "lc0" / "lc0.exe"
NET = ROOT / "downloads" / "net" / "t1-256x10-distilled-swa-2432500.pb.gz"

# ---------------------------------------------------------------- policy table


def square(name):
    return chess.parse_square(name)


def build_table():
    """The 1858 outputs, as the data showed them to be (checked against lc0).

    1792 plain from-to moves (queen lines and knight jumps), sorted by from-square
    then to-square (a1, b1 ... h1, a2 ...). A knight promotion uses the plain
    move's entry. The last 66 are the queen, rook and bishop promotions of a
    pawn on the 7th rank, in that order for each from-to pair.
    """
    names = set()
    for s in range(64):
        f, r = chess.square_file(s), chess.square_rank(s)
        for df, dr in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
            for k in range(1, 8):
                nf, nr = f + df * k, r + dr * k
                if 0 <= nf < 8 and 0 <= nr < 8:
                    names.add(chess.square_name(s) + chess.square_name(chess.square(nf, nr)))
        for df, dr in [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]:
            nf, nr = f + df, r + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                names.add(chess.square_name(s) + chess.square_name(chess.square(nf, nr)))
    plain = sorted(names, key=lambda n: (square(n[0:2]), square(n[2:4])))
    assert len(plain) == 1792, len(plain)
    table = {n: i for i, n in enumerate(plain)}
    promos = []
    for f in range(8):
        for df in (-1, 0, 1):
            if 0 <= f + df < 8:
                base = chess.square_name(chess.square(f, 6)) + chess.square_name(chess.square(f + df, 7))
                promos += [base + p for p in "qrb"]
    for i, n in enumerate(promos):
        table[n] = 1792 + i
    assert len(table) == 1858 and max(table.values()) == 1857
    return table


INDEX = build_table()


def mirror_name(name):
    """Rank flip (what the network sees when Black is to move)."""
    out = ""
    for sq in (name[0:2], name[2:4]):
        out += sq[0] + str(9 - int(sq[1]))
    return out + name[4:]


def policy_index(move, black, board=None):
    name = move.uci()
    if board is not None and board.is_castling(move):
        # the network numbers castling as the king taking its own rook
        rook = chess.square(7 if board.is_kingside_castling(move) else 0, chess.square_rank(move.from_square))
        name = chess.square_name(move.from_square) + chess.square_name(rook)
    if move.promotion == chess.KNIGHT:
        name = name[:4]
    if black:
        name = mirror_name(name)
    return INDEX[name]


# --------------------------------------------------------------------- planes

PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def piece_planes(board, us, flip):
    """12 planes: ours then theirs, each a 64-vector, rank 1 first."""
    planes = np.zeros((12, 64), dtype=np.float32)
    for k, colour in enumerate((us, not us)):
        for j, piece in enumerate(PIECES):
            for sq in board.pieces(piece, colour):
                r, f = chess.square_rank(sq), chess.square_file(sq)
                if flip:
                    r = 7 - r
                planes[k * 6 + j, r * 8 + f] = 1.0
    return planes


def encode(root_board, moves):
    """root_board: position the game started from; moves: moves played after it."""
    boards = [root_board.copy()]
    for m in moves:
        b = boards[-1].copy()
        b.push(m)
        boards.append(b)
    cur = boards[-1]
    us = cur.turn
    flip = us == chess.BLACK
    standard_start = root_board.fen() == chess.STARTING_FEN
    x = np.zeros((112, 64), dtype=np.float32)
    for t in range(8):
        idx = len(boards) - 1 - t
        if idx < 0:
            if standard_start:
                continue
            idx = 0
        past = boards[idx]
        x[t * 13: t * 13 + 12] = piece_planes(past, us, flip)
        # repetition: has this position occurred earlier in the game
        key = past._transposition_key()
        if any(boards[j]._transposition_key() == key for j in range(idx)):
            x[t * 13 + 12] = 1.0
    them = not us
    x[104] = 1.0 if cur.has_queenside_castling_rights(us) else 0.0
    x[105] = 1.0 if cur.has_kingside_castling_rights(us) else 0.0
    x[106] = 1.0 if cur.has_queenside_castling_rights(them) else 0.0
    x[107] = 1.0 if cur.has_kingside_castling_rights(them) else 0.0
    x[108] = 1.0 if flip else 0.0
    x[109] = float(cur.halfmove_clock)
    x[111] = 1.0
    return x.reshape(1, 112, 8, 8), cur


# ------------------------------------------------------------------ reference


class Lc0:
    def __init__(self):
        self.p = subprocess.Popen(
            [str(LC0)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=str(LC0.parent))
        self.send("uci")
        self.until("uciok")
        for name, value in [("WeightsFile", str(NET)), ("Backend", "blas"), ("Threads", "1"),
                            ("MinibatchSize", "1"), ("VerboseMoveStats", "true"),
                            ("UCI_ShowWDL", "true"), ("PolicyTemperature", "1.0"),
                            ("SmartPruningFactor", "0"), ("Temperature", "0")]:
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.until("readyok")

    def send(self, text):
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def until(self, token):
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("lc0 closed")
            lines.append(line.rstrip())
            if line.startswith(token):
                return lines

    def look(self, position):
        self.send(f"position {position}")
        self.send("go nodes 1")
        lines = self.until("bestmove")
        policy, wdl = {}, None
        for line in lines:
            m = re.match(r"info string (\S+)\s+\(\s*\d+\s*\).*\(P:\s*([\d.]+)%\)", line)
            if m:
                policy[m.group(1)] = float(m.group(2)) / 100
            m = re.search(r"wdl (\d+) (\d+) (\d+)", line)
            if m:
                wdl = [int(m.group(i)) / 1000 for i in (1, 2, 3)]
        return policy, wdl

    def close(self):
        self.send("quit")
        self.p.wait(timeout=20)


# ----------------------------------------------------------------------- main


def make_positions():
    rng = random.Random(SEED)
    cases = []
    fixed = [
        (None, "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8 e2e4 c7c5 g1f3 d7d6 d2d4"),
        ("4k3/8/8/8/8/8/p6K/8 b - - 0 1", ""),
        ("8/P6k/8/8/8/8/7K/8 w - - 0 1", "h2g3 h7g6"),
        ("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 4 8", ""),
    ]
    for fen, moves in fixed:
        root = chess.Board(fen) if fen else chess.Board()
        mv = []
        b = root.copy()
        for u in moves.split():
            m = chess.Move.from_uci(u)
            b.push(m)
            mv.append(m)
        cases.append((root, mv))
    while len(cases) < COUNT:
        b = chess.Board()
        mv = []
        for _ in range(rng.randint(0, 90)):
            if b.is_game_over():
                break
            m = rng.choice(list(b.legal_moves))
            b.push(m)
            mv.append(m)
        if not b.is_game_over():
            cases.append((chess.Board(), mv))
    return cases[:COUNT]


def softmax(v):
    e = np.exp(v - v.max())
    return e / e.sum()


def main():
    session = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    f16 = "float16" in session.get_inputs()[0].type
    lc0 = Lc0()
    cases = make_positions()
    rows, times = [], []
    same_first = 0
    worst_p, worst_wdl = 0.0, 0.0
    wdl_diffs = []
    bad = []
    for n, (root, moves) in enumerate(cases):
        x, cur = encode(root, moves)
        position = ("startpos" if root.fen() == chess.STARTING_FEN else "fen " + root.fen())
        if moves:
            position += " moves " + " ".join(m.uci() for m in moves)
        ref_p, ref_wdl = lc0.look(position)
        t = time.perf_counter()
        out = session.run(None, {"/input/planes": x.astype(np.float16 if f16 else np.float32)})
        times.append(time.perf_counter() - t)
        logits = np.asarray(out[0][0], dtype=np.float32)
        wdl = np.asarray(out[1][0], dtype=np.float32)
        legal = list(cur.legal_moves)
        black = cur.turn == chess.BLACK
        ids = [policy_index(m, black, cur) for m in legal]
        probs = softmax(logits[ids])
        mine = {m.uci(): float(p) for m, p in zip(legal, probs)}
        # lc0 names a castling move as the king taking its own rook
        for m in legal:
            if cur.is_castling(m):
                rook = chess.square_name(chess.square(7 if cur.is_kingside_castling(m) else 0, chess.square_rank(m.from_square)))
                key = chess.square_name(m.from_square) + rook
                if key in ref_p:
                    ref_p[m.uci()] = ref_p.pop(key)
        missing = [u for u in mine if u not in ref_p]
        if missing or not ref_p:
            bad.append((n, position, "moves missing in lc0 output", missing[:3]))
            continue
        # lc0 prints P to two decimals of a percent, so compare to 1e-4
        diff = max(abs(mine[u] - ref_p[u]) for u in mine)
        top_mine = max(mine, key=mine.get)
        top_ref = max(ref_p, key=ref_p.get)
        same_first += top_mine == top_ref
        worst_p = max(worst_p, diff)
        if ref_wdl:
            # the network's wdl output may be probabilities or logits
            w = wdl if abs(float(wdl.sum()) - 1) < 1e-2 else softmax(wdl)
            d = max(abs(float(w[i]) - ref_wdl[i]) for i in range(3))
            wdl_diffs.append(d)
            worst_wdl = max(worst_wdl, d)
        rows.append({"position": position, "p_diff": diff, "same_first": top_mine == top_ref})
        if diff > 2e-3:
            bad.append((n, position, "policy differs", round(diff, 4)))
    lc0.close()
    ok = len(rows)
    report = {
        "onnx": Path(ONNX).name, "positions": len(cases), "compared": ok,
        "same_first_move": f"{same_first}/{ok}",
        "largest_policy_difference": round(worst_p, 6),
        "largest_wdl_difference": round(worst_wdl, 4),
        "wdl_difference_median": round(float(np.median(wdl_diffs)), 4),
        "wdl_positions_over_0.004": int(sum(d > 0.004 for d in wdl_diffs)),
        "onnxruntime_cpu_ms_per_position_median": round(1000 * float(np.median(times)), 1),
        "problems": bad[:10], "problem_count": len(bad),
    }
    Path(OUT).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


main()
