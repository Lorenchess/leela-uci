"""Reference answers for the JavaScript worker: for each position, the legal
moves and the network's share for each (softmax over the legal moves), and the
win/draw/loss, from the Python encoder that matched lc0.
  python -I -B make_worker_refs.py <root> <f32 onnx> <count> <out.json>
"""
import json, sys
WANT, OUTFILE = int(sys.argv[3]), sys.argv[4]
sys.argv = ["x", sys.argv[1], sys.argv[2], str(int(sys.argv[3])), "x.json", "20261222", "rbn"]
src = open("parity_with_lc0.py", encoding="utf-8").read().replace("\nmain()\n", "\n")
exec(compile(src, "parity_with_lc0.py", "exec"))
sys.path.insert(0, ".")
session = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
cases = make_positions()
extra = [
    # castling both ways, then rights lost by rook and king moves
    ("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 4 8", ""),
    ("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 4 8", "a1b1 a8b8"),
    ("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R b KQkq - 4 8", ""),
    # promotions, both colours, with captures
    ("1n1n3k/PPP5/8/8/8/8/5ppp/K1N1N3 w - - 0 1", ""),
    ("1n1n3k/PPP5/8/8/8/8/5ppp/K1N1N3 b - - 0 1", ""),
    ("r1b1k3/1P1P4/8/8/8/8/1p1p4/R1B1K3 w - - 0 1", ""),
    # en passant available, and a position that repeats
    ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", ""),
    (None, "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8"),
    (None, "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1 f8c5 d2d3 d7d6 c1g5 h7h6"),
]
for fen, moves in extra:
    root = chess.Board(fen) if fen else chess.Board()
    mv, b = [], root.copy()
    for u in moves.split():
        m = chess.Move.from_uci(u); b.push(m); mv.append(m)
    cases.append((root, mv))
out = []
for root, moves in cases:
    x, cur = encode(root, moves)
    o = session.run(None, {"/input/planes": x})
    legal = list(cur.legal_moves)
    if not legal:
        continue
    black = cur.turn == chess.BLACK
    probs = softmax(np.asarray(o[0][0], dtype=np.float64)[[policy_index(m, black, cur) for m in legal]])
    # the worker is told castling as the king's two-square move
    names = [m.uci() for m in legal]
    position = ("startpos" if root.fen() == chess.STARTING_FEN else "fen " + root.fen())
    if moves:
        position += " moves " + " ".join(m.uci() for m in moves)
    out.append({"position": position, "moves": names, "shares": [round(float(p), 6) for p in probs],
                "wdl": [round(float(v), 4) for v in o[1][0]]})
json.dump(out, open(OUTFILE, "w"))
print(len(out), "positions written")
