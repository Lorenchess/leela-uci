"""The puzzles of a strength run, as the browser harness wants them: the position,
the legal moves, and the moves that count as right (the puzzle's own, or any mate).

  python -I -B make_puzzle_refs.py <results-strength.json> <out.json>
"""
import json
import sys

import chess

rows = json.load(open(sys.argv[1], encoding="utf-8"))
out = []
for r in rows:
    b = chess.Board(r["fen"])
    legal = [m.uci() for m in b.legal_moves]
    accept = [r["expected"]]
    for m in b.legal_moves:
        b.push(m)
        if b.is_checkmate():
            accept.append(m.uci())
        b.pop()
    out.append({"id": r["id"], "band": r["band"], "fen": r["fen"], "moves": legal,
                "accept": sorted(set(accept))})
json.dump(out, open(sys.argv[2], "w"))
print(len(out), "puzzles")
