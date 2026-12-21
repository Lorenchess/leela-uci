// Checks leela-chess.js against python-chess answers made by make_rules_refs.py.
//   node check_rules.js <refs.json>
'use strict';
const fs = require('fs');
const path = require('path');
const chess = require(path.join(__dirname, '..', 'leela-chess.js'));

const refs = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
let bad = 0;
const show = (what) => { bad += 1; if (bad <= 8) console.log(what); };

for (const c of refs.cases) {
  const board = chess.fromFen(c.fen.split(' '));
  const legal = chess.legalMoves(board);
  const got = legal.map((m) => chess.uciOf(m[0], m[1], m[2])).sort();
  if (got.join(' ') !== c.legal.join(' ')) {
    show(`moves differ at ${c.fen}\n  ours   ${got.join(' ')}\n  theirs ${c.legal.join(' ')}`);
    continue;
  }
  const status = chess.status(board, legal);
  if (status !== c.status) show(`status ${status} vs ${c.status} at ${c.fen}`);
}
let t = Date.now();
for (const p of refs.perft) {
  const nodes = chess.perft(chess.fromFen(p.fen.split(' ')), p.depth);
  if (nodes !== p.nodes) show(`perft ${p.depth} ${nodes} vs ${p.nodes} at ${p.fen}`);
}
console.log(`${refs.cases.length} positions, ${refs.perft.length} perft cases, ${bad} differences, perft ${Date.now() - t} ms`);
process.exit(bad ? 1 : 0);
