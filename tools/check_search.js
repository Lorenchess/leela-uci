// Runs leela-search.js against a stand-in network (random shares, a material count
// for the value) to check its bookkeeping: node counts, no crash, mates found.
//   node check_search.js
'use strict';
const path = require('path');
const chess = require(path.join(__dirname, '..', 'leela-chess.js'));
const { search } = require(path.join(__dirname, '..', 'leela-search.js'));

const VALUE = { p: 1, n: 3, b: 3, r: 5, q: 9 };
let calls = 0;
let evaluated = 0;
async function evaluate(requests) {
  calls += 1;
  evaluated += requests.length;
  return requests.map((r) => {
    const board = r.history[r.history.length - 1];
    let me = 0;
    for (const p of board.squares) {
      if (!p || p.toLowerCase() === 'k') continue;
      const v = VALUE[p.toLowerCase()];
      me += (p === p.toUpperCase()) === board.white ? v : -v;
    }
    const win = 1 / (1 + Math.exp(-me / 3));
    // The stand-in likes captures and the move f3f7, so that a mate can be reached.
    const logits = r.moves.map((m) => Math.random() + (m[1] === 53 && m[0] === 21 ? 2 : 0));
    return { logits, wdl: [win * 0.8, 0.2, (1 - win) * 0.8] };
  });
}
const history = (fen, moves = []) => {
  const h = [chess.fromFen(fen.split(' '))];
  for (const m of moves) h.push(chess.after(h[h.length - 1], m));
  return h;
};
(async () => {
  let failed = 0;
  const check = (ok, what) => { if (!ok) { failed += 1; console.log('FAIL', what); } };

  let t = Date.now();
  let snap = await search({ history: history('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'), evaluate, options: { nodes: 400 } });
  console.log(`start position, 400 nodes: ${snap.nodes} visits, ${calls} network calls (${evaluated} positions), ${Date.now() - t} ms without a network`);
  check(snap.nodes === 400, 'start: node budget');
  check(evaluated <= 400, 'start: positions scored');
  const visits = snap.moves.reduce((a, m) => a + m.n, 0);
  check(visits <= 399, 'start: root visits add up');

  // mate in one: Qh5xf7#
  snap = await search({ history: history('rnbqkbnr/pppp1ppp/8/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 3'), evaluate, options: { nodes: 100 } });
  check(snap.best === 'f3f7', `mate in one found (${snap.best})`);
  // game over positions
  snap = await search({ history: history('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1'), evaluate });
  check(snap.terminal && snap.terminal[1] === 1 && snap.best === null, 'stalemate root');
  snap = await search({ history: history('7k/6Q1/6K1/8/8/8/8/8 b - - 0 1'), evaluate });
  check(snap.terminal && snap.terminal[2] === 1, 'checkmated root');
  // a single legal move still searches
  snap = await search({ history: history('7k/8/5Q2/8/8/8/8/K6R b - - 0 1'), evaluate, options: { nodes: 30 } });
  check(snap.nodes === 30 || snap.terminal, 'single move');
  // root moves restricted
  snap = await search({ history: history('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'), evaluate, rootMoves: ['e2e4', 'd2d4'], options: { nodes: 60 } });
  check(snap.moves.length === 2 && snap.moves.every((m) => m.uci === 'e2e4' || m.uci === 'd2d4'), 'restricted root');
  // a root that disagrees with the rules is refused
  let refused = false;
  try { await search({ history: history('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'), evaluate, rootMoves: ['e2e5'] }); } catch (e) { refused = true; }
  check(refused, 'illegal root move refused');
  // stop request
  let n = 0;
  snap = await search({ history: history('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'), evaluate, options: { nodes: 5000 }, shouldStop: () => (n += 1) > 3 });
  check(snap.nodes < 5000 && snap.nodes > 1, `stop request (${snap.nodes})`);
  // pure speed of the tree, 3000 nodes in a busy middlegame
  t = Date.now();
  snap = await search({ history: history('r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1'), evaluate, options: { nodes: 3000 } });
  console.log(`kiwipete, 3000 nodes: ${snap.nodes} visits, ${Date.now() - t} ms without a network`);
  console.log(failed ? `${failed} FAILED` : 'all checks passed');
  process.exit(failed ? 1 : 0);
})();
