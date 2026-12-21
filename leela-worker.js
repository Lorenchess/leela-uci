// SPDX-License-Identifier: GPL-3.0-or-later
//
// A Leela Chess Zero network in a Web Worker, spoken to in UCI-style text. One
// command per message in, one or more lines per message out.
//
// This file is original code. It reads the network's input and output as the
// network defines them (112 planes in, 1858 moves and win/draw/loss out) and
// shares no code with lc0; the input layout and the move numbering were
// checked against lc0's own output (tools/parity.py). See NOTICE.txt, LICENSE.
//
// It judges no move on the caller's behalf. The caller sends the moves the
// side to move may choose from (`go searchmoves …`) and gets back how likely
// the network finds each, and how it sees the position:
//
//   uci                                   -> id …, uciok
//   isready                               -> info string load <got> <of>, readyok
//   position startpos moves e2e4 e7e5     (or: position fen <six fields> moves …)
//   go searchmoves g1f3 f1c4 d1h5         -> info string policy g1f3:0.41 …
//                                            info string wdl 0.2279 0.5831 0.1890
//                                            bestmove g1f3
//
// The three numbers are win, draw and loss for the side to move. One pass of
// the network; no search.
//
// With a node count the worker also searches (leela-search.js): the first look
// as above, then after every batch of positions
//
//   go nodes 200 movetime 6000 searchmoves …
//                                         -> info string policy …, info string wdl …
//                                            info string search <nodes> <win> <draw> <loss> <move>:<visits>:<score> …
//                                            …
//                                            bestmove g1f3
//   stop                                  ends a search early, at the next batch
//
// <win> <draw> <loss> are the root's, for the side to move; <score> is the
// expected score (win plus half the draws) for the side to move after that move.
'use strict';

const NET = {
  name: 'Leela Chess Zero T1-256x10-distilled (ONNX)',
  file: 'leela-t1-256x10-w16.onnx',
  bytes: 40573009,
  sha256: '35b3127bd931cb9d9c8f230d456013db9cf200008190245054b224cea86be130',
};

// ONNX Runtime Web (MIT), served beside this file, unmodified. A browser with
// WebGPU gets the build that can use it, and falls back to WebAssembly if the
// graphics card will not do; a browser without gets the smaller WebAssembly
// build and nothing else.
const here = (name) => new URL(name, self.location.href).href;
const gpu = Boolean(self.navigator && self.navigator.gpu);
if (gpu) {
  importScripts('ort.webgpu.min.js');
  ort.env.wasm.wasmPaths = {
    mjs: here('ort-wasm-simd-threaded.asyncify.mjs'),
    wasm: here('ort-wasm-simd-threaded.asyncify.wasm'),
  };
} else {
  importScripts('ort.wasm.min.js');
  ort.env.wasm.wasmPaths = here('./');
}
ort.env.wasm.numThreads = 1;
importScripts('leela-chess.js', 'leela-search.js');
const chess = self.LeelaChess;

const HISTORY = 8;
const KINDS = 'pnbrqk';
const START_FIELDS = self.LeelaChess.START_FIELDS;

const say = (line) => postMessage(line);

/** a1 = 0 … h8 = 63. */
const square = (name) =>
  (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97);

// ------------------------------------------------------------------ the moves

/**
 * The network's 1858 outputs: 1792 plain moves (queen lines and knight jumps)
 * by from-square, then to-square; then the queen, rook and bishop promotions of
 * a pawn on the 7th rank, in that order for each from-to pair. A knight
 * promotion uses the plain move's entry; castling is the king taking its own
 * rook. Black's moves are numbered as if the board were turned over.
 */
const PLAIN = new Map();
const PROMOTED = new Map();
(function buildMoves() {
  const pairs = new Set();
  const lines = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
  const jumps = [[1, 2], [2, 1], [-1, 2], [-2, 1], [1, -2], [2, -1], [-1, -2], [-2, -1]];
  for (let from = 0; from < 64; from += 1) {
    const file = from % 8;
    const rank = from >> 3;
    for (const [df, dr] of lines) {
      for (let k = 1; k < 8; k += 1) {
        const f = file + df * k;
        const r = rank + dr * k;
        if (f >= 0 && f < 8 && r >= 0 && r < 8) pairs.add(from * 64 + r * 8 + f);
      }
    }
    for (const [df, dr] of jumps) {
      const f = file + df;
      const r = rank + dr;
      if (f >= 0 && f < 8 && r >= 0 && r < 8) pairs.add(from * 64 + r * 8 + f);
    }
  }
  [...pairs].sort((a, b) => a - b).forEach((pair, i) => PLAIN.set(pair, i));
  if (PLAIN.size !== 1792) throw new Error('move table');
  let next = 1792;
  for (let file = 0; file < 8; file += 1) {
    for (const df of [-1, 0, 1]) {
      if (file + df < 0 || file + df > 7) continue;
      for (const p of 'qrb') {
        PROMOTED.set(`${48 + file}:${56 + file + df}:${p}`, next);
        next += 1;
      }
    }
  }
  if (next !== 1858) throw new Error('promotion table');
})();

/** Where [uci] sits among the 1858, for the side whose turn it is. */
function moveIndex(uci, board) {
  let from = square(uci.slice(0, 2));
  let to = square(uci.slice(2, 4));
  const kind = (board.squares[from] || '').toLowerCase();
  if (kind === 'k' && Math.abs((to % 8) - (from % 8)) === 2) {
    to = from - (from % 8) + (to % 8 === 6 ? 7 : 0);
  }
  if (!board.white) {
    from ^= 56;
    to ^= 56;
  }
  const promotion = uci[4];
  if (promotion && promotion !== 'n') {
    return PROMOTED.get(`${from}:${to}:${promotion}`);
  }
  return PLAIN.get(from * 64 + to);
}

// ------------------------------------------------------------------ the board

/** Two positions are the same for repetition when these match. */
const keyOf = (board) =>
  board.rep || (board.rep = board.squares.map((p) => p || '.').join('') +
    (board.white ? 'w' : 'b') + [...board.castling].sort().join(''));

// ---------------------------------------------------------------- the network

/**
 * The 112 planes: for each of the last eight positions, the mover's pieces
 * then the other side's (pawn, knight, bishop, rook, queen, king) and whether
 * the position had occurred before; then the four castling rights, "Black to
 * move", the 50-move count, zeros, ones. Seen from the side to move, ranks
 * turned over for Black.
 */
function encode(history, standardStart) {
  const data = new Float32Array(112 * 64);
  const now = history[history.length - 1];
  const flip = !now.white;
  const seen = new Set();
  const repeated = history.map((board) => {
    const key = keyOf(board);
    const again = seen.has(key);
    seen.add(key);
    return again;
  });
  for (let step = 0; step < HISTORY; step += 1) {
    let at = history.length - 1 - step;
    if (at < 0) {
      if (standardStart) continue;
      at = 0;
    }
    const board = history[at];
    for (let sq = 0; sq < 64; sq += 1) {
      const piece = board.squares[sq];
      if (!piece) continue;
      const mine = (piece === piece.toUpperCase()) === now.white;
      const plane = step * 13 + (mine ? 0 : 6) + KINDS.indexOf(piece.toLowerCase());
      data[plane * 64 + (flip ? sq ^ 56 : sq)] = 1;
    }
    if (repeated[at]) data.fill(1, (step * 13 + 12) * 64, (step * 13 + 13) * 64);
  }
  const rights = now.white ? ['Q', 'K', 'q', 'k'] : ['q', 'k', 'Q', 'K'];
  rights.forEach((right, i) => {
    if (now.castling.includes(right)) data.fill(1, (104 + i) * 64, (105 + i) * 64);
  });
  if (flip) data.fill(1, 108 * 64, 109 * 64);
  data.fill(now.halfmove, 109 * 64, 110 * 64);
  data.fill(1, 111 * 64, 112 * 64);
  return data;
}

/** The kept copy of the network, in IndexedDB. */
function store(action, key, value) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open('leela-uci', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('files');
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      const deal = db.transaction(
        'files', action === 'get' ? 'readonly' : 'readwrite');
      const files = deal.objectStore('files');
      const request =
        action === 'get' ? files.get(key) : files.put(value, key);
      deal.oncomplete = () => {
        db.close();
        resolve(request.result);
      };
      deal.onerror = deal.onabort = () => {
        db.close();
        reject(deal.error);
      };
    };
  });
}

async function matches(bytes) {
  // Browsers hash only on secure pages; elsewhere the size is what is checked.
  if (!self.crypto || !self.crypto.subtle) return true;
  const digest = await self.crypto.subtle.digest('SHA-256', bytes);
  const hex = Array.from(new Uint8Array(digest),
    (b) => b.toString(16).padStart(2, '0')).join('');
  return hex === NET.sha256;
}

async function netBytes() {
  const key = `${NET.file}:${NET.sha256}`;
  const kept = await store('get', key).catch(() => undefined);
  if (kept && kept.byteLength === NET.bytes) {
    say(`info string load ${NET.bytes} ${NET.bytes}`);
    return new Uint8Array(kept);
  }
  const response = await fetch(NET.file);
  if (!response.ok) throw new Error(`network answered ${response.status}`);
  const bytes = new Uint8Array(NET.bytes);
  const reader = response.body.getReader();
  let got = 0;
  let told = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > NET.bytes) {
      throw new Error('the network is not the expected file');
    }
    bytes.set(value, got);
    got += value.length;
    if (got - told >= 500000 || got === NET.bytes) {
      told = got;
      say(`info string load ${got} ${NET.bytes}`);
    }
  }
  if (got !== NET.bytes || !(await matches(bytes))) {
    throw new Error('the network is not the expected file');
  }
  // A browser that will not keep it downloads it again next time.
  await store('put', key, bytes.buffer).catch(() => {});
  return bytes;
}

let session = null;
let history = [chess.fromFen(START_FIELDS)];
let standardStart = true;

async function load() {
  if (session) return;
  session = await ort.InferenceSession.create(
    await netBytes(), { executionProviders: gpu ? ['webgpu', 'wasm'] : ['wasm'] });
}

function position(words) {
  const moves = words.indexOf('moves');
  const custom = words[1] === 'fen';
  const fields = custom ? words.slice(2, 8) : START_FIELDS;
  standardStart = !custom || fields.join(' ') === START_FIELDS.join(' ');
  const line = [chess.fromFen(fields)];
  for (const uci of moves < 0 ? [] : words.slice(moves + 1)) {
    line.push(chess.after(line[line.length - 1], uci));
  }
  history = line;
}

let stopRequested = false;
let searching = false;

/** How many positions one call of the network is given, at most. */
const BATCH = 4;

/** The moves as the network is asked about them. */
const parseMove = (m) => [chess.square(m.slice(0, 2)), chess.square(m.slice(2, 4)), m[4] || ''];

/**
 * Scores [requests], each { history, moves }, in one call of the network. A
 * result is { logits, wdl }: the network's score for each move, and the chances
 * of a win, a draw and a loss for the side to move.
 */
const spent = { calls: 0, positions: 0, encode: 0, network: 0 };

async function evaluate(requests) {
  const size = requests.length;
  const began = performance.now();
  const data = new Float32Array(size * 112 * 64);
  for (let i = 0; i < size; i += 1) {
    data.set(encode(requests[i].history, standardStart), i * 112 * 64);
  }
  const encoded = performance.now();
  const out = await session.run({
    '/input/planes': new ort.Tensor('float32', data, [size, 112, 8, 8]),
  });
  const policy = out['/output/policy'].data;
  const wdl = out['/output/wdl'].data;
  spent.calls += 1;
  spent.positions += size;
  spent.encode += encoded - began;
  spent.network += performance.now() - encoded;
  return requests.map((r, i) => {
    const board = r.history[r.history.length - 1];
    const logits = r.moves.map((m) => {
      const uci = chess.uciOf(m[0], m[1], m[2]);
      const index = moveIndex(uci, board);
      if (index === undefined) throw new Error(`no place for ${uci}`);
      return policy[i * 1858 + index];
    });
    return { logits, wdl: [wdl[i * 3], wdl[i * 3 + 1], wdl[i * 3 + 2]] };
  });
}

/** The first look: each move's share of the network's liking, and the chances. */
function sayFirstLook(moves, logits, wdl) {
  const top = Math.max(...logits);
  const weights = logits.map((s) => Math.exp(s - top));
  const sum = weights.reduce((a, b) => a + b, 0);
  say('info string policy ' +
    moves.map((m, i) => `${m}:${(weights[i] / sum).toFixed(6)}`).join(' '));
  say(`info string wdl ${wdl[0].toFixed(4)} ${wdl[1].toFixed(4)} ${wdl[2].toFixed(4)}`);
}

function saySearch(snap) {
  const [w, d, l] = snap.wdl || [0, 0, 0];
  say(`info string search ${snap.nodes} ${w.toFixed(4)} ${d.toFixed(4)} ${l.toFixed(4)} ` +
    snap.moves.map((m) =>
      `${m.uci}:${m.n}:${m.score === null ? '-' : m.score.toFixed(4)}`).join(' '));
}

async function go(words) {
  const at = words.indexOf('searchmoves');
  const moves = at < 0 ? [] : words.slice(at + 1);
  if (moves.length === 0) throw new Error('go needs searchmoves');
  const number = (name) => {
    const i = words.indexOf(name);
    return i < 0 ? 0 : Number(words[i + 1]) || 0;
  };
  const nodes = number('nodes');
  stopRequested = false;
  Object.assign(spent, { calls: 0, positions: 0, encode: 0, network: 0 });
  await load();

  // One pass of the network on the position itself: the first look.
  let looked = null;
  const firstLook = async () => {
    const [look] = await evaluate([{ history, moves: moves.map(parseMove) }]);
    looked = look;
    sayFirstLook(moves, look.logits, look.wdl);
    return look;
  };

  if (nodes <= 1) {
    const look = await firstLook();
    say(`bestmove ${moves[look.logits.indexOf(Math.max(...look.logits))]}`);
    return;
  }

  searching = true;
  let result;
  try {
    result = await self.LeelaSearch.search({
      history,
      rootMoves: moves,
      options: { nodes, movetime: number('movetime'), batch: number('batch') || BATCH },
      shouldStop: () => stopRequested,
      evaluate: async (requests) => {
        const results = await evaluate(requests);
        if (!looked) {
          looked = results[0];
          sayFirstLook(requests[0].moves.map((m) => chess.uciOf(m[0], m[1], m[2])),
            results[0].logits, results[0].wdl);
        }
        return results;
      },
      onUpdate: (snap, first) => {
        if (!first) saySearch(snap);
      },
    });
  } catch (error) {
    // The two sets of rules disagreeing is the one thing a search can add to
    // a first look; the first look still stands.
    if (looked || !/rules disagree/.test(String(error && error.message))) throw error;
  } finally {
    searching = false;
  }
  // A position the search takes for over (a draw by the 50-move rule, say) never
  // reached the network.
  if (!looked) await firstLook();
  if (!result || result.nodes === 0) {
    say(`bestmove ${moves[looked.logits.indexOf(Math.max(...looked.logits))]}`);
    return;
  }
  saySearch(result);
  say(`info string cost ${spent.calls} ${spent.positions} ${spent.encode.toFixed(0)} ${spent.network.toFixed(0)}`);
  say(`bestmove ${result.best || moves[0]}`);
}

async function command(line) {
  const words = line.split(/\s+/);
  switch (words[0]) {
    case 'uci':
      say(`id name ${NET.name}`);
      say('id author the Leela Chess Zero contributors (network); LorenChess (worker)');
      say('uciok');
      break;
    case 'isready':
      await load();
      say('readyok');
      break;
    case 'ucinewgame':
      history = [chess.fromFen(START_FIELDS)];
      standardStart = true;
      break;
    case 'position':
      position(words);
      break;
    case 'go':
      await go(words);
      break;
    default:
      // Options meant for other programs (a rating, say) are not for this one.
      break;
  }
}

let queue = Promise.resolve();
onmessage = (event) => {
  const line = String(event.data).trim();
  if (line === 'quit') {
    close();
    return;
  }
  if (line === 'stop') {
    // Not queued behind the search it is meant to end. With none running there
    // is nothing to end, and a later search must not hear it.
    if (searching) stopRequested = true;
    return;
  }
  queue = queue.then(() => command(line)).catch((error) => {
    const why = String((error && error.message) || error).replace(/\s+/g, ' ');
    say(`info string error ${why}`);
  });
};
