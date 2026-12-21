// SPDX-License-Identifier: GPL-3.0-or-later
//
// A short Monte Carlo tree search over a policy-and-value network, for
// leela-worker.js. Original code, written from the published description of
// the method (a tree of positions grown one leaf at a time, each leaf scored
// by one pass of the network, moves chosen by prior and value with PUCT); it
// shares no code with lc0.
//
// Leaves are gathered in batches with a virtual loss on the way down, so that
// one call of the network scores many positions at once.
//
// Values are [win, draw, loss] for the side to move in a position. A node
// keeps the sums of the values of its visits, so its average is its own side's
// view; the parent sees it turned round.
//
// Plain script: in a worker it is loaded with importScripts and defines
// `LeelaSearch`; under Node it is `require`d.
(function (root) {
  'use strict';

  const chess = typeof module !== 'undefined' && module.exports
    ? require('./leela-chess.js') : root.LeelaChess;

  const DEFAULTS = {
    nodes: 200,
    movetime: 0,        // milliseconds; 0 = no limit
    batch: 16,
    cpuct: 1.745,       // how much the prior steers an unvisited move
    fpu: 0.33,          // how much an unvisited move is doubted
    temperature: 1.359, // softens the network's move shares
    show: 6,            // moves reported
  };

  const key = (board) => board.key || (board.key = chess.keyOf(board));

  /**
   * Runs a search.
   *
   * @param {object} o
   *   history     boards of the game so far, the last one being the position
   *   evaluate    async (requests) => results; a request is
   *               { history, moves } with moves [[from, to, promo]]; a result
   *               is { logits (one per move), wdl: [win, draw, loss] } for the
   *               side to move
   *   rootMoves   optional list of uci strings the root may play
   *   options     overrides of DEFAULTS
   *   onUpdate    called with a snapshot after every batch
   *   shouldStop  returns true to end the search early
   * @returns the last snapshot
   */
  async function search(o) {
    const cfg = Object.assign({}, DEFAULTS, o.options || {});
    const history = o.history;
    const rootBoard = history[history.length - 1];
    const seen = new Map();
    for (const b of history) seen.set(key(b), (seen.get(key(b)) || 0) + 1);

    function makeNode(board, parent, legal) {
      const status = chess.status(board, legal);
      const node = {
        board, parent, legal, n: 0, vl: 0, sw: 0, sd: 0, sl: 0,
        visitedPrior: 0, children: null, terminal: null, pending: false,
      };
      if (status === 'mate') node.terminal = [0, 0, 1];
      else if (status) node.terminal = [0, 1, 0];
      else if (parent) {
        // A position that comes again within the search is a draw, and so is
        // a third time over the whole game.
        const k = key(board);
        let again = false;
        for (let p = parent; p; p = p.parent) {
          if (key(p.board) === k) {
            again = true;
            break;
          }
        }
        if (again || (seen.get(k) || 0) >= 2) node.terminal = [0, 1, 0];
      }
      return node;
    }

    /** Walks from the root to a leaf by the best score, with a virtual loss on each node. */
    function descend(top) {
      const path = [top];
      let node = top;
      while (node.children) {
        const child = pick(node, cfg);
        if (!child.node) {
          const board = chess.makeMove(node.board, child.from, child.to, child.promo);
          child.node = makeNode(board, node, chess.legalMoves(board));
          node.visitedPrior += child.prior;
        }
        node = child.node;
        node.vl += 1;
        path.push(node);
      }
      return path;
    }

    const rootLegal = chess.legalMoves(rootBoard);
    const top = makeNode(rootBoard, null, rootLegal);
    let rootMoves = rootLegal;
    if (o.rootMoves) {
      const allowed = new Set(o.rootMoves);
      const names = new Set(rootLegal.map((m) => chess.uciOf(m[0], m[1], m[2])));
      for (const uci of allowed) {
        if (!names.has(uci)) throw new Error(`the rules disagree about ${uci}`);
      }
      rootMoves = rootLegal.filter((m) => allowed.has(chess.uciOf(m[0], m[1], m[2])));
    }
    if (top.terminal || rootMoves.length === 0) return snapshot(top, cfg);

    // The first look: the network on the root alone.
    const first = (await o.evaluate([{ history, moves: rootMoves }]))[0];
    expand(top, rootMoves, first.logits, cfg);
    back([top], first.wdl);
    const started = Date.now();
    if (o.onUpdate) o.onUpdate(snapshot(top, cfg), true);

    while (top.n < cfg.nodes) {
      if (o.shouldStop && o.shouldStop()) break;
      if (cfg.movetime && Date.now() - started >= cfg.movetime) break;
      const leaves = [];
      let scored = 0; // visits this round that need no network, terminal positions
      for (let tries = 0; leaves.length < cfg.batch && tries < cfg.batch * 3 &&
        top.n + leaves.length < cfg.nodes; tries += 1) {
        const path = descend(top);
        const leaf = path[path.length - 1];
        if (leaf.terminal) {
          back(path, leaf.terminal);
          scored += 1;
        } else if (leaf.pending) {
          // Another leaf of this round is already waiting there.
          for (let i = 1; i < path.length; i += 1) path[i].vl -= 1;
          break;
        } else {
          leaf.pending = true;
          leaves.push(path);
        }
      }
      if (leaves.length > 0) {
        const results = await o.evaluate(leaves.map((path) => ({
          history: history.concat(path.slice(1).map((node) => node.board)),
          moves: path[path.length - 1].legal,
        })));
        leaves.forEach((path, i) => {
          const leaf = path[path.length - 1];
          expand(leaf, leaf.legal, results[i].logits, cfg);
          leaf.pending = false;
          back(path, results[i].wdl);
        });
      } else if (scored === 0) {
        break; // nothing left to visit
      }
      if (o.onUpdate) o.onUpdate(snapshot(top, cfg), false);
    }
    return snapshot(top, cfg);
  }

  /** The children of [node], their shares softened from the network's [logits]. */
  function expand(node, moves, logits, cfg) {
    let top = -Infinity;
    for (const l of logits) if (l > top) top = l;
    const weights = Array.from(logits, (l) => Math.exp((l - top) / cfg.temperature));
    const sum = weights.reduce((a, b) => a + b, 0);
    node.children = moves.map((m, i) => ({
      from: m[0], to: m[1], promo: m[2], prior: weights[i] / sum, node: null,
    }));
  }

  /** The child of [node] with the best score: its value for the mover plus an urge to try it. */
  function pick(node, cfg) {
    const visits = node.n + node.vl;
    const scale = cfg.cpuct * Math.sqrt(Math.max(1, visits - 1));
    const here = node.n > 0 ? (node.sw - node.sl) / node.n : 0;
    // An unvisited move is judged a little worse than the position, the more so
    // the more of the prior has already been tried.
    const unseen = here - cfg.fpu * Math.sqrt(node.visitedPrior);
    let best = null;
    let bestScore = -Infinity;
    for (const c of node.children) {
      const m = c.node;
      const count = m ? m.n + m.vl : 0;
      // A virtual loss counts as a win for the side that did not choose it.
      const q = count > 0 ? -((m.sw + m.vl - m.sl) / count) : unseen;
      const score = q + scale * c.prior / (1 + count);
      if (score > bestScore) {
        bestScore = score;
        best = c;
      }
    }
    return best;
  }

  /** Adds [value] for the side to move at the leaf up the path, and lifts the virtual loss. */
  function back(path, value) {
    let [w, d, l] = value;
    for (let i = path.length - 1; i >= 0; i -= 1) {
      const node = path[i];
      node.n += 1;
      if (i > 0) node.vl -= 1;
      node.sw += w;
      node.sd += d;
      node.sl += l;
      [w, l] = [l, w];
    }
  }

  /** How the search stands: the root's chances and each move's visits and score. */
  function snapshot(top, cfg) {
    const n = Math.max(top.n, 1);
    const moves = [];
    if (top.children) {
      for (const c of top.children) {
        const m = c.node;
        const visits = m ? m.n : 0;
        moves.push({
          uci: chess.uciOf(c.from, c.to, c.promo),
          n: visits,
          prior: c.prior,
          // The expected score of the move for the side to move at the root.
          score: visits > 0 ? (m.sl + m.sd / 2) / visits : null,
        });
      }
      moves.sort((a, b) => b.n - a.n || b.prior - a.prior);
    }
    return {
      nodes: top.n,
      wdl: top.n > 0 ? [top.sw / n, top.sd / n, top.sl / n] : null,
      terminal: top.terminal,
      moves: moves.slice(0, cfg.show),
      best: moves.length ? moves[0].uci : null,
    };
  }

  const api = { search, DEFAULTS };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.LeelaSearch = api;
})(typeof self !== 'undefined' ? self : this);
