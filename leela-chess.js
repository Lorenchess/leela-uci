// SPDX-License-Identifier: GPL-3.0-or-later
//
// The rules of chess for the search in leela-worker.js: positions, legal
// moves, and when a game is over. Original code, no part of lc0.
//
// A position is { squares, white, castling, ep, halfmove }:
//   squares   64 entries, a1 = 0 ... h8 = 63, 'PNBRQK' white, 'pnbrqk' black,
//             null for empty
//   white     whose turn it is
//   castling  the rights that remain, from 'KQkq'
//   ep        the square a pawn just passed over with a two-step move, or -1
//   halfmove  moves since a pawn move or a capture
//
// Plain script: in a worker it is loaded with importScripts and defines
// `LeelaChess`; under Node it is `require`d.
(function (root) {
  'use strict';

  const START_FIELDS = [
    'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR', 'w', 'KQkq', '-', '0', '1',
  ];

  /** a1 = 0 ... h8 = 63. */
  const square = (name) =>
    (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97);
  const nameOf = (sq) =>
    String.fromCharCode(97 + (sq & 7)) + String.fromCharCode(49 + (sq >> 3));

  function fromFen(fields) {
    const squares = new Array(64).fill(null);
    let rank = 7;
    let file = 0;
    for (const c of fields[0]) {
      if (c === '/') {
        rank -= 1;
        file = 0;
      } else if (c >= '1' && c <= '8') {
        file += Number(c);
      } else {
        squares[rank * 8 + file] = c;
        file += 1;
      }
    }
    return {
      squares,
      white: fields[1] !== 'b',
      castling: fields[2] && fields[2] !== '-' ? fields[2] : '',
      ep: fields[3] && fields[3] !== '-' ? square(fields[3]) : -1,
      halfmove: Number(fields[4]) || 0,
    };
  }

  const isWhitePiece = (p) => p === p.toUpperCase();

  const KNIGHT = [[1, 2], [2, 1], [-1, 2], [-2, 1], [1, -2], [2, -1], [-1, -2], [-2, -1]];
  const KING = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
  const DIAGONAL = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
  const STRAIGHT = [[1, 0], [-1, 0], [0, 1], [0, -1]];

  /** Whether [by] (true = White) attacks [sq]. */
  function attacked(squares, sq, by) {
    const file = sq & 7;
    const rank = sq >> 3;
    // Pawns attack diagonally forward: a white pawn sits one rank below.
    const pawnRank = by ? rank - 1 : rank + 1;
    if (pawnRank >= 0 && pawnRank < 8) {
      const pawn = by ? 'P' : 'p';
      if (file > 0 && squares[pawnRank * 8 + file - 1] === pawn) return true;
      if (file < 7 && squares[pawnRank * 8 + file + 1] === pawn) return true;
    }
    const knight = by ? 'N' : 'n';
    for (const [df, dr] of KNIGHT) {
      const f = file + df;
      const r = rank + dr;
      if (f >= 0 && f < 8 && r >= 0 && r < 8 && squares[r * 8 + f] === knight) {
        return true;
      }
    }
    const king = by ? 'K' : 'k';
    for (const [df, dr] of KING) {
      const f = file + df;
      const r = rank + dr;
      if (f >= 0 && f < 8 && r >= 0 && r < 8 && squares[r * 8 + f] === king) {
        return true;
      }
    }
    const queen = by ? 'Q' : 'q';
    const bishop = by ? 'B' : 'b';
    const rook = by ? 'R' : 'r';
    for (const [df, dr] of DIAGONAL) {
      for (let f = file + df, r = rank + dr; f >= 0 && f < 8 && r >= 0 && r < 8;
        f += df, r += dr) {
        const p = squares[r * 8 + f];
        if (p === null) continue;
        if (p === queen || p === bishop) return true;
        break;
      }
    }
    for (const [df, dr] of STRAIGHT) {
      for (let f = file + df, r = rank + dr; f >= 0 && f < 8 && r >= 0 && r < 8;
        f += df, r += dr) {
        const p = squares[r * 8 + f];
        if (p === null) continue;
        if (p === queen || p === rook) return true;
        break;
      }
    }
    return false;
  }

  function kingSquare(squares, white) {
    return squares.indexOf(white ? 'K' : 'k');
  }

  function inCheck(board) {
    const k = kingSquare(board.squares, board.white);
    return k >= 0 && attacked(board.squares, k, !board.white);
  }

  /** Which castling right a square carries, when a rook leaves or is taken. */
  const CORNERS = { 0: 'Q', 7: 'K', 56: 'q', 63: 'k' };

  /** The board after a move already known to be legal. [promo] is 'q' 'r' 'b' 'n' or ''. */
  function makeMove(board, from, to, promo) {
    const squares = board.squares.slice();
    let piece = squares[from];
    const kind = piece.toLowerCase();
    let takes = squares[to] !== null;
    let castling = board.castling;
    let ep = -1;
    if (kind === 'p') {
      // En passant: a pawn takes onto an empty square.
      if ((from & 7) !== (to & 7) && !squares[to]) {
        squares[(from & 56) | (to & 7)] = null;
        takes = true;
      }
      if (Math.abs(to - from) === 16) ep = (from + to) >> 1;
    }
    // Castling: the king steps two files and the rook comes over.
    if (kind === 'k' && Math.abs((to & 7) - (from & 7)) === 2) {
      const row = from & 56;
      const short = (to & 7) === 6;
      squares[row + (short ? 5 : 3)] = squares[row + (short ? 7 : 0)];
      squares[row + (short ? 7 : 0)] = null;
    }
    if (kind === 'k') {
      castling = castling.replace(board.white ? /[KQ]/g : /[kq]/g, '');
    }
    for (const corner of [from, to]) {
      if (CORNERS[corner]) castling = castling.replace(CORNERS[corner], '');
    }
    if (promo) piece = board.white ? promo.toUpperCase() : promo;
    squares[to] = piece;
    squares[from] = null;
    return {
      squares,
      white: !board.white,
      castling,
      ep,
      halfmove: kind === 'p' || takes ? 0 : board.halfmove + 1,
    };
  }

  const uciOf = (from, to, promo) => nameOf(from) + nameOf(to) + (promo || '');

  /** The board after [uci], a move already known to be legal. */
  function after(board, uci) {
    const from = square(uci.slice(0, 2));
    if (!board.squares[from]) throw new Error(`no piece to move for ${uci}`);
    return makeMove(board, from, square(uci.slice(2, 4)), uci[4] || '');
  }

  /** Every move that obeys the pieces' own rules; the king may be left in check. */
  function pseudoMoves(board) {
    const { squares, white } = board;
    const moves = [];
    const add = (from, to, promo) => moves.push([from, to, promo || '']);
    for (let from = 0; from < 64; from += 1) {
      const piece = squares[from];
      if (!piece || isWhitePiece(piece) !== white) continue;
      const file = from & 7;
      const rank = from >> 3;
      const kind = piece.toLowerCase();
      if (kind === 'p') {
        const step = white ? 1 : -1;
        const last = white ? 7 : 0;
        const r1 = rank + step;
        if (r1 < 0 || r1 > 7) continue;
        const push = (to) => {
          if (to >> 3 === last) {
            for (const p of 'qrbn') add(from, to, p);
          } else {
            add(from, to);
          }
        };
        if (!squares[r1 * 8 + file]) {
          push(r1 * 8 + file);
          if (rank === (white ? 1 : 6) && !squares[(rank + 2 * step) * 8 + file]) {
            add(from, (rank + 2 * step) * 8 + file);
          }
        }
        for (const df of [-1, 1]) {
          const f = file + df;
          if (f < 0 || f > 7) continue;
          const to = r1 * 8 + f;
          const there = squares[to];
          if ((there && isWhitePiece(there) !== white) || (!there && to === board.ep)) {
            push(to);
          }
        }
      } else if (kind === 'n' || kind === 'k') {
        for (const [df, dr] of kind === 'n' ? KNIGHT : KING) {
          const f = file + df;
          const r = rank + dr;
          if (f < 0 || f > 7 || r < 0 || r > 7) continue;
          const there = squares[r * 8 + f];
          if (!there || isWhitePiece(there) !== white) add(from, r * 8 + f);
        }
        if (kind === 'k') castles(board, from, add);
      } else {
        const lines = kind === 'b' ? DIAGONAL : kind === 'r' ? STRAIGHT : KING;
        for (const [df, dr] of lines) {
          for (let f = file + df, r = rank + dr; f >= 0 && f < 8 && r >= 0 && r < 8;
            f += df, r += dr) {
            const there = squares[r * 8 + f];
            if (!there) {
              add(from, r * 8 + f);
              continue;
            }
            if (isWhitePiece(there) !== white) add(from, r * 8 + f);
            break;
          }
        }
      }
    }
    return moves;
  }

  /** The castling moves of the king on [from] (a standard game only). */
  function castles(board, from, add) {
    const { squares, white, castling } = board;
    const row = white ? 0 : 56;
    if (from !== row + 4) return;
    const king = white ? 'K' : 'k';
    const rook = white ? 'R' : 'r';
    const them = !white;
    if (squares[from] !== king) return;
    if (castling.includes(white ? 'K' : 'k') && squares[row + 7] === rook &&
      !squares[row + 5] && !squares[row + 6] &&
      !attacked(squares, row + 4, them) && !attacked(squares, row + 5, them) &&
      !attacked(squares, row + 6, them)) {
      add(from, row + 6);
    }
    if (castling.includes(white ? 'Q' : 'q') && squares[row] === rook &&
      !squares[row + 1] && !squares[row + 2] && !squares[row + 3] &&
      !attacked(squares, row + 4, them) && !attacked(squares, row + 3, them) &&
      !attacked(squares, row + 2, them)) {
      add(from, row + 2);
    }
  }

  /** The legal moves, each [from, to, promo]. */
  function legalMoves(board) {
    const out = [];
    for (const move of pseudoMoves(board)) {
      const next = makeMove(board, move[0], move[1], move[2]);
      const k = kingSquare(next.squares, board.white);
      if (k >= 0 && !attacked(next.squares, k, !board.white)) out.push(move);
    }
    return out;
  }

  /** Neither side can ever mate: bare kings, one minor piece, or bishops all on one shade. */
  function insufficient(board) {
    const minors = [];
    for (let sq = 0; sq < 64; sq += 1) {
      const p = board.squares[sq];
      if (!p) continue;
      const kind = p.toLowerCase();
      if (kind === 'k') continue;
      if (kind !== 'n' && kind !== 'b') return false;
      minors.push([kind, ((sq >> 3) + (sq & 7)) & 1]);
    }
    if (minors.length <= 1) return true;
    return minors.every(([kind, shade]) => kind === 'b' && shade === minors[0][1]);
  }

  /**
   * How the game stands given the position's [legal] moves: 'mate' (the side to
   * move is mated), 'stalemate', 'insufficient', 'fifty', or null.
   */
  function status(board, legal) {
    if (legal.length === 0) return inCheck(board) ? 'mate' : 'stalemate';
    if (insufficient(board)) return 'insufficient';
    if (board.halfmove >= 100) return 'fifty';
    return null;
  }

  /** Two positions are the same for repetition when these match. */
  function keyOf(board) {
    let capture = false;
    if (board.ep >= 0) {
      // Counts only where a pawn could take.
      const pawn = board.white ? 'P' : 'p';
      const row = board.white ? board.ep - 8 : board.ep + 8;
      for (const df of [-1, 1]) {
        const f = (board.ep & 7) + df;
        if (f >= 0 && f < 8 && board.squares[(row & 56) + f] === pawn) capture = true;
      }
    }
    return board.squares.map((p) => p || '.').join('') +
      (board.white ? 'w' : 'b') + [...board.castling].sort().join('') +
      (capture ? board.ep : '');
  }

  function perft(board, depth) {
    if (depth === 0) return 1;
    const moves = legalMoves(board);
    if (depth === 1) return moves.length;
    let nodes = 0;
    for (const m of moves) nodes += perft(makeMove(board, m[0], m[1], m[2]), depth - 1);
    return nodes;
  }

  const api = {
    START_FIELDS, square, nameOf, uciOf, fromFen, makeMove, after, legalMoves,
    attacked, inCheck, status, keyOf, insufficient, perft,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.LeelaChess = api;
})(typeof self !== 'undefined' ? self : this);
