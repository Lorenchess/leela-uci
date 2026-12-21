# leela-uci

A [Leela Chess Zero](https://lczero.org) network run in a web browser and spoken to in UCI-style text.

It is its own program: a Web Worker that a page talks to with text lines. It judges no move: the caller sends the moves it may choose from and receives how likely the network finds each, and how it sees the position (win, draw and loss for the side to move). That is one pass of the network, the *first look*. Asked for a number of nodes, it also runs a short search of the positions that follow (a few hundred at most), streaming how it stands after every batch, and it can be stopped. The protocol is described at the top of `leela-worker.js`.

The search is original code, written from the published description of the method (a tree of positions grown one leaf at a time, each leaf scored by one pass of the network, moves chosen by prior and value with PUCT, the constants of Leela's published defaults). It does not use lc0's code.

| File | What it is |
|---|---|
| `leela-worker.js` | The worker: the network, the text interface |
| `leela-chess.js` | The rules of chess for the search: legal moves, game over, repetition |
| `leela-search.js` | The search |
| `leela-t1-256x10-w16.onnx` | The network `t1-256x10-distilled-swa-2432500`, converted to ONNX |
| `tools/to_half_weights.py` | The second conversion step: weights in half precision, arithmetic in full |
| `tools/parity_with_lc0.py` | Compares the network and the worker's encoding with `lc0` itself, position by position |
| `tools/make_worker_refs.py`, `tools/worker-check.html`, `tools/wasm-only.js` | Check the worker in a browser against those answers |
| `tools/make_rules_refs.py`, `tools/check_rules.js` | Check `leela-chess.js` against python-chess: legal moves and game-over on thousands of positions, and perft counts |
| `tools/check_search.js` | Checks the search's bookkeeping against a stand-in network |
| `tools/make_puzzle_refs.py`, `tools/search-check.html` | Run the worker's search on puzzles in a browser |
| `NOTICE.txt` | Origin of the network, how it was converted, hashes |
| `LICENSE` | GNU General Public License version 3 |

To serve it, put these files in one folder together with the files of the npm package `onnxruntime-web@1.31.1` (`dist/`): `ort.webgpu.min.js`, `ort-wasm-simd-threaded.asyncify.mjs` and `ort-wasm-simd-threaded.asyncify.wasm` for browsers with WebGPU, and `ort.wasm.min.js`, `ort-wasm-simd-threaded.mjs` and `ort-wasm-simd-threaded.wasm` for those without.

Licensed under GPL-3.0-or-later, as Leela Chess Zero is. This project is not affiliated with or endorsed by the Leela Chess Zero project.
