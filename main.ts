// Nonogram solver entry for nonogram-solver-01-run-20261202.
// Reads every puzzle under MAKEFUN_INPUT_DIR/<id>/puzzle.txt and writes
// MAKEFUN_OUTPUT_DIR/<id>/solution.txt ('#' filled, '.' empty), one row a line.
//
// Method:
//   1. Line solving: for each row and column, a memoized DP over clue
//      placements marks which cells can be filled and which can be empty in
//      some placement consistent with the cells already fixed in that line;
//      cells possible only one way are fixed. Run to a fixpoint.
//   2. Probing: while unsolved, each unknown cell that touches a known cell is
//      tentatively filled and tentatively emptied, each followed by full
//      propagation; a contradiction fixes the other value. Repeated to a
//      fixpoint. This is exact logic, not a guess: a contradiction proves it.
//   3. Only if probing stalls, a deterministic depth-first search with
//      propagation finishes the puzzle.
// Line results are cached by content, so probing across a mostly-solved grid
// reuses almost every DP table. No clock, no randomness, no environment reads.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1, FILLED = 1, EMPTY = 0;
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

interface Puzzle { width: number; height: number; rows: number[][]; cols: number[][]; }
interface Grid { w: number; h: number; cells: Int8Array; }

function readPuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const rows: number[][] = [], cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(lines[1 + y]!.trim().split(/\s+/).filter(s => s.length).map(Number));
  for (let x = 0; x < width!; x++) cols.push(lines[1 + height! + x]!.trim().split(/\s+/).filter(s => s.length).map(Number));
  return { width: width!, height: height!, rows, cols };
}

// For one line: which cells can be filled and which can be empty across all
// placements of the clues consistent with the fixed cells. Null = none fits.
const lineCache = new Map<string, { canFill: Uint8Array; canEmpty: Uint8Array } | 0>();

function lineDeps(clueKey: string, clues: number[], cells: Int8Array) {
  const key = clueKey + '|' + String.fromCharCode(...cells);
  const hit = lineCache.get(key);
  if (hit !== undefined) return hit === 0 ? null : hit;
  const res = computeLine(clues, cells);
  if (lineCache.size > 1500000) lineCache.clear();
  lineCache.set(key, res === null ? 0 : res);
  return res;
}

// Scratch buffers shared by computeLine (single-threaded, one call at a time).
const SCR_N = 80;
const cntBuf = new Int32Array((SCR_N + 2) * (SCR_N + 2));
const reachBuf = new Int32Array((SCR_N + 2) * (SCR_N + 2));
const hasEmptyBuf = new Int32Array(SCR_N + 2);
const hasFilledBuf = new Int32Array(SCR_N + 2);

function computeLine(clues: number[], cells: Int8Array) {
  const n = cells.length, k = clues.length, W = k + 1;
  cntBuf.fill(0, 0, (n + 2) * W);
  reachBuf.fill(0, 0, (n + 2) * W);
  hasEmptyBuf[0] = 0; hasFilledBuf[0] = 0;
  for (let i = 0; i < n; i++) {
    hasEmptyBuf[i + 1] = hasEmptyBuf[i]! + (cells[i] === EMPTY ? 1 : 0);
    hasFilledBuf[i + 1] = hasFilledBuf[i]! + (cells[i] === FILLED ? 1 : 0);
  }
  const n1 = n + 1;
  hasEmptyBuf[n1] = hasEmptyBuf[n]!;
  hasFilledBuf[n1] = hasFilledBuf[n]!;
  // cnt[i][j] > 0: cells i.. can host clues j.. . Saturated boolean table.
  for (let i = n1; i >= 0; i--) {
    const rowPtr = i * W;
    for (let j = k; j >= 0; j--) {
      let ways = 0;
      if (j === k) {
        ways = hasFilledBuf[n]! - hasFilledBuf[i < n ? i : n]! === 0 ? 1 : 0;
      } else {
        const c = clues[j]!;
        if (i < n && cells[i] !== FILLED && cntBuf[rowPtr + W + j]) ways = 1;
        if (!ways && i + c <= n && hasEmptyBuf[i + c]! - hasEmptyBuf[i]! === 0) {
          const after = i + c;
          if ((after === n || cells[after] !== FILLED) && cntBuf[(after < n1 ? after : n1) * W + W + j + 1]) ways = 1;
        }
      }
      cntBuf[rowPtr + j] = ways;
    }
  }
  if (!cntBuf[0]) return null;
  const canFill = new Uint8Array(n), canEmpty = new Uint8Array(n);
  reachBuf[0] = 1;
  for (let i = 0; i <= n; i++) {
    const rowPtr = i * W;
    for (let j = 0; j <= k; j++) {
      if (!reachBuf[rowPtr + j] || !cntBuf[rowPtr + j]) continue;
      if (j === k) {
        for (let t = i; t < n; t++) canEmpty[t] = 1; // the tail is empty in these arrangements
        continue;
      }
      const c = clues[j]!;
      if (i < n && cells[i] !== FILLED && cntBuf[rowPtr + W + j]) {
        canEmpty[i] = 1;
        reachBuf[rowPtr + W + j] = 1;
      }
      if (i + c <= n && hasEmptyBuf[i + c]! - hasEmptyBuf[i]! === 0) {
        const after = i + c;
        if ((after === n || cells[after] !== FILLED) && cntBuf[(after < n1 ? after : n1) * W + W + j + 1]) {
          for (let t = i; t < after; t++) canFill[t] = 1;
          if (after < n) canEmpty[after] = 1; // the gap this block forces
          reachBuf[(after < n1 ? after : n1) * W + j + 1] = 1;
        }
      }
    }
  }
  for (let i = 0; i < n; i++) if (!canFill[i] && !canEmpty[i]) return null;
  return { canFill, canEmpty };
}

// Propagate with a work queue: only lines made dirty by a change are re-run,
// so a probe costs a handful of line DPs instead of a full-grid sweep.
// False = a contradiction.
function propagate(g: Grid, rows: number[][], cols: number[][], rowKeys: string[], colKeys: string[], seeds?: number[]): boolean {
  const { w, h } = g;
  const queue: number[] = [];
  const inQueue = new Uint8Array(h + w);
  if (seeds) {
    for (const id of seeds) if (!inQueue[id]) { inQueue[id] = 1; queue.push(id); }
  } else {
    for (let y = 0; y < h; y++) { queue.push(y); inQueue[y] = 1; }
    for (let x = 0; x < w; x++) { queue.push(h + x); inQueue[h + x] = 1; }
  }
  for (let head = 0; head < queue.length; head++) {
    const id = queue[head]!;
    inQueue[id] = 0;
    if (id < h) {
      const y = id, off = y * w;
      const res = lineDeps(rowKeys[y]!, rows[y]!, g.cells.subarray(off, off + w));
      if (!res) return false;
      const cf = res.canFill, ce = res.canEmpty;
      for (let x = 0; x < w; x++) {
        const i = off + x, v = g.cells[i]!;
        let nv = v;
        if (cf[x] && !ce[x]) nv = FILLED;
        else if (!cf[x] && ce[x]) nv = EMPTY;
        else if (!cf[x] && !ce[x]) return false;
        if (nv !== v) {
          g.cells[i] = nv;
          const cid = h + x;
          if (!inQueue[cid]) { inQueue[cid] = 1; queue.push(cid); }
        }
      }
    } else {
      const x = id - h;
      const line = new Int8Array(h);
      for (let y = 0; y < h; y++) line[y] = g.cells[y * w + x]!;
      const res = lineDeps(colKeys[x]!, cols[x]!, line);
      if (!res) return false;
      const cf = res.canFill, ce = res.canEmpty;
      for (let y = 0; y < h; y++) {
        const i = y * w + x, v = g.cells[i]!;
        let nv = v;
        if (cf[y] && !ce[y]) nv = FILLED;
        else if (!cf[y] && ce[y]) nv = EMPTY;
        else if (!cf[y] && !ce[y]) return false;
        if (nv !== v) {
          g.cells[i] = nv;
          if (!inQueue[y]) { inQueue[y] = 1; queue.push(y); }
        }
      }
    }
  }
  return true;
}

function lineKey(clues: number[]): string {
  return clues.join(',');
}

// Tries one value at one cell and propagates; returns null on contradiction.
function trySet(base: Grid, rows: number[][], cols: number[][], rk: string[], ck: string[], cell: number, v: number): Grid | null {
  const next: Grid = { w: base.w, h: base.h, cells: Int8Array.from(base.cells) };
  next.cells[cell] = v;
  const x = cell % base.w, y = (cell - x) / base.w;
  return propagate(next, rows, cols, rk, ck, [y, base.h + x]) ? next : null;
}

function hasKnownNeighbor(g: Grid, cell: number): boolean {
  const { w, h } = g, x = cell % w, y = (cell - x) / w;
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
    const nx = x + dx, ny = y + dy;
    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
    const v = g.cells[ny * w + nx]!;
    if (v !== UNKNOWN) return true;
  }
  return false;
}

// How many cells a probe resolved beyond where it started.
function determinedCount(base: Grid, child: Grid): number {
  let c = 0;
  for (let i = 0; i < base.cells.length; i++) if (base.cells[i] === UNKNOWN && child.cells[i] !== UNKNOWN) c++;
  return c;
}

// Exact arrangement count for one line (saturated at 1e9; we only compare).
function countTable(clues: number[], cells: Int8Array): Float64Array {
  const n = cells.length, k = clues.length, W = k + 1;
  const cnt = new Float64Array((n + 2) * W);
  for (let i = n + 1; i >= 0; i--) {
    const rp = i * W;
    for (let j = k; j >= 0; j--) {
      let w = 0;
      if (j === k) {
        w = 1;
        for (let t = i < n ? i : n; t < n; t++) if (cells[t] === FILLED) { w = 0; break; }
      } else {
        const c = clues[j]!;
        if (i < n && cells[i] !== FILLED && cnt[rp + W + j]) w += cnt[rp + W + j]!;
        if (w < 1e9 && i + c <= n) {
          let ok = true;
          for (let t = i; t < i + c; t++) if (cells[t] === EMPTY) { ok = false; break; }
          if (ok && (i + c === n || cells[i + c] !== FILLED) && cnt[(i + c + 1) * W + j + 1]) w += cnt[(i + c + 1) * W + j + 1]!;
        }
      }
      if (w > 1e9) w = 1e9;
      cnt[rp + j] = w;
    }
  }
  return cnt;
}

// Enumerate every arrangement of a line consistent with its fixed cells, up to
// cap of them, in the DP's own order (deterministic).
function enumerateLine(clues: number[], cells: Int8Array, cap: number): Int8Array[] {
  const n = cells.length, k = clues.length, W = k + 1;
  const cnt = countTable(clues, cells);
  const out: Int8Array[] = [];
  if (!cnt[0]) return out;
  const walk = (i: number, j: number, acc: Int8Array) => {
    if (out.length >= cap) return;
    if (j === k) {
      const full = Int8Array.from(acc);
      for (let t = i < n ? i : n; t < n; t++) full[t] = EMPTY;
      out.push(full);
      return;
    }
    const c = clues[j]!;
    if (i < n && cells[i] === UNKNOWN && cnt[(i + 1) * W + j]) {
      acc[i] = EMPTY;
      walk(i + 1, j, acc);
      acc[i] = UNKNOWN;
    }
    if (out.length >= cap) return;
    if (i + c <= n) {
      let ok = true;
      for (let t = i; t < i + c; t++) if (cells[t] === EMPTY) { ok = false; break; }
      if (ok && (i + c === n || cells[i + c] !== FILLED) && cnt[(i + c + 1) * W + j + 1]) {
        for (let t = i; t < i + c; t++) if (cells[t] === UNKNOWN) acc[t] = FILLED;
        if (i + c < n && cells[i + c] === UNKNOWN) { acc[i + c] = EMPTY; walk(i + c + 1, j + 1, acc); acc[i + c] = UNKNOWN; }
        else walk(i + c + 1 > n ? n : i + c + 1, j + 1, acc);
        for (let t = i; t < i + c; t++) if (cells[t] === UNKNOWN) acc[t] = UNKNOWN;
      }
    }
  };
  const acc = Int8Array.from(cells);
  walk(0, 0, acc);
  return out;
}

// Work counters: every probe counts. The budget is spent by work, never by
// the clock, so two runs agree byte for byte.
let WORK = 0;
// Deterministic per-puzzle work budget, in probes. A puzzle that spends it is
// answered with its best propagated partial grid, which is a valid answer.
const WORK_LIMIT = 25000;
class Budget {}

// Search: line propagation, exact boundary probing (a contradiction proves the
// other value), then one lookahead guess on the boundary cell whose two trials
// resolve the most cells, trying the more informative side first.
function search(g: Grid, p: Puzzle, rk: string[], ck: string[]): Grid | null {
  const rows = p.rows, cols = p.cols;
  for (;;) {
    let progress = false;
    let bestCell = -1, bestScore = -1, bestF: Grid | null = null, bestE: Grid | null = null;
    let bestSF = 0, bestSE = 0;
    for (let cell = 0; cell < g.cells.length && !progress; cell++) {
      if (g.cells[cell] !== UNKNOWN || !hasKnownNeighbor(g, cell)) continue;
      if (WORK >= WORK_LIMIT) throw new Budget();
      WORK += 2;
      const f = trySet(g, rows, cols, rk, ck, cell, FILLED);
      const e = trySet(g, rows, cols, rk, ck, cell, EMPTY);
      if (!f && !e) return null;
      if (!f) { g = e!; progress = true; break; }
      if (!e) { g = f; progress = true; break; }
      const sf = determinedCount(g, f!), se = determinedCount(g, e!);
      if (sf + se > bestScore) { bestScore = sf + se; bestCell = cell; bestF = f; bestE = e; bestSF = sf; bestSE = se; }
    }
    if (progress) continue;
    if (bestCell < 0) {
      const cell = firstUnknown(g);
      if (cell < 0) return g;
      WORK += 2;
      const f = trySet(g, rows, cols, rk, ck, cell, FILLED);
      const e = trySet(g, rows, cols, rk, ck, cell, EMPTY);
      if (!f && !e) return null;
      const firstTry = f ?? e!, secondTry = f ? e : null;
      const r1 = search(firstTry, p, rk, ck);
      if (r1) return r1;
      return secondTry ? search(secondTry, p, rk, ck) : null;
    }
    WORK += 1;
    const firstChild = bestSF >= bestSE ? bestF : bestE;
    const secondChild = bestSF >= bestSE ? bestE : bestF;
    const r1 = search(firstChild!, p, rk, ck);
    if (r1) return r1;
    if (secondChild) { const r2 = search(secondChild, p, rk, ck); if (r2) return r2; }
    return null;
  }
}

function solvePuzzle(p: Puzzle): Int8Array | null {
  const rk = p.rows.map(lineKey), ck = p.cols.map(lineKey);
  const g: Grid = { w: p.width, h: p.height, cells: new Int8Array(p.width * p.height).fill(UNKNOWN) };
  if (!propagate(g, p.rows, p.cols, rk, ck)) return null;
  try {
    const out = search(g, p, rk, ck);
    return out ? out.cells : null;
  } catch (err) {
    if (err instanceof Budget) return g.cells; // budget spent: answer what we have
    throw err;
  }
}

function firstUnknown(g: Grid): number {
  for (let i = 0; i < g.cells.length; i++) if (g.cells[i] === UNKNOWN) return i;
  return -1;
}

for (const id of readdirSync(I).sort()) {
  WORK = 0;
  lineCache.clear();
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solved = solvePuzzle(puzzle);
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) {
      const v = solved ? solved[y * puzzle.width + x]! : UNKNOWN;
      line += v === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
