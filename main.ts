// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
//
// Strategy: exact line solving by DP (all consistent placements of a line are
// enumerated implicitly with forward/backward tables, giving every forced
// cell), constraint propagation over rows and columns to a fixed point, then
// targeted probing of the most-constrained line's cells, then deterministic
// backtracking that branches on the placements of the most-constrained line
// (falling back to a single-cell branch when a line has too many placements).
// All budgets are deterministic work counts (search nodes, probe attempts),
// so two runs write byte-identical outputs — except for the wall-clock
// safety net (WALL_LIMIT_MS below), a last resort that only fires if a
// pathological draw would otherwise blow the grader's 60 s wall and score
// nothing at all. The deterministic budgets are sized to keep ordinary
// sets far from that net, so it should never fire in practice.
//
// Run: node /bot/main.ts  (or locally with MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR pointing at a practice set).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets, shared across the whole set of instances.
// Node and probe costs grow with puzzle size (a search node is ~1ms on a
// small puzzle, ~13ms on a 60x70 one; a probe trial is ~0.15ms), so the
// per-puzzle budgets scale down as the grid grows: a hard puzzle cannot
// starve the rest of the set, and the deterministic worst case stays well
// under the 60-second wall. The wall-clock net below is only a last-resort
// safety net for a pathological draw; it must not trigger on ordinary sets.
const NODE_BUDGET = 3000; // backtracking nodes over all 10 instances
const NODE_BUDGET_PER_PUZZLE = 400;
const PROBE_BUDGET = 120000; // single-cell probe attempts over all 10 instances
const PROBE_BUDGET_PER_PUZZLE = 30000;
const COUNT_CAP = 100000; // cap when counting a line's placements

// Wall-clock safety net: the grader kills the run at 60 s and scores
// nothing, so stop all search/probing once 40 s have elapsed and fall back
// to writing valid-format outputs for every remaining puzzle. The
// deterministic budgets above are the primary control and keep ordinary
// sets far from this cutoff, so it should never fire in practice.
const START_MS = Date.now();
const WALL_LIMIT_MS = 40000;
let timeExpired = false;
function timeUp(): boolean {
  if (timeExpired) return true;
  if (Date.now() - START_MS > WALL_LIMIT_MS) {
    timeExpired = true;
    return true;
  }
  return false;
}

// Per-puzzle budgets for the puzzle currently being solved, scaled by size
// (see nodeBudgetFor / probeBudgetFor).
let nodeBudgetPuzzle = NODE_BUDGET_PER_PUZZLE;
let probeBudgetPuzzle = PROBE_BUDGET_PER_PUZZLE;

// A search node's cost grows roughly with the grid size (~3us per cell),
// so cap a puzzle's nodes so one puzzle costs at most ~2.4 s of search:
// 800000 / cells nodes, clamped to [60, 400]. Small puzzles keep the full
// 400; a 65x69 puzzle gets ~178.
function nodeBudgetFor(p: Puzzle): number {
  const cells = p.width * p.height;
  return Math.max(60, Math.min(NODE_BUDGET_PER_PUZZLE, Math.floor(800000 / cells)));
}

// A probe trial's cost also grows with grid size, so scale the per-puzzle
// probe budget the same way: 30000 * 2000 / cells, clamped to [4000, 30000].
// The practice set's solved puzzles use far less than this, and the
// unsolved large ones already fail with fewer probes than the new cap.
function probeBudgetFor(p: Puzzle): number {
  const cells = p.width * p.height;
  return Math.max(4000, Math.min(PROBE_BUDGET_PER_PUZZLE, Math.floor((30000 * 2000) / cells)));
}

let nodesUsed = 0;
let nodesUsedPuzzle = 0;
let probesUsed = 0;
let probesUsedPuzzle = 0;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Line solving by DP.
//
// fwd[p][k]: the first k blocks of the clue can be placed inside cells
// [0, p). bwd[p][k]: blocks k..m-1 can be placed inside cells [p, n).
// A cell can be filled iff some block covers it in a placement consistent
// with the known cells; it can be empty iff some placement leaves it empty.
// ---------------------------------------------------------------------------
interface LineInfo {
  ok: boolean;
  // forced[i]: UNKNOWN / FILLED / EMPTY for cell i.
  forced: Int8Array;
  // Number of consistent placements, capped at COUNT_CAP + 1.
  count: number;
}

function analyseLine(clue: number[], cells: Int8Array): LineInfo {
  const n = cells.length;
  const m = clue.length;
  const forced = new Int8Array(n);
  const W = m + 1;
  const fwd = new Uint8Array((n + 1) * W);
  const bwd = new Uint8Array((n + 1) * W);
  const cnt = new Float64Array((n + 1) * W);
  const at = (p: number, k: number): number => p * W + k;
  // Prefix counts of EMPTY cells, for O(1) "does this block fit" tests.
  const prefEmpty = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  const blockFits = (s: number, b: number): boolean => prefEmpty[s + b] - prefEmpty[s] === 0;

  fwd[at(0, 0)] = 1;
  cnt[at(0, 0)] = 1;
  for (let p = 1; p <= n; p++) {
    // Zero blocks in [0, p): every cell so far must be non-filled.
    fwd[at(p, 0)] = fwd[at(p - 1, 0)] && cells[p - 1] !== FILLED ? 1 : 0;
    cnt[at(p, 0)] = fwd[at(p, 0)] ? 1 : 0;
  }
  for (let p = 1; p <= n; p++) {
    for (let k = 1; k <= m; k++) {
      let ok = 0;
      let c = 0;
      // Cell p-1 empty: first k blocks inside [0, p-1).
      if (cells[p - 1] !== FILLED && fwd[at(p - 1, k)]) {
        ok = 1;
        c += cnt[at(p - 1, k)];
      }
      // Block k-1 ends at p: it occupies [p-b, p).
      const b = clue[k - 1]!;
      const s = p - b;
      if (s >= 0 && blockFits(s, b) && (s === 0 || cells[s - 1] !== FILLED)) {
        const before = s === 0 ? 0 : s - 1;
        if (fwd[at(before, k - 1)]) {
          ok = 1;
          c += cnt[at(before, k - 1)];
        }
      }
      fwd[at(p, k)] = ok;
      cnt[at(p, k)] = Math.min(COUNT_CAP + 1, c);
    }
  }
  // Backward table: bwd[p][k] = blocks k..m-1 placeable inside [p, n).
  bwd[at(n, m)] = 1;
  for (let p = n - 1; p >= 0; p--) {
    bwd[at(p, m)] = bwd[at(p + 1, m)] && cells[p] !== FILLED ? 1 : 0;
  }
  for (let p = n - 1; p >= 0; p--) {
    for (let k = m - 1; k >= 0; k--) {
      let ok = 0;
      // Cell p empty: blocks k.. inside [p+1, n).
      if (cells[p] !== FILLED && bwd[at(p + 1, k)]) ok = 1;
      // Block k starts at p: it occupies [p, p+b).
      const b = clue[k]!;
      const e = p + b;
      if (e <= n && blockFits(p, b) && (e === n || cells[e] !== FILLED)) {
        const after = e === n ? n : e + 1;
        if (bwd[at(after, k + 1)]) ok = 1;
      }
      bwd[at(p, k)] = ok;
    }
  }

  if (!fwd[at(n, m)]) return { ok: false, forced, count: 0 };
  const count = cnt[at(n, m)];

  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) {
      forced[i] = cells[i];
      continue;
    }
    // Can cell i be filled? Some block j covering i, with the blocks before
    // it fitting before i's block start and the rest fitting after it.
    let canFill = false;
    for (let j = 0; j < m && !canFill; j++) {
      const b = clue[j]!;
      const sMin = Math.max(0, i - b + 1);
      const sMax = Math.min(i, n - b);
      for (let s = sMin; s <= sMax; s++) {
        if (!blockFits(s, b)) continue;
        const beforeOk = s === 0 ? j === 0 : fwd[at(s - 1, j)] === 1 && cells[s - 1] !== FILLED;
        if (!beforeOk) continue;
        const e = s + b;
        const afterOk = e === n ? j + 1 === m : cells[e] !== FILLED && bwd[at(e + 1, j + 1)] === 1;
        if (afterOk) {
          canFill = true;
          break;
        }
      }
    }
    // Can cell i be empty? Some k blocks before i and the rest after i.
    let canEmpty = false;
    for (let k = 0; k <= m && !canEmpty; k++) {
      if (fwd[at(i, k)] === 1 && bwd[at(i + 1, k)] === 1) canEmpty = true;
    }
    if (canFill && !canEmpty) forced[i] = FILLED;
    else if (!canFill && canEmpty) forced[i] = EMPTY;
    else forced[i] = UNKNOWN;
  }
  return { ok: true, forced, count };
}

// For one line, count for every cell in how many consistent placements it
// is filled (capped), using forward and backward counting tables. Returns
// null when the line is inconsistent.
function lineFillCounts(clue: number[], cells: Int8Array): { fill: Float64Array; total: number } | null {
  const n = cells.length;
  const m = clue.length;
  const W = m + 1;
  const at = (p: number, k: number): number => p * W + k;
  const prefEmpty = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  const blockFits = (s: number, b: number): boolean => prefEmpty[s + b] - prefEmpty[s] === 0;
  const fwd = new Uint8Array((n + 1) * W);
  const cntF = new Float64Array((n + 1) * W);
  const cntB = new Float64Array((n + 1) * W);
  fwd[at(0, 0)] = 1;
  cntF[at(0, 0)] = 1;
  for (let p = 1; p <= n; p++) {
    fwd[at(p, 0)] = fwd[at(p - 1, 0)] && cells[p - 1] !== FILLED ? 1 : 0;
    cntF[at(p, 0)] = fwd[at(p, 0)] ? 1 : 0;
  }
  for (let p = 1; p <= n; p++) {
    for (let k = 1; k <= m; k++) {
      let ok = 0;
      let c = 0;
      if (cells[p - 1] !== FILLED && fwd[at(p - 1, k)]) {
        ok = 1;
        c += cntF[at(p - 1, k)];
      }
      const b = clue[k - 1]!;
      const s = p - b;
      if (s >= 0 && blockFits(s, b) && (s === 0 || cells[s - 1] !== FILLED)) {
        const before = s === 0 ? 0 : s - 1;
        if (fwd[at(before, k - 1)]) {
          ok = 1;
          c += cntF[at(before, k - 1)];
        }
      }
      fwd[at(p, k)] = ok;
      cntF[at(p, k)] = Math.min(COUNT_CAP + 1, c);
    }
  }
  if (!fwd[at(n, m)]) return null;
  cntB[at(n, m)] = 1;
  for (let p = n - 1; p >= 0; p--) {
    cntB[at(p, m)] = cells[p] !== FILLED ? cntB[at(p + 1, m)] : 0;
  }
  for (let p = n - 1; p >= 0; p--) {
    for (let k = m - 1; k >= 0; k--) {
      let c = 0;
      if (cells[p] !== FILLED) c += cntB[at(p + 1, k)];
      const b = clue[k]!;
      const e = p + b;
      if (e <= n && blockFits(p, b) && (e === n || cells[e] !== FILLED)) {
        const after = e === n ? n : e + 1;
        c += cntB[at(after, k + 1)];
      }
      cntB[at(p, k)] = Math.min(COUNT_CAP + 1, c);
    }
  }
  const total = cntF[at(n, m)];
  const fill = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    let f = 0;
    for (let j = 0; j < m; j++) {
      const b = clue[j]!;
      const sMin = Math.max(0, i - b + 1);
      const sMax = Math.min(i, n - b);
      for (let s = sMin; s <= sMax; s++) {
        if (!blockFits(s, b)) continue;
        if (s > 0 && cells[s - 1] === FILLED) continue;
        const e = s + b;
        if (e < n && cells[e] === FILLED) continue;
        const before = s === 0 ? (j === 0 ? 1 : 0) : cntF[at(s - 1, j)];
        const after = e === n ? (j + 1 === m ? 1 : 0) : cntB[at(e + 1, j + 1)];
        f += before * after;
      }
    }
    fill[i] = Math.min(COUNT_CAP + 1, f);
  }
  return { fill, total };
}

// Enumerate every consistent placement of a line as a complete line state
// (block cells FILLED, every other cell EMPTY), or null when there are more
// than `cap` of them.
function enumeratePlacements(clue: number[], cells: Int8Array, cap: number): Int8Array[] | null {
  const n = cells.length;
  const m = clue.length;
  const out: Int8Array[] = [];
  const mask = new Int8Array(n).fill(EMPTY);
  let over = false;
  const rec = (j: number, pos: number): void => {
    if (over) return;
    if (j === m) {
      for (let i = pos; i < n; i++) if (cells[i] === FILLED) return;
      out.push(mask.slice());
      if (out.length > cap) over = true;
      return;
    }
    const b = clue[j]!;
    for (let s = pos; s + b <= n; s++) {
      // Cells [pos, s) must be empty-able; cell s-1 is the separator.
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (cells[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break; // a filled cell before s blocks every later start too
      for (let i = s; i < s + b; i++) {
        if (cells[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      // The separator cell right after the block must be empty-able too.
      const e = s + b;
      if (e < n && cells[e] === FILLED) continue;
      for (let i = s; i < e; i++) mask[i] = FILLED;
      rec(j + 1, e + 1);
      for (let i = s; i < e; i++) mask[i] = EMPTY;
      if (over) return;
    }
  };
  rec(0, 0);
  return over ? null : out;
}

// ---------------------------------------------------------------------------
// Grid propagation.
// ---------------------------------------------------------------------------
type PropStatus = 'solved' | 'stuck' | 'contradiction';

function getLine(grid: Int8Array, p: Puzzle, isRow: boolean, idx: number): Int8Array {
  const len = isRow ? p.width : p.height;
  const line = new Int8Array(len);
  for (let i = 0; i < len; i++) {
    line[i] = isRow ? grid[idx * p.width + i]! : grid[i * p.width + idx]!;
  }
  return line;
}

function setLine(grid: Int8Array, p: Puzzle, isRow: boolean, idx: number, line: Int8Array): void {
  const len = isRow ? p.width : p.height;
  for (let i = 0; i < len; i++) {
    if (isRow) grid[idx * p.width + i] = line[i]!;
    else grid[i * p.width + idx] = line[i]!;
  }
}

// Solver state shared across one puzzle: per-line placement counts cached
// from the most recent analysis of each line (fresh at every propagation
// fixed point, because a line is re-analysed whenever a crossing cell
// changes), plus the count of still-unknown cells.
interface SolverState {
  rowCount: Float64Array;
  colCount: Float64Array;
  rowUnknown: Int32Array;
  colUnknown: Int32Array;
  unknown: number;
}

function newState(p: Puzzle): SolverState {
  return {
    rowCount: new Float64Array(p.height).fill(COUNT_CAP + 1),
    colCount: new Float64Array(p.width).fill(COUNT_CAP + 1),
    rowUnknown: new Int32Array(p.height).fill(p.width),
    colUnknown: new Int32Array(p.width).fill(p.height),
    unknown: p.width * p.height,
  };
}

// Propagate line solving to a fixed point, starting from the queued lines
// only (seedRows/seedCols null seeds every line, used for the first call).
// Mutates `grid` and `st`. Returns the status.
function propagate(
  grid: Int8Array,
  p: Puzzle,
  st: SolverState,
  seedRows: number[] | null,
  seedCols: number[] | null,
): PropStatus {
  const rowQueue: number[] = seedRows === null ? [] : seedRows.slice();
  const colQueue: number[] = seedCols === null ? [] : seedCols.slice();
  const inRow = new Uint8Array(p.height);
  const inCol = new Uint8Array(p.width);
  if (seedRows === null) {
    for (let y = 0; y < p.height; y++) {
      rowQueue.push(y);
      inRow[y] = 1;
    }
  } else {
    for (const y of rowQueue) inRow[y] = 1;
  }
  if (seedCols === null) {
    for (let x = 0; x < p.width; x++) {
      colQueue.push(x);
      inCol[x] = 1;
    }
  } else {
    for (const x of colQueue) inCol[x] = 1;
  }
  const enqueueCol = (x: number): void => {
    if (!inCol[x]) {
      colQueue.push(x);
      inCol[x] = 1;
    }
  };
  const enqueueRow = (y: number): void => {
    if (!inRow[y]) {
      rowQueue.push(y);
      inRow[y] = 1;
    }
  };
  while (rowQueue.length > 0 || colQueue.length > 0) {
    while (rowQueue.length > 0) {
      const y = rowQueue.pop()!;
      inRow[y] = 0;
      const line = getLine(grid, p, true, y);
      const info = analyseLine(p.rows[y]!, line);
      if (!info.ok) return 'contradiction';
      st.rowCount[y] = info.count;
      let unk = 0;
      for (let x = 0; x < p.width; x++) {
        if (grid[y * p.width + x] === UNKNOWN) {
          if (info.forced[x] !== UNKNOWN) {
            grid[y * p.width + x] = info.forced[x]!;
            st.unknown--;
            st.colUnknown[x]--;
            enqueueCol(x);
          } else {
            unk++;
          }
        }
      }
      st.rowUnknown[y] = unk;
    }
    while (colQueue.length > 0) {
      const x = colQueue.pop()!;
      inCol[x] = 0;
      const line = getLine(grid, p, false, x);
      const info = analyseLine(p.cols[x]!, line);
      if (!info.ok) return 'contradiction';
      st.colCount[x] = info.count;
      let unk = 0;
      for (let y = 0; y < p.height; y++) {
        if (grid[y * p.width + x] === UNKNOWN) {
          if (info.forced[y] !== UNKNOWN) {
            grid[y * p.width + x] = info.forced[y]!;
            st.unknown--;
            st.rowUnknown[y]--;
            enqueueRow(y);
          } else {
            unk++;
          }
        }
      }
      st.colUnknown[x] = unk;
    }
  }
  return st.unknown === 0 ? 'solved' : 'stuck';
}

// Build a trial state for guessing one cell (pos = v): a copy of the
// current state's counts with the guessed cell subtracted. Cheap: only the
// two small per-line arrays are copied.
function trialState(st: SolverState, p: Puzzle, pos: number): SolverState {
  const y = Math.floor(pos / p.width);
  const x = pos % p.width;
  const tst: SolverState = {
    rowCount: st.rowCount.slice(),
    colCount: st.colCount.slice(),
    rowUnknown: st.rowUnknown.slice(),
    colUnknown: st.colUnknown.slice(),
    unknown: st.unknown - 1,
  };
  tst.rowUnknown[y]--;
  tst.colUnknown[x]--;
  return tst;
}

// Try setting cell pos to v on a copy of the grid and propagate (seeded to
// the cell's row and column). Returns the trial grid's status.
function tryCell(
  grid: Int8Array,
  p: Puzzle,
  st: SolverState,
  pos: number,
  v: number,
): { status: PropStatus; trial: Int8Array } {
  probesUsed++;
  probesUsedPuzzle++;
  const trial = grid.slice();
  trial[pos] = v;
  const tst = trialState(st, p, pos);
  const status = propagate(trial, p, tst, [Math.floor(pos / p.width)], [pos % p.width]);
  return { status, trial };
}

// Probe the unknown cells of one line: for each cell, try both values; a
// contradiction proves the other value. Mutates grid and st.
function probeLine(
  grid: Int8Array,
  p: Puzzle,
  st: SolverState,
  isRow: boolean,
  idx: number,
): PropStatus {
  const line = getLine(grid, p, isRow, idx);
  const len = line.length;
  for (let i = 0; i < len; i++) {
    if (line[i] !== UNKNOWN) continue;
    if (timeUp() || probesUsed >= PROBE_BUDGET || probesUsedPuzzle >= probeBudgetPuzzle) return 'stuck';
    const pos = isRow ? idx * p.width + i : i * p.width + idx;
    for (const v of [FILLED, EMPTY] as const) {
      const { status, trial } = tryCell(grid, p, st, pos, v);
      if (status === 'contradiction') {
        // v is impossible: the cell must be the other value.
        grid[pos] = v === FILLED ? EMPTY : FILLED;
        st.unknown--;
        if (isRow) {
          st.rowUnknown[idx]--;
          st.colUnknown[i]--;
        } else {
          st.colUnknown[idx]--;
          st.rowUnknown[i]--;
        }
        const st2 = propagate(grid, p, st, [Math.floor(pos / p.width)], [pos % p.width]);
        if (st2 === 'contradiction') return 'contradiction';
        if (st2 === 'solved') return 'solved';
        // The line changed: restart the scan over the updated line.
        return probeLine(grid, p, st, isRow, idx);
      }
      if (status === 'solved') {
        grid.set(trial);
        st.unknown = 0;
        return 'solved';
      }
    }
  }
  return 'stuck';
}

// Full probing to a fixed point: repeat passes over every unknown cell
// (row-major order); trying both values, a contradiction fixes the cell to
// the other value. This is the engine that cracks the large random puzzles:
// each pass is cheap (a trial propagate is seeded to one row and column),
// and fixes cascade through propagation. Stops when a pass fixes nothing,
// when solved, or when the shared probe budget runs out.
function fullProbe(grid: Int8Array, p: Puzzle, st: SolverState): PropStatus {
  for (;;) {
    if (timeUp()) return 'stuck';
    let fixes = 0;
    for (let pos = 0; pos < grid.length; pos++) {
      if (grid[pos] !== UNKNOWN) continue;
      if (timeUp() || probesUsed >= PROBE_BUDGET || probesUsedPuzzle >= probeBudgetPuzzle) return 'stuck';
      for (const v of [FILLED, EMPTY] as const) {
        const { status, trial } = tryCell(grid, p, st, pos, v);
        if (status === 'contradiction') {
          grid[pos] = v === FILLED ? EMPTY : FILLED;
          st.unknown--;
          st.rowUnknown[Math.floor(pos / p.width)]--;
          st.colUnknown[pos % p.width]--;
          const r2 = propagate(grid, p, st, [Math.floor(pos / p.width)], [pos % p.width]);
          if (r2 === 'contradiction') return 'contradiction';
          if (r2 === 'solved') return 'solved';
          fixes++;
          break; // cell fixed; continue with the next cell
        }
        if (status === 'solved') {
          grid.set(trial);
          st.unknown = 0;
          return 'solved';
        }
        if (probesUsed >= PROBE_BUDGET || probesUsedPuzzle >= probeBudgetPuzzle) return 'stuck';
      }
    }
    if (fixes === 0) return 'stuck';
    // Probing only pays when fixes cascade: if a pass fixes almost nothing
    // on a still-large puzzle, further passes will not either — stop early
    // so the probe budget is not wasted on a puzzle probing cannot crack.
    if (fixes < Math.max(10, Math.floor(st.unknown / 100))) return 'stuck';
  }
}


// Find the unsolved line (row or column) with the fewest consistent
// placements (> 1), from the cached counts. Returns null when every line is
// forced (solved) or a line is contradictory (count 0 with unknowns).
function pickBranchLine(
  p: Puzzle,
  st: SolverState,
): { isRow: boolean; idx: number; count: number } | null {
  let best: { isRow: boolean; idx: number; count: number } | null = null;
  for (let y = 0; y < p.height; y++) {
    if (st.rowUnknown[y] === 0) continue;
    const c = st.rowCount[y];
    if (c === 0) return null;
    if (c <= 1) continue; // propagation would have forced it
    if (best === null || c < best.count) best = { isRow: true, idx: y, count: c };
  }
  for (let x = 0; x < p.width; x++) {
    if (st.colUnknown[x] === 0) continue;
    const c = st.colCount[x];
    if (c === 0) return null;
    if (c <= 1) continue;
    if (best === null || c < best.count) best = { isRow: false, idx: x, count: c };
  }
  return best;
}

function search(grid: Int8Array, p: Puzzle, st: SolverState, depth: number): Int8Array | null {
  if (timeUp()) return null;
  nodesUsed++;
  nodesUsedPuzzle++;
  if (nodesUsed > NODE_BUDGET || nodesUsedPuzzle > nodeBudgetPuzzle) return null;
  // The grid arrives already propagated to a fixed point by the caller
  // (root) or by the branch step below, except at the root call.
  if (depth === 0) {
    const st0 = propagate(grid, p, st, null, null);
    if (st0 === 'contradiction') return null;
    if (st0 === 'solved') return grid;
    // Full probing to a fixed point: the engine that cracks the large
    // random puzzles, where plain line solving leaves almost everything
    // unknown. Cheap per trial and fixes cascade.
    const pst0 = fullProbe(grid, p, st);
    if (pst0 === 'contradiction') return null;
    if (pst0 === 'solved') return grid;
  }

  // Probe the most-constrained line's cells at shallow depth: cheap and
  // often cracks the puzzle without deep branching.
  if (depth === 1) {
    const branch = pickBranchLine(p, st);
    if (branch !== null) {
      const pst = probeLine(grid, p, st, branch.isRow, branch.idx);
      if (pst === 'contradiction') return null;
      if (pst === 'solved') return grid;
    }
  }

  const branch = pickBranchLine(p, st);
  if (branch === null) {
    // No line with >1 placement but cells remain unknown: fall back to
    // guessing the first unknown cell.
    let pos = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) {
        pos = i;
        break;
      }
    }
    if (pos < 0) return grid;
    for (const v of [FILLED, EMPTY] as const) {
      const next = grid.slice();
      next[pos] = v;
      const nst = childState(grid, p, st, pos, v);
      const r = searchStep(next, p, nst, depth + 1);
      if (r !== null) return r;
      if (nodesUsed > NODE_BUDGET) return null;
    }
    return null;
  }

  const line = getLine(grid, p, branch.isRow, branch.idx);
  const clue = branch.isRow ? p.rows[branch.idx]! : p.cols[branch.idx]!;
  // Few placements: branch on the placements themselves (very strong).
  if (branch.count <= 32) {
    const placements = enumeratePlacements(clue, line, 32);
    if (placements !== null) {
      for (const mask of placements) {
        const next = grid.slice();
        setLine(next, p, branch.isRow, branch.idx, mask);
        const nst = childStateForLine(grid, p, st, branch.isRow, branch.idx, mask);
        const r = searchStep(next, p, nst, depth + 1);
        if (r !== null) return r;
        if (nodesUsed > NODE_BUDGET) return null;
      }
      return null;
    }
  }
  // Otherwise branch on a single cell of the line: the one whose fill
  // fraction over the line's placements is closest to a half, trying the
  // likelier value first. This splits the search most evenly.
  const fc = lineFillCounts(clue, line);
  let pos = -1;
  let firstVal: number = FILLED;
  if (fc !== null && fc.total > 0) {
    let bestScore = Infinity;
    for (let i = 0; i < line.length; i++) {
      if (line[i] !== UNKNOWN) continue;
      const frac = fc.fill[i]! / fc.total;
      const score = Math.abs(frac - 0.5);
      if (score < bestScore) {
        bestScore = score;
        pos = branch.isRow ? branch.idx * p.width + i : i * p.width + branch.idx;
        firstVal = frac >= 0.5 ? FILLED : EMPTY;
      }
    }
  }
  if (pos < 0) {
    // Fallback: first unknown cell of the line.
    for (let i = 0; i < line.length; i++) {
      if (line[i] === UNKNOWN) {
        pos = branch.isRow ? branch.idx * p.width + i : i * p.width + branch.idx;
        break;
      }
    }
  }
  if (pos < 0) return null;
  const order = firstVal === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const next = grid.slice();
    next[pos] = v;
    const nst = childState(grid, p, st, pos, v);
    const r = searchStep(next, p, nst, depth + 1);
    if (r !== null) return r;
    if (nodesUsed > NODE_BUDGET) return null;
  }
  return null;
}

// One search step: propagate the guess (seeded to the lines crossing the
// changed cells), then recurse into search().
function searchStep(
  grid: Int8Array,
  p: Puzzle,
  st: SolverState,
  depth: number,
): Int8Array | null {
  if (timeUp()) return null;
  const seed = st as SolverState & { seedRows?: number[]; seedCols?: number[] };
  const r = propagate(grid, p, st, seed.seedRows ?? null, seed.seedCols ?? null);
  if (r === 'contradiction') return null;
  if (r === 'solved') return grid;
  return search(grid, p, st, depth);
}

// Build the child state after setting one cell (pos = v) in `parent` grid.
// The child's unknown counts are the parent's minus the guessed cell; its
// placement counts are the parent's (stale only for lines whose cells
// changed, which propagate re-analyses before they are read).
function childState(
  parent: Int8Array,
  p: Puzzle,
  pst: SolverState,
  pos: number,
  _v: number,
): SolverState & { seedRows: number[]; seedCols: number[] } {
  void parent;
  void _v;
  const y = Math.floor(pos / p.width);
  const x = pos % p.width;
  const nst: SolverState & { seedRows: number[]; seedCols: number[] } = {
    rowCount: pst.rowCount.slice(),
    colCount: pst.colCount.slice(),
    rowUnknown: pst.rowUnknown.slice(),
    colUnknown: pst.colUnknown.slice(),
    unknown: pst.unknown - 1,
    seedRows: [y],
    seedCols: [x],
  };
  nst.rowUnknown[y]--;
  nst.colUnknown[x]--;
  return nst;
}

// Build the child state after overwriting one whole line with `mask`.
// The changed cells are the line's previously-unknown cells; seed the
// crossing lines of the whole line so propagation re-checks them.
function childStateForLine(
  parent: Int8Array,
  p: Puzzle,
  pst: SolverState,
  isRow: boolean,
  idx: number,
  mask: Int8Array,
): SolverState & { seedRows: number[]; seedCols: number[] } {
  const nst: SolverState & { seedRows: number[]; seedCols: number[] } = {
    rowCount: pst.rowCount.slice(),
    colCount: pst.colCount.slice(),
    rowUnknown: pst.rowUnknown.slice(),
    colUnknown: pst.colUnknown.slice(),
    unknown: pst.unknown,
    seedRows: [],
    seedCols: [],
  };
  const len = mask.length;
  let newlyKnown = 0;
  for (let i = 0; i < len; i++) {
    const pos = isRow ? idx * p.width + i : i * p.width + idx;
    if (parent[pos] === UNKNOWN) {
      newlyKnown++;
      if (isRow) {
        nst.colUnknown[i]--;
        nst.seedCols.push(i);
      } else {
        nst.rowUnknown[i]--;
        nst.seedRows.push(i);
      }
    }
  }
  if (isRow) {
    nst.rowUnknown[idx] = 0;
    nst.seedRows.push(idx);
  } else {
    nst.colUnknown[idx] = 0;
    nst.seedCols.push(idx);
  }
  nst.unknown -= newlyKnown;
  return nst;
}


function solvePuzzle(p: Puzzle): Int8Array {
  nodesUsedPuzzle = 0;
  probesUsedPuzzle = 0;
  nodeBudgetPuzzle = nodeBudgetFor(p);
  probeBudgetPuzzle = probeBudgetFor(p);
  const grid = new Int8Array(p.width * p.height);
  const st = newState(p);
  // Once the wall-clock net has fired, skip search entirely: there is no
  // time left to spend on this puzzle, so go straight to the fallback.
  const solved = timeExpired ? null : search(grid, p, st, 0);
  if (solved !== null) return solved;
  // Budget exhausted or search failed: return the best-effort grid from
  // propagation (unknown cells written as empty), still in valid format.
  const fallback = new Int8Array(p.width * p.height);
  const fst = newState(p);
  const r = propagate(fallback, p, fst, null, null);
  void r;
  for (let i = 0; i < fallback.length; i++) if (fallback[i] === UNKNOWN) fallback[i] = EMPTY;
  return fallback;
}

function gridToText(grid: Int8Array, p: Puzzle): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    // Once the wall-clock net has fired, solvePuzzle skips search and
    // returns the propagation fallback at once, so every remaining puzzle
    // still gets a valid-format output well inside the 60 s wall.
    const grid = solvePuzzle(puzzle);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridToText(grid, puzzle));
  }
}

main();
