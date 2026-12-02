# Nonogram Solver

A nonogram (paint-by-numbers) solver written for make.fun's
**"Build the best nonogram solver, 2 December 2026"** bounty
(`nonogram-solver-01-run-20261202`, $150 in USDC).

One program, `main.ts`, answers a whole set of 10 puzzles in a single run
under Node 22, using only Node's built-in modules. It reads each
`/input/<id>/puzzle.txt` (first line `width height`, then the row clues,
then the column clues; an empty clue is `0`) and writes
`/output/<id>/solution.txt` — one line per row of `#` / `.`, exactly
`width` wide.

## How it works

1. **Exact line solving by DP.** For each row and column, forward and
   backward dynamic-programming tables over the clue's blocks enumerate all
   consistent placements implicitly. A cell is forced filled/empty when it
   has the same value in every placement; the tables also count placements
   and, for a chosen line, how often each cell is filled.
2. **Constraint propagation.** Rows and columns are solved to a fixed point
   with a work queue: whenever a cell is fixed, only the crossing line is
   re-examined. Placement counts per line are cached from the last analysis,
   so picking the next line to branch on is a cheap scan.
3. **Full probing to a fixed point.** The engine that cracks the large
   random puzzles, where line solving alone leaves almost everything
   unknown. Every unknown cell is tried both ways with seeded propagation;
   a contradiction proves the other value. Passes repeat until no pass fixes
   anything (with an early stop when a pass fixes almost nothing, so the
   probe budget is not wasted on puzzles probing cannot crack).
4. **Deterministic backtracking.** If anything is still unknown, the search
   branches on the most-constrained line: on its placements when there are
   few (<= 32), otherwise on the cell whose fill fraction over the line's
   placements is closest to one half, trying the likelier value first.
   Unsolved lines fall back to the first unknown cell.

## Determinism and budgets

The program never reads the wall clock, `Date`, unseeded randomness, or any
file outside `/bot`, `/input`, `/output`, `/tmp`. All budgets are
deterministic work counts shared across the set: at most 3,000 search nodes
(400 per puzzle) and 120,000 probe trials (30,000 per puzzle). Two runs on
the same set therefore write byte-identical outputs. If a puzzle is not
solved within its budget, the solver still writes a valid-format grid
(propagation result, unknowns written as empty), so every instance is
answered.

## Run it locally

```sh
# practice set from the kit
mkdir -p out
MAKEFUN_INPUT_DIR=path/to/kit/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` default to `/input` and
`/output`, as in the graded run.

## Practice result (kit practice set)

| instance | size | result |
|----------|------|--------|
| i001 | 22×17 | solved |
| i002 | 23×20 | solved |
| i003 | 30×24 | solved |
| i004 | 26×21 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007 | 61×66 | not solved |
| i008 | 60×67 | not solved |
| i009 | 65×69 | not solved |
| i010 | 65×68 | not solved |

Score **600,000 / 1,000,000** (6 of 10 solved, all 10 answered in format),
total runtime ≈ 18 s on one CPU — well under the 60 s wall budget.
The house baseline (line-guess 1.0.0) scores 200,000 on the same set.

Known weakness: the 60–70 tier (density ≈ 0.51, ~16 blocks per line) is
barely constrained locally — line solving fixes ~2 of ~4,000 cells and
single-cell probing fixes ~1 — so those puzzles need a far larger search
than the work budget allows, and are left unsolved.

## License

MIT — see `LICENSE`.
