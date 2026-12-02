// Nonogram solver v3: DP line solving + propagation + line-placement branching.
// Deterministic: effort is bounded by fixed work budgets, never by the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- line DP ------------------------------------------------------------------
// Builds forward/backward reachability tables for one line.
// Returns { F, Bk, R, W1, B, blocks } or null on contradiction.
function lineTables(cells, blocks) {
  const n = cells.length, B = blocks.length;
  const maxRun = B ? Math.max(...blocks) : 0;
  const R = maxRun + 1, W1 = (B + 1) * R;
  const F = new Uint8Array((n + 1) * W1);
  const Bk = new Uint8Array((n + 1) * W1);
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = cells[i], base = i * W1, nb = (i + 1) * W1;
    for (let b = 0; b <= B; b++) {
      const bl = b < B ? blocks[b] : 0;
      const rMax = b < B ? bl : 0;
      for (let r = 0; r <= rMax; r++) {
        if (!F[base + b * R + r]) continue;
        if (v !== 1) {
          if (r === 0) F[nb + b * R] = 1;
          else if (r === bl) F[nb + (b + 1) * R] = 1;
        }
        if (v !== 0 && b < B && r < bl) F[nb + b * R + r + 1] = 1;
      }
    }
  }
  if (B === 0) Bk[n * W1] = 1;
  else { Bk[n * W1 + (B - 1) * R + blocks[B - 1]] = 1; Bk[n * W1 + B * R] = 1; }
  for (let i = n - 1; i >= 0; i--) {
    const v = cells[i], base = i * W1, nb = (i + 1) * W1;
    for (let b = 0; b <= B; b++) {
      const bl = b < B ? blocks[b] : 0;
      const rMax = b < B ? bl : 0;
      for (let r = 0; r <= rMax; r++) {
        let ok = false;
        if (v !== 1) {
          if (r === 0) ok = Bk[nb + b * R] === 1;
          else if (r === bl) ok = Bk[nb + (b + 1) * R] === 1;
        }
        if (!ok && v !== 0 && b < B && r < bl) ok = Bk[nb + b * R + r + 1] === 1;
        if (ok) Bk[base + b * R + r] = 1;
      }
    }
  }
  if (!Bk[0]) return null;
  return { F, Bk, R, W1, B, blocks, n };
}

function forcedFromTables(T, cells) {
  const { F, Bk, R, W1, B, blocks, n } = T;
  const out = new Int8Array(cells);
  for (let i = 0; i < n; i++) {
    if (cells[i] !== -1) continue;
    const base = i * W1, nb = (i + 1) * W1;
    let canFill = false, canEmpty = false;
    for (let b = 0; b <= B && !(canFill && canEmpty); b++) {
      const bl = b < B ? blocks[b] : 0;
      const rMax = b < B ? bl : 0;
      for (let r = 0; r <= rMax; r++) {
        if (!F[base + b * R + r] || !Bk[base + b * R + r]) continue;
        if (!canEmpty) {
          if (r === 0 && Bk[nb + b * R]) canEmpty = true;
          else if (r === bl && Bk[nb + (b + 1) * R]) canEmpty = true;
        }
        if (!canFill && b < B && r < bl && Bk[nb + b * R + r + 1]) canFill = true;
      }
    }
    if (!canFill && !canEmpty) return null;
    if (canFill && !canEmpty) out[i] = 1;
    else if (canEmpty && !canFill) out[i] = 0;
  }
  return out;
}

function solveLine(cells, blocks) {
  const T = lineTables(cells, blocks);
  return T ? forcedFromTables(T, cells) : null;
}

// Enumerate up to `cap` full placements of a line consistent with its cells.
// Returns an array of Int8Array(0/1), or null if more than cap exist.
function placements(cells, blocks, cap) {
  const T = lineTables(cells, blocks);
  if (!T) return [];
  const { F, Bk, R, W1, B, n } = T;
  const out = [];
  const cur = new Int8Array(n);
  const walk = (i, b, r) => {
    if (out.length > cap) return;
    if (i === n) { out.push(new Int8Array(cur)); return; }
    const base = i * W1, nb = (i + 1) * W1;
    if (!F[base + b * R + r] || !Bk[base + b * R + r]) return;
    const bl = b < B ? blocks[b] : 0;
    // empty step
    if (cells[i] !== 1) {
      if (r === 0 && Bk[nb + b * R]) { cur[i] = 0; walk(i + 1, b, 0); }
      else if (r === bl && b < B && Bk[nb + (b + 1) * R]) { cur[i] = 0; walk(i + 1, b + 1, 0); }
    }
    // filled step
    if (cells[i] !== 0 && b < B && r < bl && Bk[nb + b * R + r + 1]) { cur[i] = 1; walk(i + 1, b, r + 1); }
  };
  walk(0, 0, 0);
  return out.length > cap ? null : out;
}

// ---- propagation ---------------------------------------------------------------
function propagate(grid, W, H, rowClues, colClues, seedRows, seedCols) {
  const dirtyRows = new Set(seedRows ?? Array.from({ length: H }, (_, i) => i));
  const dirtyCols = new Set(seedCols ?? Array.from({ length: W }, (_, i) => i));
  const row = new Int8Array(W), col = new Int8Array(H);
  while (dirtyRows.size || dirtyCols.size) {
    while (dirtyRows.size) {
      const y = dirtyRows.values().next().value; dirtyRows.delete(y);
      for (let x = 0; x < W; x++) row[x] = grid[y * W + x];
      const s = solveLine(row, rowClues[y]);
      if (!s) return false;
      for (let x = 0; x < W; x++) if (s[x] !== row[x]) { grid[y * W + x] = s[x]; dirtyCols.add(x); }
    }
    while (dirtyCols.size) {
      const x = dirtyCols.values().next().value; dirtyCols.delete(x);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      const s = solveLine(col, colClues[x]);
      if (!s) return false;
      for (let y = 0; y < H; y++) if (s[y] !== col[y]) { grid[y * W + x] = s[y]; dirtyRows.add(y); }
    }
  }
  return true;
}

// ---- search ----------------------------------------------------------------------
let nodesLeft = 0;
let globalLeft = 12000;

function solve(grid, W, H, rowClues, colClues) {
  if (!propagate(grid, W, H, rowClues, colClues)) return null;
  return solveRest(grid, W, H, rowClues, colClues);
}

// Shared tail of solve(): grid is already fully propagated.
function solveRest(grid, W, H, rowClues, colClues) {
  const cand = [];
  for (let y = 0; y < H; y++) { let u = 0; for (let x = 0; x < W; x++) if (grid[y * W + x] === -1) u++; if (u) cand.push([u, 0, y]); }
  for (let x = 0; x < W; x++) { let u = 0; for (let y = 0; y < H; y++) if (grid[y * W + x] === -1) u++; if (u) cand.push([u, 1, x]); }
  if (!cand.length) return grid;
  cand.sort((a, b) => a[0] - b[0]);
  let best = null;
  for (const [, kind, li] of cand.slice(0, 6)) {
    const line = new Int8Array(kind === 0 ? W : H);
    if (kind === 0) { for (let x = 0; x < W; x++) line[x] = grid[li * W + x]; }
    else { for (let y = 0; y < H; y++) line[y] = grid[y * W + li]; }
    const pls = placements(line, kind === 0 ? rowClues[li] : colClues[li], 24);
    if (pls === null) continue;
    if (!pls.length) return null;
    if (!best || pls.length < best.pls.length) best = { pls, kind, li };
    if (pls.length <= 2) break;
  }
  if (best) {
    for (const pl of best.pls) {
      if (nodesLeft-- <= 0 || globalLeft-- <= 0) return null;
      const copy = new Int8Array(grid);
      if (best.kind === 0) { for (let x = 0; x < W; x++) copy[best.li * W + x] = pl[x]; }
      else { for (let y = 0; y < H; y++) copy[y * W + best.li] = pl[y]; }
      const ok = best.kind === 0
        ? propagate(copy, W, H, rowClues, colClues, [], Array.from({ length: W }, (_, i) => i))
        : propagate(copy, W, H, rowClues, colClues, Array.from({ length: H }, (_, i) => i), []);
      if (!ok) continue;
      const r = solveRest(copy, W, H, rowClues, colClues);
      if (r) return r;
    }
    return null;
  }
  const [, kind, li] = cand[0];
  let cell = -1;
  if (kind === 0) { for (let x = 0; x < W; x++) if (grid[li * W + x] === -1) { cell = li * W + x; break; } }
  else { for (let y = 0; y < H; y++) if (grid[y * W + li] === -1) { cell = y * W + li; break; } }
  for (const v of [1, 0]) {
    if (nodesLeft-- <= 0 || globalLeft-- <= 0) return null;
    const copy = new Int8Array(grid);
    copy[cell] = v;
    if (!propagate(copy, W, H, rowClues, colClues, [Math.floor(cell / W)], [cell % W])) continue;
    const r = solveRest(copy, W, H, rowClues, colClues);
    if (r) return r;
  }
  return null;
}

// ---- driver ------------------------------------------------------------------------
function parseClue(line) {
  const t = line.trim();
  if (!t) return [];
  const nums = t.split(/\s+/).map(Number);
  return nums.length === 1 && nums[0] === 0 ? [] : nums;
}

const jobs = [];
for (const id of readdirSync(I).sort()) {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  jobs.push({ id, W, H, lines });
}
jobs.sort((a, b) => a.W * a.H - b.W * b.H); // small first: bank points early
for (const { id, W, H, lines } of jobs) {
  const rowClues = [], colClues = [];
  for (let y = 0; y < H; y++) rowClues.push(parseClue(lines[1 + y] ?? ''));
  for (let x = 0; x < W; x++) colClues.push(parseClue(lines[1 + H + x] ?? ''));
  const area0 = W * H;
  nodesLeft = area0 < 900 ? 4000 : area0 < 1600 ? 3000 : area0 < 2600 ? 1500 : 800;
  const grid = new Int8Array(W * H).fill(-1);
  const solved = solve(grid, W, H, rowClues, colClues);
  const g = solved ?? grid;
  const out = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += g[y * W + x] === 1 ? '#' : '.';
    out.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
