import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Each state is (position, next clue). Edges skip an empty cell or place
// the next block and its separator. Count paths in both directions.
function lineSolver(length, clues) {
  const stride = length + 1;
  const size = stride * (clues.length + 1);
  const forward = new Float64Array(size), backward = new Float64Array(size);
  const end = new Int16Array(stride), blocked = new Int16Array(stride);
  const empty = new Float64Array(length), filled = new Float64Array(stride);
  return (cells, grid) => {
    forward.fill(0);
    backward.fill(0);
    empty.fill(0);
    filled.fill(0);
    for (let p = 0; p < length; p++) blocked[p + 1] = blocked[p] + (grid[cells[p]] === 1 ? 1 : 0);
    forward[0] = 1;
    for (let k = 0; k <= clues.length; k++) {
      const base = k * stride, run = clues[k];
      for (let p = 0; p < length; p++) {
        const state = base + p, count = forward[state];
        if (!count) continue;
        if (grid[cells[p]] !== 2) forward[state + 1] += count;
        if (run === undefined) continue;
        const q = p + run;
        if (q > length || blocked[q] !== blocked[p] || (q < length && grid[cells[q]] === 2)) continue;
        forward[base + stride + Math.min(q + 1, length)] += count;
      }
    }
    const total = forward[size - 1];
    if (!total) return null;
    backward[size - 1] = 1;
    for (let k = clues.length; k >= 0; k--) {
      const base = k * stride, run = clues[k];
      for (let p = length - 1; p >= 0; p--) {
        const state = base + p, count = forward[state];
        if (!count) continue;
        if (grid[cells[p]] !== 2) {
          backward[state] = backward[state + 1];
          empty[p] += count * backward[state + 1];
        }
        if (run === undefined) continue;
        const q = p + run;
        if (q > length || blocked[q] !== blocked[p] || (q < length && grid[cells[q]] === 2)) continue;
        const tail = backward[base + stride + Math.min(q + 1, length)];
        backward[state] += tail;
        if (!tail) continue;
        filled[p] += count * tail;
        filled[q] -= count * tail;
        if (q < length) empty[q] += count * tail;
      }
    }
    // Integer path counts can exceed the exact range of doubles. Use
    // forward/backward reachability of block edges for exact forced empties.
    end.fill(0);
    for (let k = 0; k < clues.length; k++) {
      const base = k * stride, run = clues[k];
      for (let p = 0; p + run <= length; p++) {
        const q = p + run;
        if (!forward[base + p] || blocked[q] !== blocked[p] || (q < length && grid[cells[q]] === 2)) continue;
        if (backward[base + stride + Math.min(q + 1, length)]) {
          end[p]++;
          end[q]--;
        }
      }
    }
    const weights = new Float64Array(length);
    let paths = 0, coverage = 0;
    for (let p = 0; p < length; p++) {
      paths += filled[p];
      coverage += end[p];
      weights[p] = !coverage ? 0 : !empty[p] ? 1 : Math.max(1e-12, Math.min(1 - 1e-12, paths / total));
    }
    return weights;
  };
}

function solve(width, height, clues) {
  const cells = clues.map((_, i) => i < height
    ? Array.from({ length: width }, (_, x) => i * width + x)
    : Array.from({ length: height }, (_, y) => y * width + i - height));
  const lines = cells.map((indices, i) => lineSolver(indices.length, clues[i]));
  const initial = new Uint8Array(width * height);
  let best = initial, fewest = initial.length;
  let work = 0, exhausted = false;

  function search(grid, weights, queue, depth) {
    if (depth > 600) return null;
    const pending = new Uint8Array(lines.length);
    for (const i of queue) pending[i] = 1;
    for (let head = 0; head < queue.length; head++) {
      const i = queue[head];
      pending[i] = 0;
      work += cells[i].length * (clues[i].length + 1);
      if (work > 24_000_000) {
        exhausted = true;
        return null;
      }
      const possible = lines[i](cells[i], grid);
      if (!possible) return null;
      weights[i] = possible;
      for (let p = 0; p < possible.length; p++) {
        const cell = cells[i][p], probability = possible[p];
        if (grid[cell] || (probability !== 0 && probability !== 1)) continue;
        grid[cell] = probability ? 2 : 1;
        const cross = i < height ? height + p : p;
        if (!pending[cross]) {
          pending[cross] = 1;
          queue.push(cross);
        }
      }
    }

    let choice = -1, value = 0, confidence = -1, remaining = 0;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell]) continue;
      remaining++;
      const x = cell % width, y = Math.floor(cell / width);
      const row = weights[y][x], column = weights[height + x][y];
      const fill = row * column, clear = (1 - row) * (1 - column);
      const score = Math.abs(fill - clear) / (fill + clear);
      if (score > confidence) {
        choice = cell;
        value = fill > clear ? 2 : 1;
        confidence = score;
      }
    }
    if (!remaining) return grid;
    if (remaining < fewest) {
      best = grid;
      fewest = remaining;
    }
    for (const guess of [value, 3 - value]) {
      const branch = grid.slice();
      branch[choice] = guess;
      const solution = search(branch, weights.slice(), [Math.floor(choice / width), height + choice % width], depth + 1);
      if (solution || exhausted) return solution;
    }
    return null;
  }
  return search(initial, [], lines.map((_, i) => i), 0) ?? best;
}

for (const id of readdirSync(input).sort()) {
  const [shape, ...raw] = readFileSync(join(input, id, 'puzzle.txt'), 'utf8').split(/\r?\n/);
  const [width, height] = shape.trim().split(/\s+/).map(Number);
  const clues = raw.slice(0, height + width).map(line => line.trim().split(/\s+/).map(Number).filter(Boolean));
  const grid = solve(width, height, clues);
  const rows = Array.from({ length: height }, (_, y) =>
    Array.from(grid.subarray(y * width, (y + 1) * width), cell => cell === 2 ? '#' : '.').join(''));
  mkdirSync(join(output, id), { recursive: true });
  writeFileSync(join(output, id, 'solution.txt'), rows.join('\n') + '\n');
}
