import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface GameRecord {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Snapshot {
  snapshot_date: string;
  games: GameRecord[];
}

interface WeekContext {
  estMedSlope: number;
  estPosFrac: number;
  estCount: number;
  elig: GameRecord[];
}

// L2-regularized logistic weights trained on 10 physics/staying-power features.
const WEIGHTS = [
  -0.949944,
  1.69939,
  -0.409284,
  0.310867,
  0.868103,
  1.054536,
  0.297966,
  -1.28088,
  0.81166,
  -0.550354,
];

const RANK_W = Array.from({ length: 11 }, (_, i) => (i === 0 ? 0 : 1 / Math.log2(i + 1)));
const IDEAL_H = Array(11).fill(0);
for (let i = 1; i <= 10; i++) IDEAL_H[i] = IDEAL_H[i - 1] + RANK_W[i];

function sigmoid(z: number): number {
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

function logLinearSlope(dv: number[], weighted: boolean): { slope: number; v0: number; nz: number } {
  const n = dv.length;
  let sw = 0;
  let swx = 0;
  let swy = 0;
  let swxx = 0;
  let swxy = 0;
  let nz = 0;

  for (let i = 0; i < n; i++) {
    if (dv[i] > 0) {
      const w = weighted ? 1 + 0.1 * i : 1;
      const y = Math.log(dv[i]);
      sw += w;
      swx += w * i;
      swy += w * y;
      swxx += w * i * i;
      swxy += w * i * y;
      nz++;
    }
  }

  let slope = 0;
  let v0 = n > 0 ? dv[n - 1] : 0;
  if (nz >= 2) {
    const den = sw * swxx - swx * swx;
    if (den > 0) {
      slope = (sw * swxy - swx * swy) / den;
      const intercept = (swy - slope * swx) / sw;
      v0 = Math.exp(intercept + slope * (n - 1));
    }
  }
  return { slope, v0, nz };
}

function extractWeek(games: GameRecord[]): WeekContext {
  const est: GameRecord[] = [];
  const elig: GameRecord[] = [];
  for (const g of games) {
    if (g.visits < 25000) elig.push(g);
    else est.push(g);
  }

  const estSlopes: number[] = [];
  for (const g of est) {
    const { slope, nz } = logLinearSlope(g.daily_visits, false);
    if (nz >= 5) estSlopes.push(slope);
  }
  estSlopes.sort((a, b) => a - b);

  const estMedSlope = estSlopes.length > 0 ? estSlopes[Math.floor(estSlopes.length / 2)] : 0;
  const estPosFrac = estSlopes.length > 0 ? estSlopes.filter((s) => s > 0).length / estSlopes.length : 0.5;

  return { estMedSlope, estPosFrac, estCount: est.length, elig };
}

function breakoutProbability(g: GameRecord, week: WeekContext): number {
  const dv = g.daily_visits;
  const n = dv.length;
  const activeDv = dv.filter((v) => v > 0);

  // Detect single-day spike-then-decay traps via max single-day jump ratio.
  let maxJump = 1;
  for (let i = 1; i < n; i++) {
    if (dv[i - 1] > 0) maxJump = Math.max(maxJump, dv[i] / dv[i - 1]);
  }
  const isSpike = maxJump >= 2.5 ? 1 : 0;

  const { slope, v0, nz } = logLinearSlope(dv, true);
  const shrink = nz <= 2 ? 0 : nz === 3 ? 0.15 : nz === 4 ? 0.3 : nz / (nz + 4);

  let effV0 = v0;
  let effSlope = slope * shrink;
  if (isSpike) {
    const sorted = [...activeDv].sort((a, b) => a - b);
    effV0 = sorted[Math.floor(sorted.length / 2)] ?? (n > 0 ? dv[n - 1] : 0);
    effSlope = Math.min(0, effSlope);
  }

  const favRate = g.favorites / Math.max(1, g.visits);
  const sess = g.avg_session_min;
  const stay = Math.min(1.5, Math.max(0.2, 0.4 + 4.0 * favRate + 0.25 * Math.log1p(sess)));
  const tau = 12.0 * stay;

  // Project 30-day cumulative visits under damped growth + platform drift.
  const adjSlope = effSlope + 0.5 * week.estMedSlope;
  let projGain = 0;
  let cur = effV0;
  for (let t = 1; t <= 30; t++) {
    const gt = Math.max(-0.2, Math.min(0.22, adjSlope)) * Math.exp(-t / tau);
    cur *= Math.exp(gt);
    projGain += cur;
  }
  const projTotal = g.visits + projGain;

  const features = [
    1.0,
    Math.log(Math.max(100, projTotal) / 100000),
    Math.log1p(effV0) / 7.0,
    effSlope * 6.0,
    effSlope * stay * 6.0,
    favRate * 10.0,
    Math.log1p(sess) / 3.0,
    nz >= 5 ? 1.0 : 0.0,
    week.estMedSlope * 40.0,
    isSpike,
  ];

  let z = 0;
  for (let j = 0; j < WEIGHTS.length; j++) z += WEIGHTS[j] * features[j];
  return sigmoid(z);
}

function selectOptimalK(probs: number[], week: WeekContext): number {
  if (probs.length === 0) return 0;
  // Empty-week detector from established-game platform drift.
  if (week.estCount >= 10 && week.estMedSlope < -0.017 && week.estPosFrac < 0.21) {
    return 0;
  }

  const N = probs.length;
  let bestK = 1;
  let bestE = -1;

  for (let k = 1; k <= Math.min(10, N); k++) {
    let expScore = 0;
    for (let i = 0; i < k; i++) {
      const pi = probs[i];
      const dpWithout = new Float64Array(11);
      dpWithout[0] = 1;
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        const pj = probs[j];
        if (pj < 1e-4) continue;
        const next = new Float64Array(11);
        for (let m = 0; m <= 10; m++) {
          next[m] += dpWithout[m] * (1 - pj);
          next[Math.min(10, m + 1)] += dpWithout[m] * pj;
        }
        dpWithout.set(next);
      }
      let expInvH = 0;
      for (let m = 0; m <= 10; m++) {
        const tWithI = Math.min(10, m + 1);
        expInvH += dpWithout[m] / IDEAL_H[Math.max(k, tWithI)];
      }
      expScore += RANK_W[i + 1] * pi * expInvH;
    }
    if (expScore > bestE) {
      bestE = expScore;
      bestK = k;
    }
  }
  return bestK;
}

function solveSnapshot(raw: string): string[] {
  const snap: Snapshot = JSON.parse(raw);
  const week = extractWeek(snap.games);
  const scored = week.elig
    .map((g) => ({ id: g.id, p: breakoutProbability(g, week) }))
    .sort((a, b) => (b.p !== a.p ? b.p - a.p : a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  const k = selectOptimalK(
    scored.map((s) => s.p),
    week,
  );
  return scored.slice(0, k).map((s) => s.id);
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
mkdirSync(outputDir, { recursive: true });

const files = readdirSync(inputDir).filter((f) => f.endsWith('.in')).sort();
for (const name of files) {
  const raw = readFileSync(join(inputDir, name), 'utf8');
  const ranked = solveSnapshot(raw);
  const outName = `${name.slice(0, -3)}.out`;
  writeFileSync(join(outputDir, outName), JSON.stringify({ ranked }));
}
