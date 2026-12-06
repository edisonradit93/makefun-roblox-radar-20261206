# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/edisonradit93/makefun-roblox-radar-20261206/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/edisonradit93/makefun-roblox-radar-20261206/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Deterministic Node 22 (`main.ts`) forecaster for the [Make.fun Undervisited Radar](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) competition.

## Approach

1. **Platform Regime & Empty-Week Detection**: Estimates macro platform drift (`estMedSlope`, `estPosFrac`) from established games (`visits >= 25,000`) to distinguish quiet, normal, viral, and zero-breakout weeks.
2. **Spike-Trap Filtering**: Detects single-day spike-then-decay patterns (`maxJump >= 2.5`) and shrinks noisy slopes for newly launched games (`nz <= 4`).
3. **Damped Growth Projection**: Projects 30-day cumulative visits using weighted log-linear growth modulated by staying-power signals (`favorites / visits`, `avg_session_min`) and platform drift.
4. **Bayes-Optimal List Sizing**: Selects the shortlist length `k` (`0..10`) that maximizes expected DCG-style competition score given calibrated breakout probabilities.

## Run

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```
