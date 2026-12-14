# Step 3: separate clipping and zero-initialized privileged inputs

**Result: the fix did not change the ranking.** `privileged_v2` falls more often than `baseline_v2` in the training
range and on the whole grid on all 3 seeds. The condition for running seeds 45 and 46 was at least 2 of 3 seeds the
other way, so no more seeds were run, and the one-change-only ablation was skipped because the fix did not help.

Full table: `comparison.md`. Figure: `summary.png`. Logs: `step3_logs.png`, `step3_table.md`. The six Task 1
policies reproduce `../eval.json` exactly, so old and new numbers are comparable.

| seed | falls, whole grid (baseline_v2 / privileged_v2) | falls, training range | falls, gain 0.6 |
|---|---|---|---|
| 42 | 0.328 / 0.447 | 0.052 / 0.218 | 0.29 / 0.99 |
| 43 | 0.168 / 0.320 | 0.000 / 0.046 | 0.00 / 0.29 |
| 44 | 0.311 / 0.412 | 0.048 / 0.192 | 0.22 / 0.89 |

Against `predictions.md`: this is the "H1 is false" outcome. `privileged_v2` still has seeds that fail at gain 0.6
and is worse than `baseline_v2`. **The evidence from Steps 1-3 does not support H1.**

Also seen:

- At the start of phase 6, `approx_kl` jumps to 0.71 and 0.45 in `privileged_v2` seeds 42 and 44 (0.008-0.010 in
  `baseline_v2`), and the episodic return of all three `privileged_v2` seeds drops to 1400-2100. A possible reading,
  **not tested**: the critic mis-predicts when motor gain starts varying, and with separate clipping the actor takes
  full-size steps on those noisy advantages.
- Separate clipping did not clearly help or hurt the baseline: in-range falls 0.007 -> 0.033, gain 0.6 0.05 -> 0.17,
  whole grid 0.260 -> 0.269 (means of 3 seeds, overlapping ranges).
