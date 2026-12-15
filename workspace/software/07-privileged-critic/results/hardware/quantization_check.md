# Quantization check: why is `privileged_s44` shakier on the robot than `baseline_v2_s43`?

2026-12-15. Analysis only (no flashing, training or firmware changes). Predictions: `predictions_quantization.md`
(written before running). Code: `quantization_check.py`; every number below is in `quantization_check.json`.

**Hypothesis (H):** the robot's wheel velocity comes in 2.99 rad/s steps, the simulation's is continuous plus noise,
and a policy that reacts more strongly to wheel velocity twitches more.

## Verdict: partly supported

- **Supported:** the privileged policy is 1.5 to 1.7 times more sensitive to wheel velocity than the baseline, it
  twitches 1.4 times more on identical inputs, and smoothing wheel velocity removes 65 to 89% of that gap.
- **Not the whole story:**
  - Of the 2.3 times difference in action change seen in the logs, **about 1.7 times comes from the privileged run
    giving the actors a jumpier input stream** (48% of samples have a tick jump against 31%), and only **about 1.4
    times from the policy itself**.
  - The privileged policy also reacts twice as strongly to pitch rate (gyro), which smoothing the wheels does not
    touch. With wheel velocity set to zero it is still 1.7 to 1.9 times jumpier than the baseline.
  - The simulation's wheel velocities are far calmer than the robot's (section 4), a larger mismatch than the
    quantization itself.
- By the criteria I wrote in advance, the "supported" bar was met on the absolute gap. I rate it "partly" because the
  decomposition above (which I had not planned) shows quantization-driven twitch is only one of several contributors.

## 1. Sensitivity (median |d action / d input| at the running samples of both logs)

Per input, median over samples and both motors. Units: action per rad (pitch) or per rad/s.

| policy | pitch | pitch rate | wheel left | wheel right | one-tick effect (left / right wheel) |
|---|---|---|---|---|---|
| deployed | 0.82 | 0.126 | 0.038 | 0.032 | 0.113 / 0.096 |
| baseline_v2_s43 | 0.95 | 0.053 | 0.033 | 0.025 | 0.099 / 0.075 |
| privileged_s44 | 1.05 | 0.109 | 0.051 | 0.043 | 0.152 / 0.130 |

- Privileged to baseline: wheel velocity 1.54 times (left) and 1.73 times (right); pitch rate 2.1 times.
- Sensitivity times the input's typical spread on the robot (pitch 0.06 rad, rate 0.89 rad/s, wheels about 3.2 rad/s):
  baseline 0.06 / 0.05 / 0.10 / 0.08, privileged 0.06 / 0.10 / 0.16 / 0.14. For both, wheel velocity is the biggest
  contributor to action variation.
- One tick moves the privileged action by 0.13 to 0.15, as large as its typical action spread (0.09).
- Results are nearly the same on each log separately.

## 2. Replay (each log fed offline through all three actors)

Mean absolute action change per logged sample (10 ms), both motors, running samples only.

| log (input stream) | baseline_v2_s43 | privileged_s44 | deployed | logged on robot |
|---|---|---|---|---|
| baseline_v2_s43 log | 0.0309 | 0.0430 | 0.0463 | 0.0309 |
| privileged_s44 log | 0.0526 | 0.0721 | 0.0783 | 0.0720 |

- Check: each actor replayed on its own log reproduces the logged action (mean error 0.00003).
- On identical inputs, privileged is 1.39 times (baseline log) and 1.37 times (privileged log) the baseline.
- The same baseline policy twitches 1.7 times more on the privileged log's inputs than on its own (0.0526 against
  0.0309). The privileged run's inputs were jumpier for any policy.
- The deployed policy is the jumpiest of the three on identical inputs (1.5 times baseline), mostly through its pitch
  rate sensitivity.

Share of the action change on steps where either wheel jumped by at least one tick:

| log | share of samples that are jumps | share of action change on them (baseline / privileged / deployed) |
|---|---|---|
| baseline_v2_s43 log | 31% | 78% / 80% / 79% |
| privileged_s44 log | 49% | 85% / 83% / 82% |

Jump samples carry roughly 1.7 to 2.6 times their share of the action change, for every policy.

## 3. Counterfactual: wheel velocity smoothed (causal moving average, 4 or 8 logged samples = 40 or 80 ms)

Mean absolute action change per sample; `ratio` = privileged / baseline on the same inputs.

| input stream | wheel input | baseline | privileged | deployed | ratio | gap (priv minus base) |
|---|---|---|---|---|---|---|
| baseline log | raw | 0.0309 | 0.0430 | 0.0463 | 1.39 | 0.0121 |
| | average of 4 | 0.0194 | 0.0217 | 0.0221 | 1.12 | 0.0023 |
| | average of 8 | 0.0188 | 0.0201 | 0.0218 | 1.07 | 0.0013 |
| | zeroed | 0.0099 | 0.0173 | 0.0238 | 1.75 | 0.0074 |
| privileged log | raw | 0.0526 | 0.0721 | 0.0783 | 1.37 | 0.0195 |
| | average of 4 | 0.0279 | 0.0348 | 0.0356 | 1.25 | 0.0069 |
| | average of 8 | 0.0274 | 0.0324 | 0.0349 | 1.18 | 0.0050 |
| | zeroed | 0.0156 | 0.0302 | 0.0407 | 1.94 | 0.0146 |

- Smoothing cuts every policy's action change by about 35 to 55%, the privileged one slightly more.
- The absolute gap shrinks by 81 to 89% on the baseline log and 65 to 74% on the privileged log. The ratio shrinks
  less (1.39 to 1.07 to 1.12, and 1.37 to 1.18 to 1.25).
- With wheel velocity zeroed the baseline almost stops twitching (0.0099), but the privileged policy keeps 0.017 to
  0.030 from pitch and pitch rate alone.

## 4. Simulated against real wheel velocity (inputs the policy sees)

Real: running samples of each log, both wheels. Sim: 20 episodes of 10 s per policy at nominal motor gain 1.0 and mass
1.0, with the phase-7 noise (sigma 0.1), no policy fell.

| source | exactly 0 | within 0.1 rad/s | within half a tick (1.5) | std | mean abs | 95th pct abs | max abs | distinct values |
|---|---|---|---|---|---|---|---|---|
| robot, baseline_v2_s43 log | 67% | 67% | 67% | 3.15 | 1.61 | 8.98 | 15.0 | 9 |
| robot, privileged_s44 log | 61% | 61% | 61% | 3.32 | 1.74 | 5.98 | 18.0 | 9 |
| sim, deployed | 0% | 40% | 95% | 0.59 | 0.34 | 1.50 | 4.2 | 4,530 |
| sim, baseline_v2_s43 | 0% | 49% | 89% | 0.90 | 0.43 | 2.45 | 5.0 | 6,748 |
| sim, privileged_s44 | 0% | 10% | 92% | 0.54 | 0.75 | 1.62 | 3.2 | 3,401 |

- The robot's values sit on a 9-point lattice with most samples exactly zero. The sim's are continuous.
- More important: **the robot's wheel velocities are 4 to 6 times more spread out than the sim's** (standard deviation
  about 3.2 against 0.5 to 0.9) and include bursts of 12 to 18 rad/s that never occur in the sim at nominal settings
  (maximum 3 to 5). The robot hunts (periodic bursts), the simulated robot stands almost still.
- Action change per 10 ms in the sim: baseline 0.015, privileged 0.020, deployed 0.016. On the robot: 0.031 and 0.072.
  The privileged policy's gap to the baseline is 1.3 times in sim and 2.3 times on the robot, so the robot amplifies
  the difference.

## Predictions against outcome

| item | predicted | outcome |
|---|---|---|
| wheel sensitivity, privileged against baseline | 1.3 to 2 times | held: 1.5 to 1.7 |
| replay reproduces own log | error under 0.003 | held: 0.00003 |
| identical-input ratio | 1.2 to 1.8 | held: 1.37 to 1.39 |
| jump samples / share of change | 25 to 45% / 55 to 80% | missed: 31% and 49% / 78 to 85% |
| gap shrinks, but not to zero | by a third to a half | missed: shrinks more (65 to 89% absolute) |
| zeroed wheels leaves a gap | yes | held (ratio 1.75 to 1.94) |
| sim: 5 to 20% within 0.1 rad/s | | missed: 10 to 49% |
| sim spread 1 to 4 rad/s, smaller bursts | | missed: sim is calmer (0.5 to 0.9), bursts far smaller |

## Limitations

- **One log per policy**, 25 to 31 s each, under unknown conditions (floor, battery, hand contact). The two logs also
  differ in how much the robot hunted, which is the effect that matters most here.
- Replay is open loop: it shows how an actor would react to those inputs, not what the robot would do with smoothed
  inputs. A real filter adds lag, which could change the balance behaviour. Not tested.
- Logs are 100 Hz, every second control step, so "per step" means 10 ms. Smoothing windows of 4 and 8 logged samples
  are 8 and 16 control steps.
- The robot ran with hand-tuned values (`boost` 1.24, `trim_r` 1.0425) and the sim comparison uses gain 1.0.
- The jump definition uses logged samples, not every control step, so jumps between samples are missed.
- Per-sample Jacobians are local and are medians; nonlinear effects are not covered.
- Nothing here shows what causes the robot's hunting. Wheel quantization, motor gain, latency and friction are all
  candidates.

## What would settle it (not done)

- Closed loop in the sim with the wheel velocity quantized to 2.99 rad/s steps, same policies: does the sim
  reproduce the privileged policy's extra twitch and the hunting?
- Repeat hardware runs (three per policy, same conditions, deployed policy included).
- Retrain with quantized wheel velocity in the simulation.
