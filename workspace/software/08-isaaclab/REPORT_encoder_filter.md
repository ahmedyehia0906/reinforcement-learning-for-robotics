# Encoder, output filter and smoothness penalties in training (2026-12-20)

Simulation only. Nothing about these policies is tested on the robot yet. Predictions were written before training
(`results/predictions_encoder_filter.md`, not edited). Tables: `results/enc_filter_eval.md`; code: `bala2_env.py` (new
options, off by default), `train_isaac.py`, `eval_enc_filter.py`, `summarize_enc_filter.py`.

## 1. Bottom line

- **On normal motors, the new `enc4_filt_pen` policy beats the old Isaac policies at the settings tuned on the robot** (jerk
  0.009 against 0.010, pitch wobble 0.54 to 0.60 degrees against 1.15 to 1.19, wheel speed RMS 0.6 to 0.7 against
  0.8), with no deadband and a plain boost of 1.
- **On weak motors with a dead zone it is worse.** The new smooth policies fall on weak motors (gain x0.6, dead zone 0.05)
  where the old tuned Isaac policies do not. The mechanism is likely that training never had a dead zone, and the
  penalized policies use small commands that a dead zone swallows (not tested directly).
- **The encoder alone already helps a lot**: `enc1` is 2 to 3x less jerky than the old Isaac policies at default settings
  (0.16 to 0.21 against 0.42), is robust on weak motors with the boost raised to 1.5, and needs no tuning.
- **Penalties without the output filter did not work** here: with the strengths I chose, `enc1_pen` and `enc4_pen` fell
  on normal motors in 4 of 30 runs each and hunt (drift 40 to 80 cm).
- Whether any of this holds on the robot is not known. The old tuned policies were 2 to 3x rougher on the robot than in the
  same simulation.

## 2. What was trained

Baseline critic, 3 seeds each, 28M steps, 32768 envs, the E2 recipe. Penalty strengths were fixed before training and not
changed (action change 0.05, pitch rate 0.02 above 0.5 rad/s).

| name | wheel velocity | output filter | penalties | deploy with |
|---|---|---|---|---|
| `enc1` | encoder counts, 1 step | none | none | `vel_n` 1, alpha 0 |
| `enc1_pen` | encoder counts, 1 step | none | yes | `vel_n` 1, alpha 0 |
| `enc4_pen` | encoder counts, 4 steps | none | yes | `vel_n` 4, alpha 0 |
| `enc4_filt_pen` | encoder counts, 4 steps | alpha 0.7 | yes | `vel_n` 4, alpha 0.7 |

Environment changes (all off by default; with them off, the Isaac parity run is identical to before, max difference 0):
encoder counts with a random start position inside a count and no Gaussian wheel noise; the firmware's output low-pass in
the loop; `0.05 x sum((output - last output)^2)`; `0.02 x max(|pitch rate| - 0.5, 0)^2`. The old reward had no pitch-rate
term. Checks: velocity is a whole multiple of the count step, the filter matches its formula (`enc_check_isaac.py`).

Two training runs at once did not fit in this GPU's memory (four launches crashed at start and were redone); the 12 runs went
one at a time, 5 to 5.5 minutes each.

## 3. Evaluation

MuJoCo with the firmware's encoder, window, filter, deadband and boost; held-out seeds 3000+; 10 episodes of 10 s per cell.
Plants: nominal; weak motor (extra gain 0.6, dead zone 0.05); weaker motor (0.4, 0.10). Old policies run at their defaults and at
the robot-tuned settings (boost 1.25, alpha 0.86, deadband 0.21, `vel_n` 4); new ones at the settings they were trained for.
Seed selection followed the rule written before training.

![new against old](results/enc_filter_eval.png)

Normal motors, selected seed of each new variant (mean over 3 seeds in `results/enc_filter_eval.md`):

| policy | settings | falls | action change | pitch wobble (deg) | wheel RMS (rad/s) |
|---|---|---|---|---|---|
| `deployed` | defaults | 0/10 | 0.068 | 1.33 | 1.15 |
| `baseline_v2_s43` | defaults | 0/10 | 0.031 | 1.03 | 0.88 |
| `isaac_baseline` | defaults | 0/10 | 0.418 | 0.73 | 1.77 |
| `isaac_baseline` | robot-tuned | 0/10 | 0.0099 | 1.15 | 0.76 |
| `isaac_privileged` | robot-tuned | 0/10 | 0.0104 | 1.19 | 0.85 |
| `enc1` (seed 0) | defaults | 0/10 | 0.157 | 0.41 | 0.92 |
| `enc1_pen` (seed 2) | defaults | 0/10 | 0.065 | 1.24 | 2.57 |
| `enc4_pen` (seed 2) | `vel_n` 4 | 0/10 | 0.026 | 0.49 | 4.69 |
| `enc4_filt_pen` (seed 0) | `vel_n` 4, alpha 0.7 | 0/10 | **0.0086** | **0.60** | **0.61** |

Mean over 3 seeds (all runs): `enc1` 0.206 / 0.60 deg; `enc1_pen` 0.071 / 1.65 deg and 4 falls; `enc4_pen` 0.027 / 1.27 deg and 4
falls; `enc4_filt_pen` 0.0091 / 0.54 deg and no falls.

![falls by plant](results/enc_filter_falls.png)

Weak and weaker motors (share of episodes that fell): the old Isaac policies at the tuned settings 0% and 0%; at defaults
0% and 15%. `enc1` own settings 0% and 70%; `enc4_filt_pen` 93% and 100%; `enc1_pen` and `enc4_pen` 100% and 100%.

**Post hoc, not in the plan:** with boost 1.5 (what the robot needed for the older policies), `enc1` has no falls on any
plant including the weaker motor; `enc4_filt_pen` falls 17% on the weak motor and 100% on the weaker one; the penalty
variants without the filter still fall. I added this after seeing the first results; it was not part of the plan.

## 4. Predictions against outcomes

| prediction | outcome |
|---|---|
| `enc1` stays jerky, 0.15 to 0.30 at defaults | held (0.157 to 0.206 mean over seeds) |
| penalties cut jerk (`enc1_pen` 0.03 to 0.10, wobble above 0.8 deg); order `enc1` > `enc1_pen` > `enc4_pen` > `enc4_filt_pen` | held (0.206 > 0.071 > 0.027 > 0.009) |
| best new variant equals or beats old tuned on jerk, wobble and wheel RMS (50%) | held on normal motors |
| new at its own defaults less jerky than old at its defaults (90%) | held |
| a variant at `vel_n` 1, alpha 0 reaches `deployed`'s 0.048 (35%) | no (0.157 and 0.065) |
| `enc4_filt_pen` at `vel_n` 4, alpha 0.7 reaches 0.048 (60%) | yes (0.009) |
| no falls on normal motors for every variant (90%) | **wrong**: `enc1_pen` and `enc4_pen` fell 4 of 30 each |
| new policies fall no more than old ones on weak motors (65%) | **wrong**: they fall far more |
| robot: less jerky than old Isaac at defaults (70%); beats old tuned on the robot (40%) | not tested |

## 5. What I think

- The smoothness penalties plus a filter in the loop make a policy that is calmer than any tuned old policy on the nominal
  plant, but also less able to push through a weak or dead-zone motor. The old tuned policies got through with a large
  boost and a deadband, and training for them never needed a dead zone because the old policies take big commands.
- The training had no dead zone and only a mild weak-motor range (0.6 to 1.0). The robot needed boost 1.24 to 1.67, so it
  probably sits at the weak end or beyond. The next experiment that makes sense is to measure the real motor (gain, dead zone,
  lag) with the wheels in the air, put that range into training, and rerun `enc4_filt_pen` and `enc1`.
- Penalty strengths and the filter value (0.7) were single guesses. A lighter penalty is the cheapest thing to try if the
  dead-zone retraining is not wanted.

## 6. For the robot

All four selected policies are in the dashboard firmware (slots 5 to 8: `enc1`, `enc1_pen`, `enc4_pen`, `enc4_filt_pen`), next to the five
old ones; the firmware is compiled and **not flashed**. The page shows the intended `vel_n` and alpha when a policy is selected.
Suggested order: `enc4_filt_pen` at `vel_n` 4, alpha 0.7, boost 1 and then 1.25; `enc1` at defaults and with boost 1.25.
