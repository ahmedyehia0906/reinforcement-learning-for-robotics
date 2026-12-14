<!-- SPDX-License-Identifier: Apache-2.0. Builds on Shawn Hymel's reinforcement-learning-for-robotics. -->
# Privileged-critic PPO for the BALA2 balance bot (simulation only)

**Result: the privileged critic did not help. On average it did worse than the baseline** (3 seeds each), mostly at
weak motor gain. A follow-up tested one explanation (H1: shared gradient clipping throttles the actor when dormant
critic inputs wake up). The evidence does not support it, and the fix for it did not change the ranking.

![falls per seed and variant](results/v2/summary.png)

## What a privileged critic is

PPO trains two networks: the actor, which chooses actions, and the critic, which estimates future reward and is
only used to train the actor. A privileged (asymmetric) critic may also see simulator values that the real robot
cannot measure. The actor still sees only what the robot's sensors provide.

## Why it is safe for sim2real

The actor's interface is unchanged: the same 4 inputs, 2 x 32 tanh layers, 2 outputs in [-1, 1] at 200 Hz, and the
same `actor.h` export. The critic never leaves the PC.

## What the critic sees

The 4 actor inputs, plus 7 noise-free values:

| value | normalization | why it matters |
|---|---|---|
| chassis x, y position | / 0.5 m | the reward penalizes drift, which the old critic could not see |
| forward velocity | / 1.0 m/s | where the robot is heading |
| yaw rate | / 2.0 rad/s | the reward penalizes spinning, which the old critic could not see |
| mass scale | (s - 1) / 0.2 | what kind of robot this episode is |
| friction scale | (s - 1) / 0.5 | what kind of floor this episode has |
| motor gain | (s - 1) / 0.4 | how strong the motors are this episode |

## Task 1 results

Mean [min, max] over seeds. "deployed" is `04-domain-randomization/balance_bot_fixes/actor.h`, **assumed** to be
the policy on the robot. It was not trained here.

| metric | baseline (n=3) | privileged (n=3) | deployed (n=1) |
|---|---|---|---|
| fall rate, whole grid | 0.260 [0.198, 0.308] | 0.372 [0.261, 0.451] | 0.206 |
| fall rate, training range | 0.007 [0.000, 0.022] | 0.132 [0.000, 0.222] | 0.000 |
| fall rate, outside training range | 0.522 [0.404, 0.606] | 0.623 [0.533, 0.690] | 0.421 |
| mean abs pitch (rad) | 0.052 [0.036, 0.068] | 0.057 [0.047, 0.066] | 0.041 |
| final drift (m) | 0.198 [0.060, 0.386] | 0.130 [0.045, 0.212] | 0.069 |
| mean abs action | 0.092 [0.061, 0.130] | 0.085 [0.071, 0.097] | 0.068 |
| fall rate, delay 2 steps | 0.000 | 0.067 [0.000, 0.100] | 0.100 |
| fall rate, delay 3 steps | 0.000 | 0.133 [0.000, 0.200] | 0.600 |
| largest push survived >= 90% (N s) | 0.011 [0.007, 0.015] | 0.009 [0.003, 0.018] | 0.020 |

![fall rate heatmaps](results/fall_rate_heatmaps.png)
![delay sweep](results/delay_sweep.png)
![push test](results/push_test.png)
![learning curves](results/learning_curves.png)

## Task 1 conclusion

- **Low motor gain is where the privileged critic loses.** At gain 0.6, the lower edge of the training range, the
  baseline falls in at most 12% of episodes per mass inside that range, the privileged variant in 50-67%.
- It drifts somewhat less on average, but the seed ranges overlap.
- Three seeds are few and the whole-grid ranges overlap, so this shows no benefit here rather than proving that a
  privileged critic is harmful for this robot.
- One possible reason, **not tested**: a critic that knows the motor gain explains low-gain episodes as expected low
  return, which weakens the pressure on the gain-blind actor to handle them.
- **The new policy is not clearly better than the current one.** The best privileged seed (`privileged_s44`) is
  worse than "deployed" on whole-grid fall rate (0.261 vs 0.206), drift and the push test, and better on 2 and 3
  steps of action delay. I would not flash it expecting an improvement.

## Why the privileged critic lost: diagnosis

**H1:** the critic inputs for mass, friction and motor gain are constant zero until phases 5 and 6, so their weights
stay at initialization. When they start varying the critic's loss spikes, and because actor and critic share one
gradient-norm clip, the actor's update shrinks just when it should learn weak motors. Predictions were written before
looking: `results/v2/predictions.md`.

**The evidence does not support H1**, apart from the dormant weights:

- The dormant weights are confirmed (unchanged from initialization until their phase, all 3 seeds).
- No clear value-loss spike or explained-variance drop at the start of phases 5 and 6.
- At the start of phase 6 the privileged actor's updates were larger, not smaller (`approx_kl` 0.038 / 0.025 / 0.0063
  against 0.0068 / 0.050 / 0.0063 for seeds 42 / 43 / 44).
- Shared clipping does shrink the actor step, but in both variants, and not more in the seeds that failed.

Details: `results/v2/step12_findings.md`, `step1_table.md`, `step2_grad_probe.md`.

![Task 1 training logs](results/v2/step1_logs.png)

## Fix attempt

Actor and critic gradients are clipped separately (`ppo_v2.py`) and the privileged input weights start at zero. Both
variants were retrained with the fixed trainer: seeds 42, 43, 44, same curriculum and steps. Upstream files are
unchanged.

**It did not work.** `privileged_v2` is worse than `baseline_v2` in range and on the whole grid on all 3 seeds, so no
further seeds or ablation were run.

| mean of 3 seeds | baseline | privileged | baseline_v2 | privileged_v2 | current actor.h |
|---|---|---|---|---|---|
| falls, whole grid | 0.260 | 0.372 | 0.269 | 0.393 | 0.206 |
| falls, training range | 0.007 | 0.132 | 0.033 | 0.152 | 0.000 |
| falls, motor gain 0.6 | 0.05 | 0.59 | 0.17 | 0.72 | 0.01 |
| falls, delay 2 / 3 steps | 0.00 / 0.00 | 0.07 / 0.13 | 0.02 / 0.02 | 0.10 / 0.22 | 0.10 / 0.60 |
| largest push survived (N s) | 0.011 | 0.009 | 0.010 | 0.008 | 0.020 |
| final drift (m) | 0.198 | 0.130 | 0.086 | 0.107 | 0.069 |

Every seed: `results/v2/comparison.md`. Notes on the v2 logs: `results/v2/step3_findings.md`.

## Bug found in the upstream environment

Friction randomization below 1.0 does nothing: MuJoCo takes the larger friction of the two touching geoms, so the
wheels' 0.8 overrides a more slippery floor. Verified in `friction_check.py` (`results/v2/friction_check.txt`). A
fixed environment is in `balance_bot_env_friction_fix.py`; no run here used it. Issue text, not posted:
`results/v2/friction_issue_draft.md`.

## Limitations

- 3 seeds per variant; the spread between seeds is as large as most differences.
- `privileged_s44` was chosen using the same evaluation it is reported on.
- The current `actor.h` was not trained here, so comparing with it is not a controlled comparison.
- The push-test impulse steps were refined after the first look at the results.
- Friction below 1.0 was inactive in all runs.

## Next steps

- Retrain with the friction fix, so that slippery floors are actually trained.
- Use more seeds before trusting any difference between variants.
- Test the untested reading of the v2 logs (large actor updates on noisy advantages when motor gain starts varying).
- Separately: train with stronger pushes, where every policy trained here is weaker than the current one.

## How this differs from the plan, and things to know

- **No Docker.** It was not installed on the training PC. Runs used a native Windows Python 3.12 venv with the
  Dockerfile's versions of torch (2.11.0), MuJoCo (3.7.0), Gymnasium (1.2.3), ONNX (1.21.0) and onnxscript (0.7.0),
  on CPU. NumPy was 2.5.5. Plots were made with a second venv that has matplotlib.
- A first launch ran on the GPU by mistake and crashed after phase 1. It was discarded; all results are from one
  complete CPU run per variant and seed.
- Both variants build the actor identically (same initial weights and random stream). Upstream clips the gradient
  norm over actor and critic together, so the critic also affects the actor's step size.
- **Friction randomization below 1.0 likely has no effect** in the upstream environment: MuJoCo takes the larger
  friction of the two touching geoms, and the wheels stay at 0.8. It was left unchanged for both variants.
- The push test applies a 50 ms force at the chassis centre of mass along the heading, with random pushes off.
  Its impulse steps were made finer (0.0025 N s) after the first run showed every trained policy failing at the
  original smallest step, 0.02 N s.
- The delay and push tests keep the rest of the phase-7 randomization on. "Pitch" is the noise-free filtered pitch.
- As upstream, the "best" checkpoint is only chosen every 50 iterations.

## Reproduce

From this folder, in an environment with the Dockerfile's packages (inside the container:
`/workspace/software/07-privileged-critic`; these runs used Windows, not the container):

```sh
python test_priv.py
python run_all.py --jobs 6          # 2 variants x seeds 42 43 44, about 2 h on a 6-core i7-8700K
python eval_robustness.py --jobs 6 --deployed ../04-domain-randomization/balance_bot_fixes/actor.h
python make_report.py
python prepare_firmware.py
```

Follow-up (same folder; the two plot scripts need matplotlib and tensorboard):

```sh
python step1_logs.py
python grad_probe.py
python test_v2.py
python run_all_v2.py --jobs 6
python eval_v2.py --jobs 6 --deployed ../04-domain-randomization/balance_bot_fixes/actor.h
python step1_logs.py --v2
python fig_summary.py
python friction_check.py
```

One run only: `python train.py --variant privileged --seed 42 --out runs/privileged_s42`.
On Windows set `PYTHONUTF8=1` first. `test_priv.py` and `prepare_firmware.py` need `gcc`.

## Hardware

**Hardware: not yet tested, firmware prepared in `firmware/`, only `actor.h` differs** (seed `privileged_s44`, see
`results/firmware_diff.txt`). It was compiled for `m5stack_fire` with ESP32 core 3.3.12 and never uploaded.
Arduino requires the folder and `.ino` names to match, so copy the files into a folder named `balance_bot_fixes`
before compiling. Core 4.0.0 fails to build the installed M5Unified library.
