# BALA2 in Isaac Lab: what it added over the MuJoCo/CPU pipeline

Simulation only. Nothing was flashed, pushed or posted. Code, data and figures are in this folder (`README.md` lists them).

**Update 2026-12-20:** a second training round with the encoder, an output filter and smoothness penalties is in `REPORT_encoder_filter.md`.

**Update 2026-12-17:** the two chosen Isaac policies have since been flashed. They balance on the robot and feel more stable but jerky (no telemetry recorded); see `jerk_check.py` and the root README.

## 1. Bottom line

**For this robot and this PC, Isaac Lab plus rsl_rl with very large batches is clearly faster and gave policies that do
better in both simulators. It is not free, and part of the gain may come from the batch size rather than from Isaac Lab.**

| question | answer |
|---|---|
| Faster? | Yes. One 28M-step run takes about 4.5 minutes instead of 2.2 hours (48x in raw training steps/s at 32768 envs). 20 runs took about an hour instead of an estimated 7 hours with 6 CPU runs in parallel. |
| Better policies? | In the unchanged MuJoCo evaluation all 20 Isaac-trained 28M-step policies had **no falls at all**. The best MuJoCo-trained one fell in 16.8% of the whole grid, the deployed policy in 20.6%. |
| More seeds? | 10 per variant instead of 3. |
| Does more scale help? | **No, it hurts.** At 10x the steps (280M), MuJoCo whole-grid falls rose from 0% to 13-14%, and inside Isaac Lab to 39-86% (section 2, E5). |
| Privileged against baseline? | No difference found with 10 seeds each. |
| Where is it not better? | The port and its parity check took most of the hands-on work; the port is not an exact twin of MuJoCo; Windows added crashes, hangs and memory limits (section 5). Nothing is known about the real robot yet. |

Two cautions before reading the numbers:

- **The comparison is not simulator against simulator.** The Isaac runs also use a different trainer (rsl_rl) and a batch
  48 times larger. I did not run MuJoCo with such batches, so I cannot say how much of the gain is Isaac Lab itself.
- **The existing evaluation is saturated** by the Isaac-trained 28M policies (zero falls everywhere), so it cannot rank
  them. The harder stress test in E4 is what separates them.

## 2. Experiments

### E1. Throughput

![throughput](results/e1_throughput.png)

| envs | sim only (steps/s) | training (steps/s) | seconds per PPO iteration | GPU memory (GB) | training vs one MuJoCo run | 28M steps takes |
|---|---|---|---|---|---|---|
| 64 | 3,257 | 2,765 | 0.56 | 3.4 | 1x | 168.8 min |
| 256 | 12,427 | 9,345 | 0.66 | 3.4 | 3x | 49.9 min |
| 1024 | 46,920 | 27,751 | 0.89 | 3.5 | 8x | 16.8 min |
| 4096 | 130,985 | 62,047 | 1.58 | 3.9 | 17x | 7.5 min |
| 8192 | 226,645 | 73,679 | 2.67 | 4.5 | 20x | 6.3 min |
| 16384 | 283,248 | 106,779 | 3.68 | 5.7 | 30x | 4.4 min |
| 32768 | 357,009 | 174,336 | 4.51 | 7.8 | 48x | 2.7 min |
| 65536 | 412,288 | 253,539 | 6.20 | 12.1 | 70x | 1.8 min |
| MuJoCo, one run | | 3,616 | | | 1x | 2.2 h |
| MuJoCo, 6 parallel runs | | 21,695 | | | 6x | 2.2 h for 6 runs |

Phase-7 randomization and the privileged critic. Minibatch settings differ between env counts in this measurement, so
training steps/s is not an exact like-for-like curve. GPU memory is the whole process including Kit.

**Choosing the env count.** Speed rises up to 65536 envs, but quality at a fixed 28M steps does not. Short checks on the
baseline variant with seeds 100 and 101 (not used in E2), Isaac-side whole-grid falls:

| envs | PPO setting | wall-clock | whole-grid falls (Isaac-side) |
|---|---|---|---|
| 1024 | 6144 per minibatch, 5 epochs | 826 s | 0.767 |
| 4096 | 1536 per minibatch, 10 epochs | 1560 s | 0.850 |
| 4096 | 6144, 5 epochs (two seeds) | 386 s, 345 s | 0.259, 0.143 |
| 8192 | 6144, 5 epochs | 280 s | 0.195 |
| 16384 | 6144, 5 epochs | 267 s | 0.107 |
| 32768 | 6144, 5 epochs | 280 s | 0.000 |
| 65536 | 6144, 5 epochs | 245 s | 0.000, but large actions (mean 0.22) and drift 0.25 m |

I chose **32768 envs, 24 steps, 5 epochs, 6144 samples per minibatch**. This rests on one or two seeds per setting.

### E2. Matched budget, 10 seeds per variant

28M steps (4M per phase, same 7 phases), 42 PPO iterations. Each run took 256-295 s with two running at once. A first-round
MuJoCo run took about 7,750 s with six running at once. Results of the unchanged MuJoCo evaluation are in section 3.

### E3. Time to solution

"Solved" means, on the MuJoCo evaluation, falls in the training range at most 0.02 and whole-grid falls at most 0.260
(the first-round MuJoCo baseline mean). Checked at phase ends only (MuJoCo: phases 4-7, Isaac: phases 1-7).

![time to solution](results/e3_time_to_solution.png)

| pipeline | variant | seed | first phase end that is 'solved' | wall-clock at that point | final (phase 7) in-range / whole-grid falls |
|---|---|---|---|---|---|
| MuJoCo / CPU (6 runs in parallel) | baseline | 42 | not within the 28M-step budget | - | 0.000 / 0.272 |
| MuJoCo / CPU (6 runs in parallel) | baseline | 43 | phase 6 | 111.1 min | 0.000 / 0.198 |
| MuJoCo / CPU (6 runs in parallel) | baseline | 44 | not within the 28M-step budget | - | 0.022 / 0.308 |
| MuJoCo / CPU (6 runs in parallel) | privileged | 42 | not within the 28M-step budget | - | 0.222 / 0.451 |
| MuJoCo / CPU (6 runs in parallel) | privileged | 43 | not within the 28M-step budget | - | 0.174 / 0.405 |
| MuJoCo / CPU (6 runs in parallel) | privileged | 44 | not within the 28M-step budget | - | 0.000 / 0.261 |
| Isaac Lab (32768 envs) | baseline | 1 | phase 1 | 0.6 min | 0.000 / 0.000 |
| Isaac Lab (32768 envs) | baseline | 2 | phase 1 | 0.7 min | 0.000 / 0.000 |
| Isaac Lab (32768 envs) | baseline | 3 | phase 1 | 0.7 min | 0.000 / 0.000 |
| Isaac Lab (32768 envs) | privileged | 1 | phase 1 | 0.6 min | 0.000 / 0.000 |
| Isaac Lab (32768 envs) | privileged | 2 | phase 1 | 0.7 min | 0.000 / 0.000 |
| Isaac Lab (32768 envs) | privileged | 3 | phase 1 | 0.7 min | 0.000 / 0.000 |

All six Isaac runs checked were solved at the end of **phase 1**, which has no randomization. That says as much about the
evaluation being easy for these policies as about training speed.

### E4. Privileged against baseline with 10 seeds

n = 10 baseline, 10 privileged runs. Mean [min, max]; p = exact two-sided Mann-Whitney U, delta = Cliff's delta (privileged vs baseline, + means privileged larger), CI = bootstrap 95% CI of the mean difference.

| metric | baseline | privileged | diff (priv - base) [95% CI] | p | Cliff's delta |
|---|---|---|---|---|---|
| falls, whole grid | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| falls, training range | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| falls, outside training range | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| falls, gain 0.6 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| falls, gain 0.4 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| final drift (m) | 0.018 [0.004, 0.044] | 0.016 [0.005, 0.065] | -0.002 [-0.015, +0.013] | 1.000 | +0.00 |
| mean abs pitch (rad) | 0.013 [0.004, 0.024] | 0.013 [0.004, 0.024] | -0.000 [-0.006, +0.006] | 0.910 | +0.04 |
| mean abs action | 0.060 [0.050, 0.073] | 0.057 [0.044, 0.086] | -0.003 [-0.010, +0.006] | 0.345 | -0.26 |
| falls, delay 2 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| falls, delay 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| largest push survived (N s) | 0.037 [0.028, 0.040] | 0.036 [0.025, 0.040] | -0.001 [-0.005, +0.003] | 0.709 | -0.10 |

The standard evaluation gives no information on falls (both are zero). Harder conditions, same evaluation code:

Extended MuJoCo stress (same eval code, harder conditions: motor gains [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6], delays [3, 4, 5, 6, 8] steps, push impulses 0.04-0.2 N s). n = 10 baseline, 10 privileged. Mean [min, max]; p = exact Mann-Whitney U (two-sided); delta = Cliff's delta (privileged vs baseline).

| condition | baseline | privileged | diff (priv - base) [95% CI] | p | Cliff's delta |
|---|---|---|---|---|---|
| whole grid | 0.098 [0.000, 0.277] | 0.071 [0.000, 0.236] | -0.027 [-0.095, +0.041] | 0.427 | -0.22 |
| gain 0.2 | 0.565 [0.000, 1.000] | 0.411 [0.000, 1.000] | -0.154 [-0.490, +0.199] | 0.405 | -0.23 |
| gain 0.25 | 0.115 [0.000, 0.936] | 0.086 [0.000, 0.714] | -0.029 [-0.264, +0.176] | 0.428 | -0.18 |
| gain 0.3 | 0.005 [0.000, 0.050] | 0.000 [0.000, 0.000] | -0.005 [-0.015, +0.000] | 0.368 | -0.10 |
| gain 0.35 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| gain 0.4 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| gain 0.5 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| gain 0.6 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| delay 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| delay 4 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 1.000 | +0.00 |
| delay 5 | 0.005 [0.000, 0.050] | 0.000 [0.000, 0.000] | -0.005 [-0.015, +0.000] | 0.368 | -0.10 |
| delay 6 | 0.070 [0.000, 0.400] | 0.020 [0.000, 0.100] | -0.050 [-0.145, +0.025] | 0.881 | +0.04 |
| delay 8 | 0.335 [0.000, 1.000] | 0.350 [0.000, 1.000] | +0.015 [-0.320, +0.350] | 1.000 | +0.00 |
| largest push survived | 0.024 [0.000, 0.040] | 0.020 [0.000, 0.040] | -0.004 [-0.020, +0.012] | 0.693 | -0.10 |
| drift (m) | 0.047 [0.008, 0.113] | 0.047 [0.009, 0.159] | -0.000 [-0.034, +0.036] | 0.910 | -0.04 |

A push value of 0 means the policy did not survive the smallest impulse of the stress test (0.04 N s).

**Verdict:** the privileged critic no longer loses, and it does not win. This does not show the two are equal; 10 seeds
rule out only large differences.

### E5. 10x the steps (280M), 5 seeds per variant

**Ten times the steps made the policies worse, in both simulators.**

- In MuJoCo, whole-grid falls go from 0.000 to 0.130 (baseline) and 0.140 (privileged), almost all at low motor gain: 76%
  falls at gain 0.4, which is outside the training range. The survived push roughly halves.
- Inside Isaac Lab the damage is far larger: whole-grid falls of 0.39-0.86, with nearly every robot falling at motor gain
  0.6, which is inside the training range (`results/isaac_eval_seed1000_e5.json`).
- The one thing that did not get worse is tolerance of long action delays (no significant difference).
- Privileged and baseline do not differ at 280M either.

Mean [min, max] over seeds; p = exact Mann-Whitney U (two-sided), E5 against E2 of the same variant.

#### baseline: E5 (280M steps, n=5) against E2 (28M steps, n=10)

| metric | E2 (28M) | E5 (280M) | diff (E5 - E2) | p |
|---|---|---|---|---|
| falls, whole grid | 0.000 [0.000, 0.000] | 0.130 [0.080, 0.196] | +0.130 | 0.000 |
| falls, training range | 0.000 [0.000, 0.000] | 0.002 [0.000, 0.012] | +0.002 | 0.203 |
| falls, gain 0.4 | 0.000 [0.000, 0.000] | 0.756 [0.543, 0.950] | +0.756 | 0.000 |
| falls, delay 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 | 1.000 |
| largest push survived (N s) | 0.037 [0.028, 0.040] | 0.019 [0.010, 0.022] | -0.018 | 0.002 |
| final drift (m) | 0.018 [0.004, 0.044] | 0.038 [0.027, 0.061] | +0.020 | 0.019 |
| mean abs action | 0.060 [0.050, 0.073] | 0.055 [0.049, 0.066] | -0.005 | 0.206 |
| stress whole grid | 0.098 [0.000, 0.277] | 0.678 [0.590, 0.764] | +0.580 | 0.001 |
| stress gain 0.2 | 0.565 [0.000, 1.000] | 1.000 [1.000, 1.000] | +0.435 | 0.005 |
| stress gain 0.25 | 0.115 [0.000, 0.936] | 0.989 [0.957, 1.000] | +0.874 | 0.002 |
| stress delay 6 | 0.070 [0.000, 0.400] | 0.000 [0.000, 0.000] | -0.070 | 0.352 |
| stress delay 8 | 0.335 [0.000, 1.000] | 0.100 [0.000, 0.450] | -0.235 | 0.205 |
| stress push (largest survived, 0 = below 0.04) | 0.024 [0.000, 0.040] | 0.000 [0.000, 0.000] | -0.024 | 0.037 |

#### privileged: E5 (280M steps, n=5) against E2 (28M steps, n=10)

| metric | E2 (28M) | E5 (280M) | diff (E5 - E2) | p |
|---|---|---|---|---|
| falls, whole grid | 0.000 [0.000, 0.000] | 0.140 [0.094, 0.196] | +0.140 | 0.000 |
| falls, training range | 0.000 [0.000, 0.000] | 0.007 [0.000, 0.024] | +0.007 | 0.049 |
| falls, gain 0.4 | 0.000 [0.000, 0.000] | 0.759 [0.607, 0.964] | +0.759 | 0.000 |
| falls, delay 3 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.000 | 1.000 |
| largest push survived (N s) | 0.036 [0.025, 0.040] | 0.017 [0.013, 0.020] | -0.019 | 0.002 |
| final drift (m) | 0.016 [0.005, 0.065] | 0.051 [0.029, 0.069] | +0.034 | 0.005 |
| mean abs action | 0.057 [0.044, 0.086] | 0.059 [0.049, 0.077] | +0.002 | 0.768 |
| stress whole grid | 0.071 [0.000, 0.236] | 0.679 [0.630, 0.744] | +0.608 | 0.003 |
| stress gain 0.2 | 0.411 [0.000, 1.000] | 0.987 [0.936, 1.000] | +0.576 | 0.007 |
| stress gain 0.25 | 0.086 [0.000, 0.714] | 0.987 [0.957, 1.000] | +0.901 | 0.001 |
| stress delay 6 | 0.020 [0.000, 0.100] | 0.000 [0.000, 0.000] | -0.020 | 0.219 |
| stress delay 8 | 0.350 [0.000, 1.000] | 0.030 [0.000, 0.100] | -0.320 | 0.175 |
| stress push (largest survived, 0 = below 0.04) | 0.020 [0.000, 0.040] | 0.000 [0.000, 0.000] | -0.020 | 0.072 |

#### baseline against privileged within E5 (n=5 and 5)

| metric | baseline | privileged | p |
|---|---|---|---|
| falls, whole grid | 0.130 [0.080, 0.196] | 0.140 [0.094, 0.196] | 0.753 |
| falls, training range | 0.002 [0.000, 0.012] | 0.007 [0.000, 0.024] | 0.607 |
| falls, gain 0.4 | 0.756 [0.543, 0.950] | 0.759 [0.607, 0.964] | 1.000 |
| drift (m) | 0.038 [0.027, 0.061] | 0.051 [0.029, 0.069] | 0.222 |
| mean abs action | 0.055 [0.049, 0.066] | 0.059 [0.049, 0.077] | 0.690 |
| largest push survived | 0.019 [0.010, 0.022] | 0.017 [0.013, 0.020] | 0.455 |

![training curves](results/training_curves.png)

In the E5 runs the exploration noise collapses (action std about 0.003, against 0.25 when an E2 run stops) and falls
reappear in training late in the run. A likely reading, **not tested**: with no entropy bonus the policy becomes
near-deterministic and specializes to the training range. No remedy was tried.

## 3. Sim-to-sim

Existing evaluation, unchanged (motor gain 0.4-1.0 x mass 0.7-1.3, 20 episodes of 10 s, delay sweep, push test, seed base
1000). Mean [min, max] over seeds.

![sim to sim](results/sim2sim.png)

| policies | falls, whole grid | falls, training range | falls, gain 0.6 | falls, delay 3 | push survived (N s) | drift (m) | mean abs action |
|---|---|---|---|---|---|---|---|
| MuJoCo-trained baseline (3 seeds) | 0.260 [0.198, 0.308] | 0.007 [0.000, 0.022] | 0.052 [0.000, 0.157] | 0.000 [0.000, 0.000] | 0.011 [0.007, 0.015] | 0.198 [0.060, 0.386] | 0.092 [0.061, 0.130] |
| MuJoCo-trained privileged (3 seeds) | 0.372 [0.261, 0.451] | 0.132 [0.000, 0.222] | 0.586 [0.000, 1.000] | 0.133 [0.000, 0.200] | 0.009 [0.003, 0.018] | 0.130 [0.045, 0.212] | 0.085 [0.071, 0.097] |
| MuJoCo-trained baseline_v2 (3 seeds) | 0.269 [0.168, 0.328] | 0.033 [0.000, 0.052] | 0.171 [0.000, 0.293] | 0.017 [0.000, 0.050] | 0.010 [0.007, 0.013] | 0.086 [0.016, 0.201] | 0.068 [0.047, 0.100] |
| MuJoCo-trained privileged_v2 (3 seeds) | 0.393 [0.320, 0.447] | 0.152 [0.046, 0.218] | 0.721 [0.293, 0.986] | 0.217 [0.000, 0.600] | 0.008 [0.007, 0.010] | 0.107 [0.075, 0.155] | 0.076 [0.062, 0.090] |
| deployed actor.h (1) | 0.206 | 0.000 | 0.007 | 0.600 | 0.020 | 0.069 | 0.068 |
| Isaac-trained, E2: 28M steps, baseline (10 seeds) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.037 [0.028, 0.040] | 0.018 [0.004, 0.044] | 0.060 [0.050, 0.073] |
| Isaac-trained, E2: 28M steps, privileged (10 seeds) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.036 [0.025, 0.040] | 0.016 [0.005, 0.065] | 0.057 [0.044, 0.086] |
| Isaac-trained, E5: 280M steps, baseline (5 seeds) | 0.130 [0.080, 0.196] | 0.002 [0.000, 0.012] | 0.014 [0.000, 0.071] | 0.000 [0.000, 0.000] | 0.019 [0.010, 0.022] | 0.038 [0.027, 0.061] | 0.055 [0.049, 0.066] |
| Isaac-trained, E5: 280M steps, privileged (5 seeds) | 0.140 [0.094, 0.196] | 0.007 [0.000, 0.024] | 0.039 [0.000, 0.129] | 0.000 [0.000, 0.000] | 0.017 [0.013, 0.020] | 0.051 [0.029, 0.069] | 0.059 [0.049, 0.077] |

**Gap (same actor in Isaac Lab and in MuJoCo).** MuJoCo-trained policies fall more often inside Isaac Lab than inside
MuJoCo (by 0.03 to 0.28 on the whole grid), so Isaac Lab is the harder of the two for them. Isaac-trained 28M policies
do not fall in either; their drift is 3-13x larger in Isaac Lab. Per-actor table: `results/sim2sim_gap.md`. The 280M-step policies have by far the
largest gap (0.13-0.14 in MuJoCo, 0.39-0.86 in Isaac Lab), so a good MuJoCo score alone did not show how fragile they are.

**Friction-fixed MuJoCo** (friction below 1.0 works, as in Isaac Lab): Isaac-trained 28M policies still have no falls;
MuJoCo-trained ones get slightly worse (deployed 0.228, `baseline_v2_s43` 0.169).

**Without joint friction** (a check that the policies do not lean on the simulated dry friction): deployed 0.100,
`baseline_v2_s43` 0.045, both selected Isaac policies 0.000 with 0.008-0.009 m drift.

## 4. Videos (`results/videos/`)

| file | what |
|---|---|
| `progress_montage.mp4` | 256 robots: random policy, end of phase 1, end of phase 4, final. After phase 1 all stay standing, so later progress is hardly visible |
| `scale.mp4` | 1024 robots, final policy, camera pulling back |
| `sim_to_sim_side_by_side.mp4` | one actor in Isaac Lab (left) and MuJoCo (right), same push |
| `baseline_vs_privileged.mp4` | same seed and conditions, side by side |

## 5. Differences from the upstream recipe, and parity

**Trainer** (rsl_rl 5.0.1 against upstream's PPO): 32768 envs x 24 steps and 128 minibatches x 5 epochs (upstream 8 x 2048
steps, 32 x 10); actor and critic gradients clipped separately (upstream together); no value clipping (upstream 1.0);
advantages normalized over the batch; the final policy of each phase is kept (upstream reloads the best checkpoint). The
same: network, orthogonal init, initial std 1.0 (state independent), no input normalization, gamma 0.99, lambda 0.95,
clip 0.2, learning rate 3e-4 annealed to zero in each phase, no entropy bonus, max grad norm 0.5. Every exported
`actor.h` passed the C-against-PyTorch check (error below 1e-5).

**Environment:**

- friction randomization works over 0.5-1.5 (in MuJoCo, below 1.0 it has no effect);
- wheel colliders are true cylinders (the 48-sided mesh caused rolling bumps in PhysX);
- joint dry friction is the PhysX coefficient 0.0011, calibrated to the MJCF's 0.001 N m;
- **gyro and wheel velocity are fresh, not one step stale as in MuJoCo.** This breaks "computed exactly like the MuJoCo
  env"; I chose it because the closed loop matched better;
- physics dt 0.005 s, decimation 1;
- rigid PhysX contact against MuJoCo's soft contact.

**Parity** (`results/parity_report.md`): masses, inertias, centres of mass and joint axes match; free-fall joint tests match
within 1%. Closed loop, 128 episodes, both reference actors: no falls in either simulator, pitch and wheel-velocity
amplitude 0.4-1.6x MuJoCo. **It is not an exact match:** `baseline_v2_s43` keeps a small limit cycle and drifts 3.6x more in
Isaac Lab. I judged this good enough to train on. You asked for training only after parity passed, and this was a
judgement call. The privileged inputs were checked for scale and sign (`results/priv_obs_check.md`).

**Versions:** Isaac Sim 5.1.0, Isaac Lab 2.3.2, rsl-rl-lib 5.0.1, torch 2.7.0+cu128, RTX 4060 Ti, driver 610.88. Rendering
needs DirectX 12 (`--kit_args=--/app/vulkan=false`). The stock cartpole trained headless and recorded video.

**Windows problems met:** out of memory with four or more Isaac processes, or two large ones plus anything else; processes
hanging at `app.close()`; a race when several convert the URDF at once; the job queue stopping once on an empty launch.

## 6. Limitations

- No wheel-velocity quantization and no motor model yet. Both matter on the real robot.
- Sim-to-real is untested for every Isaac-trained policy.
- The port differs from MuJoCo as listed above, and friction means something different.
- Trainer and batch size differ from the MuJoCo runs, so gains are not attributable to the simulator alone.
- The standard evaluation is saturated; the stress test was designed after seeing that.
- Env count and PPO settings were chosen from one or two seeds per setting.
- E5 has 5 seeds and one learning-rate schedule.
- Policies for the robot were chosen by the rule in `results/selection_criterion.md` (Isaac-side evaluation, seed 2000,
  written before the E2 results). All candidates had zero falls, so drift decided.

## 7. Predictions against outcomes (`results/predictions.md`, not edited)

| prediction | outcome |
|---|---|
| training 60-150k steps/s at 4096-8192 envs, 15-35x one MuJoCo run | 62-74k, 17-20x: held. Saturation by 8192 envs: wrong, still rising at 65536 |
| a 28M run takes 4-8 minutes | held (4.5 minutes) |
| 4096-env runs worse than MuJoCo at equal steps; 512-1024 envs best for quality | wrong: better, and larger was better up to 32768 |
| solved in 10-30 minutes, 5-10x faster | faster than predicted: within the first phase, under a minute |
| privileged loses or ties (65% for p < 0.1 against it) | tie; the 65% was wrong |
| more scale improves in-range falls and plateaus outside | wrong: clearly worse outside the range, and inside it too when tested in Isaac Lab |
| Isaac-trained policies lose 0.03-0.10 in MuJoCo | wrong for 28M policies: no falls in either |
| parity takes most of the effort, contact is the likeliest mismatch | held |

## 8. Ready for the robot

| item | where |
|---|---|
| Isaac baseline (E2 seed 0) | `policies/isaac_baseline_e2_s0_actor.h` |
| Isaac privileged (E2 seed 5) | `policies/isaac_privileged_e2_s5_actor.h` |
| dashboard firmware, 4 policy slots | `firmware/balance_bot_dashboard_isaac/` (diff: `firmware/dashboard_diff.txt`) |
| upstream sketch with only `actor.h` changed | `firmware/balance_bot_fixes_isaac_baseline/`, `..._privileged/` |
| protocol and metrics | `results/hardware_protocol.md`, `analyze_hardware.py` |

All three sketches compile; none has been uploaded.
