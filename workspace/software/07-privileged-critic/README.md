<!-- SPDX-License-Identifier: Apache-2.0. Builds on Shawn Hymel's reinforcement-learning-for-robotics. -->
# Privileged-critic PPO for the M5Stack BALA2

I tested an asymmetric ("privileged") critic for PPO on the BALA2 balancing robot, first in simulation and then on the
real robot. Along the way I found two sim-to-real issues in the upstream environment (friction randomization below 1.0
is inactive; the simulated wheel velocity is continuous while the firmware's is quantized) and built a live dashboard
for switching policies, tuning parameters and recording telemetry over serial. Result: **the privileged critic did not
help** in simulation (3 seeds per variant), and on the robot both policies I tried balanced, with the privileged one
twitchier and drifting more.

![falls per seed and variant](results/v2/summary.png)

**Everything in this folder is new; upstream files are unmodified apart from a short section at the top of the root
README.** Terminology: "first round" is the upstream trainer (`train.py`), "second round" is the separate-clipping
trainer (`train_v2.py`).

## Block diagrams

**Pipeline**

```mermaid
flowchart LR
    ENV["MuJoCo env<br/>domain randomization"] --> PPO["PPO<br/>actor: 4 inputs<br/>critic: 11 inputs"]
    PPO --> CKPT["best checkpoint"]
    CKPT --> ONNX["ONNX"]
    ONNX --> HDR["actor.h"]
    HDR --> FW["ESP32 firmware<br/>200 Hz"]
    FW <-->|serial 921600 baud| DASH["dashboard"]
    DASH --> CSV["CSV logs"]
    CSV --> AN["analysis scripts"]
    AN -.-> ENV
```

**Asymmetric actor-critic**

```mermaid
flowchart LR
    subgraph Deployed["Deployed on the robot"]
        S["pitch, pitch rate,<br/>wheel velocity L, R"] --> A["Actor<br/>2 x 32 tanh"]
        A --> ACT["left / right action"]
    end
    subgraph TrainOnly["Training only"]
        S --> C["Critic<br/>11 inputs"]
        P["x, y, forward velocity, yaw rate,<br/>mass, friction, motor gain"] --> C
        C --> V["value estimate"]
    end
    V -.->|advantage| A
```

**Firmware control loop (200 Hz)**

```mermaid
flowchart LR
    IMU["IMU"] --> CF["complementary filter"] --> PIT["pitch, pitch rate"]
    ENC["encoders"] --> Q["wheel velocity =<br/>delta ticks x 2pi/420 / 0.005<br/>(quantized: 2.99 rad/s per tick)"]
    PIT --> POL["actor"]
    Q --> POL
    POL --> MOT["boost / trim / deadband"] --> MOTORS["motors"]
    POL -.-> TEL["telemetry 100 Hz"]
    PIT -.-> TEL
    Q -.-> TEL
```

**Dashboard**

```mermaid
flowchart LR
    B["browser page<br/>(plots, sliders, buttons)"] <-->|HTTP + SSE| SRV["dashboard_server.py"]
    SRV <-->|serial| FW["firmware<br/>3 policies, live parameters"]
    FW -->|"T lines, 100 Hz"| SRV
    SRV --> LOG["CSV log<br/>(parameters in every row)"]
```

## What a privileged critic is

PPO trains an actor (chooses actions) and a critic (estimates future reward; used only during training). A privileged
critic may also see simulator values the robot cannot measure. The actor still sees only the 4 sensor values, so the
deployed network, its 200 Hz loop and its `actor.h` export are unchanged. The critic's 7 extra inputs, noise-free:
chassis x, y (/ 0.5 m), forward velocity (/ 1 m/s), yaw rate (/ 2 rad/s), mass scale, friction scale and motor gain
(each centred on 1 and scaled by its range).

## Experiments

Evaluation (all rounds): grid of motor gain 0.4-1.0 x mass 0.7-1.3, 20 episodes of 2000 steps each, base seed 1000.
"In range" is gain >= 0.6 and mass 0.8-1.2 (the training range). Plus an action-delay sweep and a push test.
"deployed" is `04-domain-randomization/balance_bot_fixes/actor.h`, which I **assumed** to be what was on the robot;
I did not train it.

### 1. First round: privileged against baseline

- **Hypothesis:** a critic that sees mass, friction, gain and drift learns a better value function and so a more
  robust actor.
- **Result:** mean [min, max] over seeds 42, 43, 44.

| metric | baseline (n=3) | privileged (n=3) | deployed (n=1) |
|---|---|---|---|
| falls, whole grid | 0.260 [0.198, 0.308] | 0.372 [0.261, 0.451] | 0.206 |
| falls, training range | 0.007 [0.000, 0.022] | 0.132 [0.000, 0.222] | 0.000 |
| falls, outside training range | 0.522 [0.404, 0.606] | 0.623 [0.533, 0.690] | 0.421 |
| falls, delay 3 steps | 0.000 | 0.133 [0.000, 0.200] | 0.600 |
| largest push survived >= 90% (N s) | 0.011 | 0.009 | 0.020 |
| final drift (m) | 0.198 | 0.130 | 0.069 |

- **Interpretation:** no benefit; the loss is concentrated at low motor gain (at gain 0.6 the baseline falls in at most
  12% of episodes per mass in range, the privileged variant in 50-67%). It drifts somewhat less. Seed ranges overlap, so
  this shows no benefit here, not that privileged critics are harmful. The best privileged seed (`privileged_s44`)
  is worse than "deployed" on whole-grid falls (0.261 vs 0.206).

![fall rate heatmaps](results/fall_rate_heatmaps.png)

### 2. Diagnosis: why did the privileged critic lose?

- **Hypothesis H1** (predictions written before looking: `results/v2/predictions.md`): the critic's mass, friction and
  gain inputs are zero until phases 5-6, so their weights stay at initialization; when they start varying the critic
  loss spikes, and because actor and critic share one gradient-norm clip (0.5) the actor's step shrinks just when it
  should learn weak motors.
- **Result:** not supported, apart from the dormant weights. No clear value-loss spike or explained-variance drop; at
  the start of phase 6 the privileged actor's updates were larger, not smaller (`approx_kl` 0.038 / 0.025 / 0.0063 vs
  0.0068 / 0.050 / 0.0063); shared clipping shrinks the actor step in both variants, and not more in the failing seeds.
- **Fix attempt:** separate clipping for actor and critic and zero-initialized privileged inputs (`ppo_v2.py`), both
  variants retrained on seeds 42-44. `privileged_v2` was worse than `baseline_v2` on 3 of 3 seeds, so the ranking did
  not change and I ran no further seeds.

| mean of 3 seeds | baseline | privileged | baseline_v2 | privileged_v2 | deployed |
|---|---|---|---|---|---|
| falls, whole grid | 0.260 | 0.372 | 0.269 | 0.393 | 0.206 |
| falls, training range | 0.007 | 0.132 | 0.033 | 0.152 | 0.000 |
| falls, motor gain 0.6 | 0.05 | 0.59 | 0.17 | 0.72 | 0.01 |
| falls, delay 2 / 3 steps | 0.00 / 0.00 | 0.07 / 0.13 | 0.02 / 0.02 | 0.10 / 0.22 | 0.10 / 0.60 |

- **Interpretation:** an untested reading of the logs is that the critic mis-predicts when motor gain starts varying
  (`approx_kl` jumps to 0.71 and 0.45 in two `privileged_v2` seeds at phase 6) and the actor takes full steps on noisy
  advantages. Details: `results/v2/step12_findings.md`, `step3_findings.md`, `comparison.md`.

![training logs](results/v2/step1_logs.png)

### 3. Pooled evidence over the 12 runs

Pooling both trainers gives 6 runs per variant (`pooled_rank_test.py`, exact permutation test on ranks):

| fall rate | baseline (n=6) | privileged (n=6) | P(privileged falls more) | exact two-sided p |
|---|---|---|---|---|
| in training range | 0.020 | 0.142 | 0.78 | 0.069 |
| gain 0.6 | 0.112 | 0.654 | 0.83 | 0.028 |

Caveat: the two trainers differ, so the 6 runs per variant are not identically distributed, and the evaluation seeds are
shared. This is a descriptive check, not a clean test.

### 4. Hardware first look

- **Setup:** `baseline_v2_s43` (lowest whole-grid falls of the new policies) and `privileged_s44` (the best privileged
  seed), flashed alongside the deployed policy. I recorded no prediction before this session.
- **Result:** both balanced (`baseline_v2_s43` 31 s, surviving a handling-like disturbance of 1.5 rad at 4.4 s;
  `privileged_s44` 25 s, no tip). The privileged run was twitchier (mean abs action 0.082 vs 0.067) and drifted about
  10x more (net wheel rotation -3.1 / -5.2 rad vs -0.3 / -0.4 rad). Loop time 3.1 ms of 5 ms, no dropped steps.
- **Interpretation:** one run each, under unrecorded conditions, so this is **not a ranking**. Logs:
  `results/hardware/*.csv`.

| Baseline (`baseline_v2_s43`, first 12 s) | Privileged (`privileged_s44`, first 12 s) |
| :---: | :---: |
| <img src="docs/hardware_baseline.gif" alt="Baseline hardware run" width="260"/> | <img src="docs/hardware_privileged.gif" alt="Privileged hardware run" width="260"/> |

![hardware comparison](results/hardware/hardware_compare.png)

### 5. Quantization check

- **Hypothesis:** the robot's wheel velocity comes in 2.99 rad/s steps; the simulation's is continuous. A policy that
  reacts more to wheel velocity should twitch more on the robot. Predictions written first:
  `results/hardware/predictions_quantization.md`. Offline analysis only (`quantization_check.py`).
- **Result:** partly supported.
  - Sensitivity to wheel velocity: privileged 1.5-1.7x baseline; to pitch rate 2.1x. One tick moves the privileged
    action by 0.13-0.15.
  - Replaying the same inputs through both actors: privileged twitches 1.4x more.
  - Smoothing wheel velocity (causal average of 40-80 ms) removes 65-89% of the absolute gap. With wheels zeroed a gap
    of 1.75-1.94x remains.
  - Of the 2.3x difference in the logs, about 1.7x comes from the privileged run's jumpier input stream and about 1.4x
    from the policy.
  - Real against simulated wheel velocity: 61-67% exact zeros on the robot against 0% in simulation, spread 3.2 vs
    0.5-0.9 rad/s, bursts to 12-18 rad/s that never occur in simulation at nominal settings.
- **Interpretation:** quantization is one contributor among several; the robot also hunts in a way the simulation does
  not reproduce. Full tables and limitations: `results/hardware/quantization_check.md`.

![wheel-velocity histograms](results/hardware/hardware_hist.png)

A closed-loop test (quantized wheel velocity in the simulator) was not done; see Next steps.

## Issues found in the upstream environment

1. **Friction randomization below 1.0 has no effect.** MuJoCo uses the larger friction of the two touching geoms and the
   wheels are at 0.8, so lowering only the ground does nothing (`friction_check.py`, `results/v2/friction_check.txt`).
   Fix: set `geom_priority` on the ground, or scale the wheels too (`balance_bot_env_friction_fix.py`). Issue text:
   `issues/01_friction.md`. Upstream issue: [ShawnHymel/reinforcement-learning-for-robotics#2](https://github.com/ShawnHymel/reinforcement-learning-for-robotics/issues/2).
2. **Simulated wheel velocity is continuous plus sigma 0.1 noise; the firmware's is quantized** (2.99 rad/s per 5 ms
   tick, 61-67% zeros on the robot). One robot's data, and the policies do balance. Issue text:
   `issues/02_wheel_velocity_quantization.md`. Upstream issue: [ShawnHymel/reinforcement-learning-for-robotics#3](https://github.com/ShawnHymel/reinforcement-learning-for-robotics/issues/3).

## Dashboard

A local web page for the robot: motors on/off, live policy switch (deployed, `privileged_s44`, `baseline_v2_s43`),
sliders for boost, trims, pitch offset, deadband, filter constants and tip threshold (applied immediately, no
flashing), four live plots (pitch, pitch rate, left and right wheel velocity, action) and CSV recording with the
parameters stored in every row. Motors are off at boot and switch off if the page stops sending its heartbeat. The
screenshot shows the plots replaying `privileged_s44.csv` (note the quantization steps in the wheel velocity).

![dashboard plots](docs/dashboard_plots.png)

A standalone static Web Serial + CSV replay version also lives at [`docs/index.html`](../../../docs/index.html) (works directly over USB serial in Chrome/Edge without a Python server, and can be hosted on GitHub Pages). For the local `pyserial` server, run `python dashboard/dashboard_server.py --replay results/hardware/privileged_s44.csv` to try it without a robot. Details, protocol and flashing: `dashboard/README.md`.

## Limitations

- 3 seeds per variant; seed spread is as large as most differences.
- `privileged_s44` and `baseline_v2_s43` were picked as the best seeds using the same evaluation they are reported on
  (selection bias).
- The deployed reference was not trained or controlled by me.
- The push-test impulse steps were refined (to 0.0025 N s) after the first look at the results.
- Friction below 1.0 was inactive in all runs.
- One hardware run per policy, under unrecorded conditions (floor, battery, hand contact); the deployed policy was not
  recorded on the robot.
- Boost and trims were hand-tuned on the robot (boost 1.24, right trim 1.0425).

## Reproduce

From this folder (the Dockerfile's packages: torch, MuJoCo, Gymnasium, ONNX; `gcc` for `test_priv.py`; on Windows set
`PYTHONUTF8=1`):

```sh
python test_priv.py
python run_all.py --jobs 6            # first round: 2 variants x seeds 42 43 44, about 2 h on 6 CPU cores
python eval_robustness.py --jobs 6 --deployed ../04-domain-randomization/balance_bot_fixes/actor.h
python make_report.py
python test_v2.py
python run_all_v2.py --jobs 6         # second round
python eval_v2.py --jobs 6 --deployed ../04-domain-randomization/balance_bot_fixes/actor.h
python step1_logs.py && python grad_probe.py && python fig_summary.py    # need matplotlib, tensorboard
python friction_check.py
python pooled_rank_test.py
python quantization_check.py          # needs results/hardware/*.csv and policies/*.h
```

Robot (M5Stack BALA2 Fire, `esp32:esp32:m5stack_fire`, ESP32 core 3.3.12; core 4.0.0 fails to build M5Unified):

```powershell
.\dashboard\flash.ps1 -Port COM6        # use your port; needs arduino-cli
.\dashboard\start_dashboard.ps1 -Port COM6
```

Trained checkpoints are not committed; the actor weights of the discussed policies are in `policies/`
(`baseline_v2_s43`, `privileged_s44`, `baseline_s44`, the first-round baseline with the same seed as `privileged_s44`).

## Next steps

- Closed-loop quantization test: the policies in simulation with wheel velocity quantized to 2.99 rad/s steps.
- Retrain with firmware-exact encoders.
- Retrain with the friction fix.
- Train with stronger pushes (every policy trained here is weaker than "deployed" in the push test).
- A controlled hardware session: three runs per policy under recorded conditions, deployed policy included.
- A Web Serial version of the dashboard, so it can be hosted as a static page.

## Credits

Built on Shawn Hymel's [reinforcement-learning-for-robotics](https://github.com/ShawnHymel/reinforcement-learning-for-robotics)
and video series (Apache-2.0). Related work that models encoder quantization and motor dynamics for a custom robot:
[AntonSangho/reinforcement-learning-for-robotics-nu54](https://github.com/AntonSangho/reinforcement-learning-for-robotics-nu54).
Licensed under Apache-2.0 (`LICENSE`).
