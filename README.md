<!-- SPDX-License-Identifier: Apache-2.0 -->
# Sim-to-Real Privileged-Critic PPO on the M5Stack BALA2 Balancing Robot

An end-to-end **reinforcement learning, sim-to-real transfer, and embedded deployment** study on the **M5Stack BALA2 Fire** (ESP32) two-wheeled balancing robot.

Built on top of Shawn Hymel's `reinforcement-learning-for-robotics` codebase (Apache-2.0), all new work lives in [`workspace/software/07-privileged-critic/`](workspace/software/07-privileged-critic/) while leaving upstream files unmodified:
- Implemented and evaluated an **asymmetric (privileged-critic) PPO** agent in **MuJoCo** across a 7-phase curriculum, two trainer architectures (shared vs. separate actor/critic gradient clipping), and 12 multi-seed training runs.
- Built a **multi-policy 200 Hz ESP32 firmware** (`actor.h` C export) and a **921,600-baud real-time web telemetry dashboard** with live policy hot-switching, parameter sliders, safety watchdog, and CSV logging.
- Diagnosed and reported **two sim-to-real environment bugs upstream** ([#2](https://github.com/ShawnHymel/reinforcement-learning-for-robotics/issues/2), [#3](https://github.com/ShawnHymel/reinforcement-learning-for-robotics/issues/3)) and quantified how **2.99 rad/s encoder quantization** interacts with learned policy Jacobians on hardware.

---

## New: Training in Isaac Lab (GPU)

The same task, actor, reward, domain randomization and 7-phase curriculum, ported to **Isaac Lab** and trained on one RTX 4060 Ti with **rsl_rl** and 32,768 parallel robots. New work is in [`workspace/software/08-isaaclab/`](workspace/software/08-isaaclab/); full write-up: [`REPORT_isaaclab.md`](workspace/software/08-isaaclab/REPORT_isaaclab.md).

- One 28M-step run takes about **4.5 minutes**, against 2.2 hours for a CPU MuJoCo run.
- Sim-to-sim into the unchanged MuJoCo evaluation: **no falls** in any of 20 Isaac-trained 28M-step policies.
- On the real robot the two chosen policies balance. They felt **much more stable, but visibly jerky**.
- The dashboard firmware now holds **nine policies**, with a 30 s comparison test, a screen-down IMU calibration button, a tunable wheel-velocity window (`vel_n`) and plots of the raw encoder signal against what the policy sees.
- A second Isaac Lab round puts the **real encoder, the output filter and smoothness penalties into training**. In simulation it is smoother; in hands-on tests on the robot the encoder-trained policy `enc1` has been the best so far (see below).

```mermaid
flowchart LR
    ENV["Isaac Lab env<br/>32,768 robots on GPU"] --> PPO["rsl_rl PPO<br/>baseline or privileged critic"]
    PPO --> HDR["actor.h<br/>same 4-input actor"]
    HDR --> S2S["MuJoCo evaluation<br/>(sim-to-sim)"]
    HDR --> FW["ESP32 firmware<br/>200 Hz"]
```

### Isaac Lab policies on the real robot

| Isaac baseline (`isaac_baseline`) | Isaac privileged critic (`isaac_privileged`) |
| :---: | :---: |
| <img src="workspace/software/08-isaaclab/docs/hardware_isaac_baseline.gif" alt="Isaac Lab baseline policy on the BALA2" width="280"/> | <img src="workspace/software/08-isaaclab/docs/hardware_isaac_privileged.gif" alt="Isaac Lab privileged policy on the BALA2" width="280"/> |

These are hands-on videos. No telemetry was recorded for them, so there are no hardware numbers yet.

### During training

**Progress of one policy** (3x speed): random policy, end of phase 1, end of phase 4, final. [Full video](workspace/software/08-isaaclab/results/videos/progress_montage.mp4).

<p align="center"><img src="workspace/software/08-isaaclab/docs/training_progress.gif" alt="Training progress in Isaac Lab" width="640"/></p>

**1,024 robots running the final policy with pushes** ([video](workspace/software/08-isaaclab/results/videos/scale.mp4)):

<p align="center"><img src="workspace/software/08-isaaclab/docs/training_scale.gif" alt="1024 robots in Isaac Lab" width="480"/></p>

**Baseline and privileged critic, same seed and conditions** ([video](workspace/software/08-isaaclab/results/videos/baseline_vs_privileged.mp4)):

<p align="center"><img src="workspace/software/08-isaaclab/docs/baseline_vs_privileged.gif" alt="Baseline and privileged critic side by side" width="800"/></p>

<p align="center"><img src="workspace/software/08-isaaclab/results/training_curves.png" alt="Training curves" width="760"/></p>

**Throughput.** Training speed rises with the number of parallel environments, up to 70x one MuJoCo run at 65,536. Quality at a fixed 28M steps was best at 32,768.

<p align="center"><img src="workspace/software/08-isaaclab/results/e1_throughput.png" alt="Throughput against number of environments" width="760"/></p>

**Time to solution.** All six Isaac runs checked met the "solved" bar at the end of phase 1 (under a minute). That also shows the evaluation is easy for these policies.

<p align="center"><img src="workspace/software/08-isaaclab/results/e3_time_to_solution.png" alt="Time to solution" width="760"/></p>

### Sim-to-sim: Isaac Lab to MuJoCo

Each Isaac-trained actor is exported to `actor.h` and run, unchanged, through the same MuJoCo evaluation used above. One actor, same push, Isaac Lab (left) and MuJoCo (right):

<p align="center"><img src="workspace/software/08-isaaclab/docs/sim_to_sim.gif" alt="The same actor in Isaac Lab and in MuJoCo" width="640"/></p>

| Policies (MuJoCo evaluation, mean over seeds) | Falls, whole grid | Falls, training range | Falls, delay 3 | Push survived (N·s) | Drift (m) |
|---|---|---|---|---|---|
| MuJoCo-trained baseline (3 seeds) | `0.260` | `0.007` | `0.000` | `0.011` | `0.198` |
| MuJoCo-trained privileged (3 seeds) | `0.372` | `0.132` | `0.133` | `0.009` | `0.130` |
| `deployed` (upstream ref) | `0.206` | `0.000` | `0.600` | `0.020` | `0.069` |
| **Isaac 28M steps, baseline** (10 seeds) | `0.000` | `0.000` | `0.000` | `0.037` | `0.018` |
| **Isaac 28M steps, privileged** (10 seeds) | `0.000` | `0.000` | `0.000` | `0.036` | `0.016` |
| Isaac 280M steps, baseline (5 seeds) | `0.130` | `0.002` | `0.000` | `0.019` | `0.038` |
| Isaac 280M steps, privileged (5 seeds) | `0.140` | `0.007` | `0.000` | `0.017` | `0.051` |

<p align="center"><img src="workspace/software/08-isaaclab/results/sim2sim.png" alt="Sim-to-sim results" width="760"/></p>

- **Privileged against baseline:** with 10 seeds each, no difference found.
- **More steps made it worse:** at 280M steps falls came back in MuJoCo (13-14%) and were far higher inside Isaac Lab (39-86%).
- **Not a pure simulator comparison:** the trainer and batch size also differ from the MuJoCo runs, so the gain cannot be credited to Isaac Lab alone.
- **Parity is close, not exact** ([`parity_report.md`](workspace/software/08-isaaclab/results/parity_report.md)).

### Why the Isaac policies are jerky

Training never simulated the encoder: the robot reads wheel velocity in steps of 2.99 rad/s. The reward also penalizes the size of the action, not how fast it changes. The Isaac policies react about 3x harder to pitch than the older ones. In MuJoCo ([`jerk_check.py`](workspace/software/08-isaaclab/jerk_check.py), 10 episodes, no push), mean change of the motor command per step:

| Policy | Smooth wheel speed | Encoder ticks |
|---|---|---|
| `deployed` | `0.015` | `0.048` |
| `baseline_v2_s43` | `0.014` | `0.037` |
| `privileged_s44` | `0.018` | `0.125` |
| `isaac_baseline` | `0.050` | `0.349` |
| `isaac_privileged` | `0.049` | `0.385` |

In the same test `alpha = 0.5` with `boost = 0.7` brought the Isaac policies to `0.050-0.057` with no falls. On the robot, a strong filter, extra boost and a deadband made the Isaac policies usable. The next section retrains with the encoder and filter inside the simulation.

### Retraining with the encoder, an output filter and smoothness penalties

Four variants (baseline critic, 3 seeds each, 28M steps, about 5 minutes per run), trained with the firmware's own encoder arithmetic: wheel velocity from whole encoder counts (random start position inside a count, no extra Gaussian noise), optionally over `vel_n` steps, and the output low-pass in the loop. Two reward terms were added: one on the change of the policy output between steps, one on the pitch rate above 0.5 rad/s (the old reward had none). Predictions were written before training ([`predictions_encoder_filter.md`](workspace/software/08-isaaclab/results/predictions_encoder_filter.md)); full report: [`REPORT_encoder_filter.md`](workspace/software/08-isaaclab/REPORT_encoder_filter.md).

| Policy | Wheel velocity | Output filter | Penalties | Deploy with |
|---|---|---|---|---|
| `enc1` | encoder counts, 1 step | none | none | `vel_n` 1, `alpha` 0 |
| `enc1_pen` | encoder counts, 1 step | none | yes | `vel_n` 1, `alpha` 0 |
| `enc4_pen` | encoder counts, 4 steps | none | yes | `vel_n` 4, `alpha` 0 |
| `enc4_filt_pen` | encoder counts, 4 steps | `alpha` 0.7 | yes | `vel_n` 4, `alpha` 0.7 |

MuJoCo with the firmware's encoder, window, filter, deadband and boost; held-out seeds; 10 episodes of 10 s per policy. Normal motors (selected seed of each new variant; the old policies at their defaults and at the settings tuned on the robot):

| Policy | Settings | Falls | Action change | Pitch wobble | Wheel speed RMS |
|---|---|---|---|---|---|
| `deployed` | defaults | 0/10 | `0.068` | `1.33°` | `1.15` |
| `isaac_baseline` | defaults | 0/10 | `0.418` | `0.73°` | `1.77` |
| `isaac_baseline` | tuned (boost 1.25, alpha 0.86, deadband 0.21, `vel_n` 4) | 0/10 | `0.0099` | `1.15°` | `0.76` |
| **`enc1`** | defaults | 0/10 | `0.157` | `0.41°` | `0.92` |
| `enc1_pen` | defaults | 0/10 | `0.065` | `1.24°` | `2.57` |
| `enc4_pen` | `vel_n` 4 | 0/10 | `0.026` | `0.49°` | `4.69` |
| **`enc4_filt_pen`** | `vel_n` 4, `alpha` 0.7 | 0/10 | `0.0086` | `0.60°` | `0.61` |

<p align="center"><img src="workspace/software/08-isaaclab/results/enc_filter_eval.png" alt="New against old policies" width="760"/></p>

- **The encoder alone helps a lot:** `enc1` is 2 to 3x less jerky than the first Isaac policies at default settings and needs no tuning.
- **`enc4_filt_pen` is the smoothest on normal motors**, beating the old tuned settings without a deadband.
- **Penalties without the output filter did not work** with the strengths chosen: `enc1_pen` and `enc4_pen` fell on normal motors in 4 of 30 runs each and drifted a lot.
- **Weak motors with a dead zone are the weak spot.** On a weaker motor with a dead zone (gain x0.6, dead zone 0.05) the smooth policies fall, while the old tuned ones and `enc1` (with extra boost) do not. Training had no dead zone, which is the likely cause (not tested directly).

<p align="center"><img src="workspace/software/08-isaaclab/results/enc_filter_falls.png" alt="Falls by motor plant" width="680"/></p>

**On the robot (hands-on, no telemetry recorded for this):** the encoder-trained policy `enc1` has been the best so far, and a small deadband makes it work very well. That fits the simulation: the deadband acts like the dead zone that training did not include.

**Dashboard additions:** a `vel_n` slider (wheel velocity over 1 to 8 steps), plots of the raw one-step encoder velocity against what the policy sees, a plot of the policy output against the filtered action, and the four new policies as slots 5 to 8.

---

## Real-Hardware Balancing Results (ESP32 @ 200 Hz)

Both policies exported cleanly via PyTorch → ONNX → C (`actor.h`) and balanced on the physical **M5Stack BALA2** (`3.1 ms` measured loop time within the `5.0 ms` budget, `0` dropped ticks, identical hand-tuned motor parameters):

| Baseline PPO (`baseline_v2_s43`) | Privileged-Critic PPO (`privileged_s44`) |
| :---: | :---: |
| <img src="workspace/software/07-privileged-critic/docs/hardware_baseline.gif" alt="Baseline PPO hardware balancing" width="280"/> | <img src="workspace/software/07-privileged-critic/docs/hardware_privileged.gif" alt="Privileged-Critic PPO hardware balancing" width="280"/> |
| Balanced **31 s** (survived 1.5 rad disturbance at 4.4 s)<br/>Mean \|action\|: `0.067` · Net wheel drift: `-0.3 / -0.4 rad` | Balanced **25 s** (no tip)<br/>Mean \|action\|: `0.082` · Net wheel drift: `-3.1 / -5.2 rad` (~10× drift) |

👉 **[Open the Live Web Serial & Telemetry Dashboard](https://ahmedyehia0906.github.io/reinforcement-learning-for-robotics/)** — interactively replay both recorded hardware runs in your browser or connect directly to a BALA2 over USB serial (`921600` baud, Chrome/Edge).

---

## System Architecture

### End-to-End Sim-to-Real Pipeline
```mermaid
flowchart LR
    ENV["MuJoCo Env<br/>7-Phase Curriculum +<br/>Domain Randomization"] --> PPO["Asymmetric PPO<br/>Actor: 4 inputs<br/>Critic: 11 inputs"]
    PPO --> ONNX["ONNX Export"]
    ONNX --> HDR["C Header (actor.h)<br/>2×32 tanh MLP"]
    HDR --> FW["ESP32 Firmware<br/>200 Hz Control Loop"]
    FW <-->|"UART 921600 baud"| DASH["Live Web Dashboard<br/>Policy Switch + Sliders"]
    DASH --> CSV["100 Hz CSV Telemetry"]
    CSV --> AN["Offline Jacobian &<br/>Quantization Analysis"]
```

### Asymmetric Actor-Critic Design
The **deployed actor** keeps the exact 4-input sensor interface (`2×32 tanh`, 2 actions in `[-1, 1]`) so ESP32 inference cost and firmware export remain unchanged. During training only, the **privileged critic** receives 7 additional noise-free simulator states:

```mermaid
flowchart LR
    subgraph Deployed["Deployed on ESP32 (200 Hz)"]
        S["pitch, pitch rate,<br/>wheel velocity L, R"] --> A["Actor MLP<br/>2 × 32 tanh"]
        A --> ACT["Left / Right Torque Cmd"]
    end
    subgraph TrainOnly["Training Only (MuJoCo)"]
        S --> C["Privileged Critic<br/>11 inputs"]
        P["chassis x, y, forward vel, yaw rate,<br/>mass scale, friction scale, motor gain"] --> C
        C --> V["Value Estimate V(s)"]
    end
    V -.->|"GAE Advantage"| A
```

---

## Key Experimental Results

> **Headline Finding (Honest Negative Result):** Adding privileged state to the critic **did not improve robustness** on this task. Across both trainers and 12 total runs (seeds 42–44), the privileged critic fell more often—especially at low motor gain (`0.6`)—and produced a more velocity-sensitive policy on hardware.

### 1. Simulation Robustness Grid & Diagnosis
Evaluated over a **motor gain (0.4–1.0) × mass (0.7–1.3)** grid (`20 episodes × 2000 steps`, base seed 1000), action-delay sweep (0–3 steps), and impulse push test (`0.0025 N·s` increments):

| Metric (mean of 3 seeds) | `baseline` | `privileged` | `baseline_v2` *(sep. clip)* | `privileged_v2` *(sep. clip)* | `deployed` *(upstream ref)* |
|---|---|---|---|---|---|
| **Fall rate — whole grid** | `0.260` | `0.372` | `0.269` | `0.393` | `0.206` |
| **Fall rate — training range** | `0.007` | `0.132` | `0.033` | `0.152` | `0.000` |
| **Fall rate — motor gain 0.6** | `0.05` | `0.59` | `0.17` | `0.72` | `0.01` |
| **Fall rate — delay 2 / 3 steps** | `0.00 / 0.00` | `0.07 / 0.13` | `0.02 / 0.02` | `0.10 / 0.22` | `0.10 / 0.60` |
| **Largest push survived (N·s)** | `0.011` | `0.009` | — | — | `0.020` |
| **Final drift (m)** | `0.198` | `0.130` | — | — | `0.069` |

- **Hypothesis Testing (H1):** Pre-registered predictions (`results/v2/predictions.md`) tested whether dormant privileged inputs + shared gradient-norm clipping (`0.5`) shrank actor updates when domain randomization turned on in phases 5–6. Gradient probes rejected H1, and retraining with **separate actor/critic clipping + zero-initialized privileged weights** (`ppo_v2.py`) left `privileged_v2` worse on 3/3 seeds.
- **Pooled Permutation Check (12 runs, descriptive):** In-range falls `0.020` vs. `0.142` (`p = 0.069`); motor gain `0.6` falls `0.112` vs. `0.654` (`p = 0.028`).

<p align="center">
  <img src="workspace/software/07-privileged-critic/results/v2/summary.png" alt="Simulation fall rates per seed and variant" width="760"/>
</p>

### 2. Hardware Telemetry & Encoder Quantization Analysis
Offline analysis of the recorded 100 Hz robot logs ([`quantization_check.py`](workspace/software/07-privileged-critic/quantization_check.py)) investigated why `privileged_s44` twitched more than `baseline_v2_s43` on hardware:

- **Sim-to-Real Sensor Gap:** On the ESP32, wheel velocity is computed from discrete quadrature ticks (`delta_ticks * 2π / 420 / 0.005 s` = **`2.99 rad/s` per tick**), yielding **61–67% exact zeros**, std `~3.2 rad/s`, and bursts of `12–18 rad/s` — compared to continuous velocity (`0%` zeros, std `0.5–0.9 rad/s`) in MuJoCo.
- **Policy Sensitivity:** The privileged policy's input Jacobian is **1.5–1.7×** higher wrt. wheel velocity (**2.1×** wrt. pitch rate); a single encoder tick shifts its action by **`0.13–0.15`**.
- **Factor Decomposition:** Replaying identical logs through both actors shows `privileged_s44` is **1.4×** twitchier, while causal wheel-velocity smoothing (`40–80 ms`) removes **65–89%** of the absolute gap.

<p align="center">
  <img src="workspace/software/07-privileged-critic/results/hardware/hardware_compare.png" alt="Hardware telemetry comparison" width="760"/>
</p>

---

## Upstream Sim-to-Real Bugs Found & Reported

1. **Friction Randomization Below 1.0 Inactive in MuJoCo** — MuJoCo takes the maximum friction of contacting geoms; because wheel friction stayed fixed at `0.8`, scaling only ground friction below `1.0` had no physical effect. Verified with [`friction_check.py`](workspace/software/07-privileged-critic/friction_check.py) and fixed in [`balance_bot_env_friction_fix.py`](workspace/software/07-privileged-critic/balance_bot_env_friction_fix.py).
   → Upstream issue: [ShawnHymel/reinforcement-learning-for-robotics#2](https://github.com/ShawnHymel/reinforcement-learning-for-robotics/issues/2)
2. **Quantized Hardware vs. Continuous Simulated Wheel Velocity** — Documented the `2.99 rad/s` discretization gap from real BALA2 logs.
   → Upstream issue: [ShawnHymel/reinforcement-learning-for-robotics#3](https://github.com/ShawnHymel/reinforcement-learning-for-robotics/issues/3)

---

## Live ESP32 Telemetry & Tuning Dashboard

**Live Interactive App:** [ahmedyehia0906.github.io/reinforcement-learning-for-robotics](https://ahmedyehia0906.github.io/reinforcement-learning-for-robotics/) *(source: [`docs/index.html`](docs/index.html))*

Two interfaces speak the same `921600`-baud serial protocol (`balance_bot_dashboard.ino`):
- **Standalone Web Serial & Replay Dashboard ([`docs/index.html`](docs/index.html)):** Zero-backend single-file HTML page that connects directly to the BALA2 over USB via the browser **Web Serial API** (Chrome/Edge) with live policy hot-switching, all 10 sim-to-real tuning sliders, in-browser CSV recording, live window stats, and one-click interactive replay of `baseline_v2_s43.csv` and `privileged_s44.csv` (or any local CSV).
- **Local Python Bridge ([`dashboard/`](workspace/software/07-privileged-critic/dashboard/)):** `dashboard_server.py` + `dashboard.html` for `pyserial` serial bridging and automatic saving to `hardware_logs/`.

Features across both dashboards:
- **Live policy switching** between 3 flashed actors (`deployed`, `privileged_s44`, `baseline_v2_s43`) without reflashing.
- **Real-time parameter sliders** (`boost`, `trim_l`, `trim_r`, `pitch_off`, `deadband`, `alpha`, `comp_alpha`, `tip_thr`, `dir_l`, `dir_r`) logged in every CSV telemetry row.
- **Safety features:** Motors disabled at boot + `1.5 s` host heartbeat watchdog + spacebar emergency stop.

<p align="center">
  <a href="https://ahmedyehia0906.github.io/reinforcement-learning-for-robotics/">
    <img src="workspace/software/07-privileged-critic/docs/dashboard_plots.png" alt="Live telemetry dashboard replaying privileged_s44.csv" width="760"/>
  </a>
</p>

---

## Quick Start & Reproduction

Full experiment details, tables, and scripts are documented in [`workspace/software/07-privileged-critic/README.md`](workspace/software/07-privileged-critic/README.md).

### Try the Interactive Dashboard Without Hardware (Web Serial + Replay)
```bash
# Static HTML dashboard (Web Serial + built-in CSV replay, zero Python dependencies):
python -m http.server 8000 --directory docs
# then open http://localhost:8000 in Chrome or Edge

# Or via the pyserial dashboard server in replay mode:
cd workspace/software/07-privileged-critic
python dashboard/dashboard_server.py --replay results/hardware/privileged_s44.csv
```

### Run Verification Tests & Analysis
```bash
cd workspace/software/07-privileged-critic
python test_priv.py                  # ONNX / C actor.h export parity (requires gcc)
python test_v2.py                    # Separate-clipping PPO unit tests
python friction_check.py             # Reproduce MuJoCo friction-randomization finding
python pooled_rank_test.py           # Exact permutation test across 12 runs
python quantization_check.py         # Offline Jacobian & encoder quantization analysis
```

### Flash & Launch Live Dashboard on M5Stack BALA2 (ESP32 Core 3.3.12)
```powershell
cd workspace\software\07-privileged-critic
.\dashboard\flash.ps1 -Port COM6
.\dashboard\start_dashboard.ps1 -Port COM6
```

### Isaac Lab Training *(optional, NVIDIA GPU)*
Isaac Sim 5.1.0, Isaac Lab 2.3.2, rsl-rl 5.0.1. All commands are in [`workspace/software/08-isaaclab/README.md`](workspace/software/08-isaaclab/README.md).
```powershell
cd workspace\software\08-isaaclab
python train_isaac.py --variant baseline --seed 1 --num-envs 32768 --out runs/isaac/e2_baseline_s1
python jerk_check.py                 # MuJoCo Python: roughness with encoder ticks
# encoder, output filter and penalties in training (one run, then the firmware-style MuJoCo evaluation)
python train_isaac.py --variant baseline --seed 0 --num-envs 32768 --enc-window 4 --act-alpha 0.7 --action-rate-coef 0.05 --pitch-rate-coef 0.02 --out runs/isaac/enc4_filt_pen_s0
python eval_enc_filter.py --jobs 5 --out results/enc_filter_eval.json
```

### Upstream Docker Environment *(optional)*
```bash
docker build -t rl-robotics -f Dockerfile.cpu .
docker run -it --rm -p 3000:3000 -p 6006:6006 -v "${PWD}/workspace:/workspace" --shm-size=2g rl-robotics
```

---

## Honest Limitations

- 3 random seeds per variant per trainer (seed spread overlaps on several metrics); best seeds (`baseline_v2_s43`, `privileged_s44`) were selected on the same evaluation grid (selection bias).
- The upstream `deployed` reference policy was not trained or controlled in this study, and push-test impulse steps were refined (`0.0025 N·s`) after an initial look.
- Friction randomization below `1.0` was inactive during all 12 training runs (discovered afterward).
- Hardware data consists of one run per policy under unrecorded conditions with hand-tuned boost/trim (`boost = 1.2408`, `trim_r = 1.0425`, `deadband = 0.0053`); a closed-loop quantized-encoder simulation test remains future work.
- Isaac Lab policies: sim-to-real is checked by hand only (no recorded telemetry). Wheel-velocity quantization is modelled in the second training round, but motor dynamics (dead zone, weaker gain, lag) are still not; the new smooth policies fall on weak motors in simulation.

---

## References

1. **Upstream Base Repository & Video Series:** S. Hymel, [*reinforcement-learning-for-robotics*](https://github.com/ShawnHymel/reinforcement-learning-for-robotics) (Apache-2.0) and [Reinforcement Learning for Robotics Video Series](https://www.youtube.com/watch?v=zsdceSTRBl4&list=PLYExBrZNJeQg&index=1).
2. **Proximal Policy Optimization (PPO):** J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, *"Proximal Policy Optimization Algorithms,"* arXiv:1707.06347, 2017.
3. **Asymmetric Actor-Critic:** L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, and P. Abbeel, *"Asymmetric Actor Critic for Image-Based Robot Learning,"* Robotics: Science and Systems (RSS), 2018.
4. **MuJoCo:** E. Todorov, T. Erez, and Y. Tassa, *"MuJoCo: A Physics Engine for Model-Based Control,"* IEEE/RSJ IROS, 2012.
5. **Hardware Platform:** [M5Stack BALA2 Fire](https://docs.m5stack.com/en/app/bala2) (ESP32, 6-axis IMU, dual encoded DC motors).
6. **Isaac Lab:** M. Mittal et al., *"Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments,"* IEEE Robotics and Automation Letters, 2023.
7. **rsl_rl:** N. Rudin, D. Hoeller, P. Reist, and M. Hutter, *"Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning,"* CoRL, 2021.

---

## License

All software in this repository, unless otherwise noted, is licensed under the [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) license.
