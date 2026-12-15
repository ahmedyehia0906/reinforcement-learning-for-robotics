<!-- SPDX-License-Identifier: Apache-2.0 -->
# Sim-to-Real Privileged-Critic PPO on the M5Stack BALA2 Balancing Robot

An end-to-end **reinforcement learning, sim-to-real transfer, and embedded deployment** study on the **M5Stack BALA2 Fire** (ESP32) two-wheeled balancing robot.

Built on top of Shawn Hymel's `reinforcement-learning-for-robotics` codebase (Apache-2.0), all new work lives in [`workspace/software/07-privileged-critic/`](workspace/software/07-privileged-critic/) while leaving upstream files unmodified:
- Implemented and evaluated an **asymmetric (privileged-critic) PPO** agent in **MuJoCo** across a 7-phase curriculum, two trainer architectures (shared vs. separate actor/critic gradient clipping), and 12 multi-seed training runs.
- Built a **multi-policy 200 Hz ESP32 firmware** (`actor.h` C export) and a **921,600-baud real-time web telemetry dashboard** with live policy hot-switching, parameter sliders, safety watchdog, and CSV logging.
- Diagnosed and reported **two sim-to-real environment bugs upstream** ([#2](https://github.com/ShawnHymel/reinforcement-learning-for-robotics/issues/2), [#3](https://github.com/ShawnHymel/reinforcement-learning-for-robotics/issues/3)) and quantified how **2.99 rad/s encoder quantization** interacts with learned policy Jacobians on hardware.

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

---

## References

1. **Upstream Base Repository & Video Series:** S. Hymel, [*reinforcement-learning-for-robotics*](https://github.com/ShawnHymel/reinforcement-learning-for-robotics) (Apache-2.0) and [Reinforcement Learning for Robotics Video Series](https://www.youtube.com/watch?v=zsdceSTRBl4&list=PLYExBrZNJeQg&index=1).
2. **Proximal Policy Optimization (PPO):** J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, *"Proximal Policy Optimization Algorithms,"* arXiv:1707.06347, 2017.
3. **Asymmetric Actor-Critic:** L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, and P. Abbeel, *"Asymmetric Actor Critic for Image-Based Robot Learning,"* Robotics: Science and Systems (RSS), 2018.
4. **MuJoCo:** E. Todorov, T. Erez, and Y. Tassa, *"MuJoCo: A Physics Engine for Model-Based Control,"* IEEE/RSJ IROS, 2012.
5. **Hardware Platform:** [M5Stack BALA2 Fire](https://docs.m5stack.com/en/app/bala2) (ESP32, 6-axis IMU, dual encoded DC motors).

---

## License

All software in this repository, unless otherwise noted, is licensed under the [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) license.
