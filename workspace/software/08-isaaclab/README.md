<!-- SPDX-License-Identifier: Apache-2.0. Builds on Shawn Hymel's reinforcement-learning-for-robotics. -->
# Isaac Lab port of the BALA2 balance bot

Same policy, same observations, actions, reward, domain randomization, network and 200 Hz control as
`04-domain-randomization` and `07-privileged-critic`, trained on the GPU with Isaac Lab and rsl_rl. The write-up with all
results is [`REPORT_isaaclab.md`](REPORT_isaaclab.md); predictions made before training are in
`results/predictions.md`, the rule for choosing the hardware policies in `results/selection_criterion.md` (both written
before the data existed and not edited).

Everything in this folder is new; upstream files and `07-privileged-critic/` are unchanged.

| file | what |
|---|---|
| `bala2_asset.py` | BALA2 articulation from the URDF (cylinder wheel colliders, torque control, MJCF-matched armature, damping, friction) |
| `bala2_env.py` | `DirectRLEnv` port of `balance_bot_env_dr.py` plus the 7 privileged critic inputs and the 7-phase curriculum |
| `train_isaac.py`, `runner_setup.py`, `export_actor.py`, `run_queue.py` | rsl_rl training (7 phases), actor export to ONNX and `actor.h` with a C-vs-PyTorch check, job queue |
| `eval_isaac.py`, `eval_mujoco_isaac.py` | evaluation inside Isaac Lab, and the unchanged 07 MuJoCo evaluation on any `actor.h` |
| `parity_*.py`, `joint_tests_*.py`, `plant_test_*.py`, `mjcf_reference.py`, `asset_check.py` | parity checks against MuJoCo |
| `throughput.py`, `plot_e1.py`, `plot_e3.py`, `analyze_e4.py`, `analysis_lib.py`, `make_sim2sim_table.py` | experiments E1-E5 analysis |
| `play_isaac.py`, `play_mujoco.py`, `make_videos*.py` | videos |
| `prepare_hardware.py`, `analyze_hardware.py`, `firmware/` | firmware prepared (compiled, never flashed), hardware metrics |
| `policies/` | `actor.h` of the two Isaac-trained policies chosen for the robot |
| `results/` | tables (MD), figures (PNG), JSON numbers, videos |

**Update 2026-12-20:** a second round trains with the firmware's encoder counts, the output filter and penalties on the action change and the pitch rate: `REPORT_encoder_filter.md`, `eval_enc_filter.py`, `enc_check_isaac.py`, `summarize_enc_filter.py`, four more policies in `policies/` (`enc1`, `enc1_pen`, `enc4_pen`, `enc4_filt_pen`). The new options of `bala2_env.py` are off by default, so the earlier runs reproduce.

**Update 2026-12-17:** the policies now run on the robot from the five-policy dashboard in `07-privileged-critic/dashboard/`. `jerk_check.py` measures how jerky each policy is when wheel velocity comes in encoder ticks. GIFs are in `docs/`.

## Reproduce (Windows, from this folder)

Isaac Lab runs in the project's `env_isaaclab` Python; the MuJoCo parts in a Python with torch, mujoco and the
`07-privileged-critic` requirements. Add `--kit_args=--/app/vulkan=false` to anything that renders (DirectX 12 on this
driver). Isaac processes need about 4.5 GB RAM each: run at most 3 at once.

```powershell
# parity against MuJoCo
python mjcf_reference.py; python parity_mujoco.py; python parity_isaac.py; python parity_plot.py
# E1 throughput, one env count per process
python throughput.py --num-envs 32768
# one training run (7 phases of 4M steps = 28M)
python train_isaac.py --variant privileged --seed 1 --num-envs 32768 --out runs/isaac/e2_privileged_s1
# E2 and E5 queues
python run_queue.py --name-prefix e2 --seeds 0 1 2 3 4 5 6 7 8 9 --num-envs 32768 --steps-per-phase 4e6 --max-active 2
python run_queue.py --name-prefix e5 --seeds 0 1 2 3 4 --num-envs 32768 --steps-per-phase 4e7 --max-active 1
# evaluation: Isaac side, then the existing MuJoCo evaluation (MuJoCo Python)
python eval_isaac.py --actors runs/isaac/e2_baseline_s1/phase7_actor.pt --seed 2000 --out results/x.json
python eval_mujoco_isaac.py --jobs 4 --out results/mujoco_eval_e2.json e2_baseline_s1=runs/isaac/e2_baseline_s1/actor.h
python analyze_e4.py results/mujoco_eval_e2.json e2 --out results/e4_stats_e2.md
# firmware (compile only) and videos
python select_policies.py results/e2_isaac_eval_seed2000.json; python prepare_hardware.py
python make_videos.py --run runs/isaac/e2_baseline_s1; python make_videos_extra.py
```
