# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
The 7-phase curriculum of 04-domain-randomization/train_with_ppo_dr.ipynb, headless.

    python train.py --variant privileged --seed 42 --out runs/privileged_s42
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import gymnasium as gym
import torch

import common
from asym_agent import AsymmetricAgent
from balance_bot_env_priv import DomainRandomConfig, PrivilegedBalanceBotEnv
from rl.onnx_actor_to_c import export_onnx_actor_to_c
from rl.ppo_trainer import PPOConfig, export_actor_onnx, export_tb_plots_as_csv, train

NUM_ENVS = 8
STEPS_PER_ENV = 500_000


def make_config(seed, variant, steps_per_env=STEPS_PER_ENV):
    """Values copied from the notebook's "Configure PPO" cell."""
    return PPOConfig(
        exp_name=f"{variant}-phase-1", env_id="BalanceBot-v0", seed=seed, num_envs=NUM_ENVS,
        actor_hidden_layers=2, actor_hidden_size=32,
        critic_hidden_layers=2, critic_hidden_size=32,
        total_timesteps=NUM_ENVS * steps_per_env, num_steps=2048, num_minibatches=32,
        update_epochs=10, anneal_lr=True, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
        clip_coef=0.2, value_clip=1.0, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
        checkpoint_interval=50, save_model=True, timestep=0.000,
        cuda=False,  # CPU, as in Dockerfile.cpu (the notebook's container has no GPU)
    )


def make_envs(num_envs=NUM_ENVS):
    def factory():
        env = PrivilegedBalanceBotEnv(
            mjcf_path=common.MJCF_PATH, render_mode=None,
            pitch_penalty_coef=0.5, action_penalty_coef=0.01,
            position_penalty_coef=0.0, yaw_penalty_coef=0.0,
        )
        return gym.wrappers.RecordEpisodeStatistics(env)
    return gym.vector.SyncVectorEnv([factory for _ in range(num_envs)])


def apply_phase(phase, envs, dr):
    """Apply the changes the notebook makes before training `phase`. Returns the DR config."""
    if phase == 2:
        for wrapper in envs.envs:
            wrapper.env.position_penalty_coef = 0.001
            wrapper.env.yaw_penalty_coef = 0.1
    if phase == 3:
        dr = DomainRandomConfig(
            pitch_noise_std_dev=0.01, pitch_rate_noise_std_dev=0.01,
            wheel_vel_noise_std_dev=0.1, action_delay_steps=1, action_delay_random=True,
        )
    elif phase == 4:
        dr.motor_noise_scale = 0.02
        dr.push_prob = 0.005
        dr.push_force_max_n = 0.3
    elif phase == 5:
        dr.mass_scale_range = (0.8, 1.2)
        dr.friction_scale_range = (0.5, 1.5)
    elif phase == 6:
        dr.motor_gain_range = (0.6, 1.0)
    elif phase == 7:
        dr.ridge_prob = 0.05
        dr.ridge_torque_max_nm = 0.005
    if phase >= 3:
        for wrapper in envs.envs:
            wrapper.env.dr = dr
    return dr


def final_dr():
    """Phase-7 domain randomization settings, for tests and evaluation."""
    class _Envs:
        envs = []
    dr = None
    for phase in range(3, 8):
        dr = apply_phase(phase, _Envs, dr)
    return dr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["baseline", "privileged"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps-per-env", type=int, default=STEPS_PER_ENV)
    parser.add_argument("--phases", type=int, default=7)
    parser.add_argument("--checkpoint-interval", type=int, default=50, help="for smoke tests")
    args = parser.parse_args()

    torch.set_num_threads(1)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)  # upstream train() writes to ./runs

    config = make_config(args.seed, args.variant, args.steps_per_env)
    config.checkpoint_interval = args.checkpoint_interval
    envs = make_envs()
    # Upstream creates the agent inside train() right after seeding; do the same here.
    torch.manual_seed(args.seed)
    agent = AsymmetricAgent(config, privileged_critic=args.variant == "privileged")

    dr = None
    timings = {}
    for phase in range(1, args.phases + 1):
        config.exp_name = f"{args.variant}-phase-{phase}"
        dr = apply_phase(phase, envs, dr)
        start = time.time()
        result = train(config, envs=envs, agent=agent)
        timings[phase] = time.time() - start
        agent = result.agent
        best = result.best_model_path
        if best is not None:
            agent.load_state_dict(torch.load(best, weights_only=True))
        export_tb_plots_as_csv(result.checkpoint_dir.resolve())
        metrics = result.checkpoint_dir / "charts_metrics.csv"
        if metrics.exists():
            shutil.copy(metrics, out / f"phase{phase}_charts.csv")
        torch.save(agent.state_dict(), out / f"phase{phase}.cleanrl_model")
        (out / "timings.json").write_text(json.dumps(timings, indent=2))
        print(f"PHASE {phase} DONE in {timings[phase]:.0f}s", flush=True)
    envs.close()

    checkpoint = out / "best_model.cleanrl_model"
    torch.save(agent.state_dict(), checkpoint)
    export_actor_onnx(checkpoint, out / "actor.onnx", obs_size=4, action_size=2,
                      num_hidden_layers=2, hidden_layer_size=32)
    export_onnx_actor_to_c(out / "actor.onnx", out / "actor.h")
    (out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
