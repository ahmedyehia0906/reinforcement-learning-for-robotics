# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""
Measure how the shared gradient-norm clip splits between actor and critic at the start of phase 6,
using only the saved Task 1 checkpoints. No optimizer step is taken.

    python grad_probe.py
"""
import numpy as np
import torch

import common
from asym_agent import AsymmetricAgent
from ppo_v2 import ACTOR_PREFIXES, collect_rollout, minibatch_loss
from train import apply_phase, make_config, make_envs

SEEDS = [42, 43, 44]
FEATURES = ["x", "y", "fwd_vel", "yaw_rate", "mass", "friction", "gain"]
PROBE_SEED = 12345


def phase6_envs():
    envs = make_envs()
    dr = None
    for phase in range(2, 7):
        dr = apply_phase(phase, envs, dr)
    return envs


def norm(parameters):
    return float(torch.linalg.vector_norm(torch.stack(
        [torch.linalg.vector_norm(p.grad) for p in parameters])))


def probe(variant, seed):
    config = make_config(seed, variant)
    agent = AsymmetricAgent(config, privileged_critic=variant == "privileged")
    agent.load_state_dict(torch.load(common.HERE / "runs" / f"{variant}_s{seed}" / "phase5.cleanrl_model",
                                     weights_only=True))
    envs = phase6_envs()
    torch.manual_seed(PROBE_SEED)
    np.random.seed(PROBE_SEED)
    batch = collect_rollout(agent, envs, config, PROBE_SEED)
    envs.close()

    actor = [p for n, p in agent.named_parameters() if n.startswith(ACTOR_PREFIXES)]
    critic = [p for n, p in agent.named_parameters() if n.startswith("critic.")]
    size = config.num_envs * config.num_steps
    minibatch = size // config.num_minibatches
    indices = np.random.permutation(size)
    rows = []
    for start in range(0, size, minibatch):
        agent.zero_grad()
        minibatch_loss(agent, config, batch, indices[start:start + minibatch]).backward()
        a, c = norm(actor), norm(critic)
        total = float(np.hypot(a, c))
        factor = min(1.0, config.max_grad_norm / total)
        rows.append((c, a, total, c / total, factor, a * factor,
                     min(1.0, config.max_grad_norm / a) * a))
    return np.array(rows)


def weight_norms(seed):
    """Critic first-layer column norms of the privileged inputs: init, end of phase 4, end of phase 5."""
    config = make_config(seed, "privileged")
    torch.manual_seed(seed)
    init = AsymmetricAgent(config, True).critic[0].weight.detach()[:, 4:]
    stages = {"init": init}
    for phase in (4, 5):
        state = torch.load(common.HERE / "runs" / f"privileged_s{seed}" / f"phase{phase}.cleanrl_model",
                           weights_only=True)
        stages[f"end of phase {phase}"] = state["critic.0.weight"][:, 4:]
    return stages


def main():
    torch.set_num_threads(1)
    lines = ["# Gradient probe at the start of phase 6", "",
             "Phase-5 checkpoint, one 8 x 2048 rollout with motor gain 0.6-1.0, 32 minibatches, no optimizer "
             "step. Medians over minibatches. `actor step` is the actor gradient norm after clipping: "
             "shared clip (as trained) against a separate clip (the proposed fix).", "",
             "| run | critic norm | actor norm | total | critic share | clip factor | actor step, shared | "
             "actor step, separate |", "|---|---|---|---|---|---|---|---|"]
    for variant in ("baseline", "privileged"):
        for seed in SEEDS:
            median = np.median(probe(variant, seed), axis=0)
            lines.append(f"| {variant} s{seed} | " + " | ".join(f"{v:.3g}" for v in median) + " |")
            print(lines[-1], flush=True)

    lines += ["", "# Critic first-layer weight norms on the privileged inputs", "",
              "| seed | stage | " + " | ".join(FEATURES) + " |", "|---|---|" + "---|" * len(FEATURES)]
    for seed in SEEDS:
        stages = weight_norms(seed)
        for stage, weights in stages.items():
            cells = []
            for i in range(len(FEATURES)):
                same = stage != "init" and torch.equal(weights[:, i], stages["init"][:, i])
                cells.append(f"{float(weights[:, i].norm()):.4f}" + (" (= init)" if same else ""))
            lines.append(f"| {seed} | {stage} | " + " | ".join(cells) + " |")
    out = common.HERE / "results" / "v2" / "step2_grad_probe.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
