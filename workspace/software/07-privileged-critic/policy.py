# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Load a 4x32x32x2 actor from a checkpoint or an actor.h, and check C parity."""
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import torch

import common  # noqa: F401
from rl.ppo_trainer import build_mlp


def _new_actor():
    return build_mlp(4, 2, 2, 32, output_std=0.01)


def actor_from_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    actor = _new_actor()
    actor.load_state_dict({k[len("actor_mean."):]: v for k, v in state.items()
                           if k.startswith("actor_mean.")})
    return actor.eval()


def actor_from_header(path):
    text = Path(path).read_text()
    actor = _new_actor()
    with torch.no_grad():
        for i, layer in enumerate([actor[0], actor[2], actor[4]]):
            for name, param in (("weight", layer.weight), ("bias", layer.bias)):
                body = re.search(rf"layer{i}_{name}\[\d+\]\s*=\s*\{{(.*?)\}};", text, re.S).group(1)
                values = [float(v.strip().rstrip("f")) for v in body.split(",") if v.strip()]
                param.copy_(torch.tensor(values, dtype=torch.float32).reshape(param.shape))
    return actor.eval()


class NumpyActor:
    """Deterministic actor as the firmware runs it: mean action clamped to [-1, 1]."""

    def __init__(self, actor):
        self.layers = [(l.weight.detach().numpy().copy(), l.bias.detach().numpy().copy())
                       for l in (actor[0], actor[2], actor[4])]

    def __call__(self, obs):
        x = obs
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.tanh(x)
        return np.clip(x, -1.0, 1.0)


def c_parity(header_path, actor, n=1000, seed=0):
    """Compile actor.h with gcc and return the max abs error against the PyTorch actor."""
    rng = np.random.default_rng(seed)
    obs = (rng.uniform(-1, 1, (n, 4)) * np.array([0.6, 5.0, 30.0, 30.0])).astype(np.float32)
    harness = (
        '#include <stdio.h>\n#include "actor.h"\n'
        "int main(void) { float o[4], a[2];\n"
        '  while (scanf("%f %f %f %f", &o[0], &o[1], &o[2], &o[3]) == 4) {\n'
        '    actor_forward(o, a); printf("%.9g %.9g\\n", a[0], a[1]); }\n'
        "  return 0; }\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "actor.h").write_text(Path(header_path).read_text())
        (tmp / "main.c").write_text(harness)
        subprocess.run(["gcc", "-O2", "main.c", "-o", "harness", "-lm"], cwd=tmp, check=True)
        stdin = "\n".join(" ".join(f"{v:.9g}" for v in row) for row in obs)
        out = subprocess.run([str(tmp / "harness")], input=stdin, text=True,
                             capture_output=True, check=True).stdout
    c_actions = np.array([line.split() for line in out.split("\n") if line], dtype=np.float32)
    with torch.no_grad():
        py_actions = actor(torch.from_numpy(obs)).numpy()
    assert c_actions.shape == py_actions.shape
    return float(np.abs(c_actions - py_actions).max())
