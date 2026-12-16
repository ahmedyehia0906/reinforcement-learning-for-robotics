# SPDX-License-Identifier: Apache-2.0
# Builds on Shawn Hymel's reinforcement-learning-for-robotics.
"""Export an rsl_rl actor MLP (4 -> 32 -> 32 -> 2, tanh) to ONNX and to actor.h with the upstream exporter, and check the
C code against PyTorch with gcc (max abs error)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SOFT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOFT))
from rl.onnx_actor_to_c import export_onnx_actor_to_c  # noqa: E402


def plain_actor(actor_model):
    """Sequential(Linear, Tanh, Linear, Tanh, Linear) with the weights of the rsl_rl actor's MLP (mean output)."""
    linears = [m for m in actor_model.mlp.modules() if isinstance(m, nn.Linear)]
    assert len(linears) == 3 and linears[0].in_features == 4 and linears[-1].out_features == 2
    seq = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))
    for dst, src in zip([seq[0], seq[2], seq[4]], linears):
        dst.weight.data.copy_(src.weight.data.cpu()); dst.bias.data.copy_(src.bias.data.cpu())
    return seq.eval().cpu()


def c_parity(header, actor, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    obs = (rng.uniform(-1, 1, (n, 4)) * np.array([0.6, 5.0, 30.0, 30.0])).astype(np.float32)
    harness = ('#include <stdio.h>\n#include "actor.h"\nint main(void){ float o[4], a[2];\n'
               ' while (scanf("%f %f %f %f", &o[0], &o[1], &o[2], &o[3]) == 4) { actor_forward(o, a); printf("%.9g %.9g\\n", a[0], a[1]); }\n return 0; }\n')
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "actor.h").write_text(Path(header).read_text())
        (tmp / "main.c").write_text(harness)
        subprocess.run(["gcc", "-O2", "main.c", "-o", "harness", "-lm"], cwd=tmp, check=True)
        out = subprocess.run([str(tmp / "harness")], input="\n".join(" ".join(f"{v:.9g}" for v in r) for r in obs),
                             text=True, capture_output=True, check=True).stdout
    c_act = np.array([l.split() for l in out.split("\n") if l], dtype=np.float32)
    with torch.no_grad():
        py = actor(torch.from_numpy(obs)).numpy()
    return float(np.abs(c_act - py).max())


def export_actor(actor_model, out_dir, header_name="actor.h"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    actor = plain_actor(actor_model)
    onnx_path = out_dir / "actor.onnx"
    torch.onnx.export(actor, torch.zeros(1, 4), str(onnx_path), input_names=["obs"], output_names=["action"],
                      opset_version=18, dynamo=False)
    header = out_dir / header_name
    export_onnx_actor_to_c(onnx_path, header)
    err = c_parity(header, actor)
    (out_dir / (header_name + ".parity.json")).write_text(json.dumps({"c_vs_torch_max_abs_error": err}))
    assert err < 1e-5, f"C parity error {err}"
    return err
