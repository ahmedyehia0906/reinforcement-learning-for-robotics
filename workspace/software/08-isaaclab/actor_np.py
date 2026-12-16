# SPDX-License-Identifier: Apache-2.0
"""Load an actor.h into numpy and evaluate it (2 x 32 tanh, linear output, the firmware's maths)."""
import re
from pathlib import Path

import numpy as np


class HeaderActor:
    def __init__(self, path):
        text = Path(path).read_text()
        arr = {}
        for name, body in re.findall(r"static const float (\w+)\[\d+\]\s*=\s*\{([^}]*)\}", text):
            arr[name] = np.array([float(x.rstrip("f")) for x in re.findall(r"[-0-9.e+]+f?", body)], dtype=np.float32)
        self.w = [arr[f"layer{i}_weight"] for i in range(3)]
        self.b = [arr[f"layer{i}_bias"] for i in range(3)]
        n_in = 4
        self.w = [self.w[0].reshape(32, n_in), self.w[1].reshape(32, 32), self.w[2].reshape(2, 32)]

    def __call__(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        x = np.tanh(self.w[0] @ x.T + self.b[0][:, None]) if x.ndim == 2 else np.tanh(self.w[0] @ x + self.b[0])
        x = np.tanh(self.w[1] @ x + (self.b[1][:, None] if x.ndim == 2 else self.b[1]))
        y = self.w[2] @ x + (self.b[2][:, None] if x.ndim == 2 else self.b[2])
        return y.T if y.ndim == 2 else y
