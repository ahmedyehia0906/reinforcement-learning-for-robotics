# SPDX-License-Identifier: Apache-2.0
"""Compare the statistical parity runs of MuJoCo and Isaac Lab: table plus figure. Writes results/parity_report.md/png."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
tag = sys.argv[1] if len(sys.argv) > 1 else ""
m = np.load(HERE / "results/parity_stats_mujoco.npz")
i = np.load(HERE / f"results/parity_stats_isaac{tag}.npz")
DT = 0.005


def rms(a):
    return float(np.sqrt(np.nanmean(a ** 2)))


def dom_freq(p):
    """Median over episodes of the dominant frequency (Hz) of the pitch signal in 0.5-5 s, 0.3-30 Hz."""
    out = []
    for e in range(p.shape[0]):
        x = p[e, 100:1000]
        if np.isnan(x).any():
            continue
        x = x - x.mean()
        f = np.fft.rfftfreq(len(x), DT); s = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        k = (f > 0.3) & (f < 30)
        out.append(f[k][np.argmax(s[k])])
    return float(np.median(out)) if out else float("nan")


rows = []
for name in ("deployed", "baseline_v2_s43"):
    for key, label, sl in (("pitch", "RMS pitch (rad)", slice(0, 2000)), ("rate", "RMS pitch rate (rad/s)", slice(0, 2000)),
                           ("wheel", "RMS wheel velocity (rad/s)", slice(0, 2000)), ("action", "RMS action", slice(0, 2000)),
                           ("pitch", "RMS pitch after push (rad)", slice(400, 2000)), ("pitch", "RMS pitch, last 5 s (rad)", slice(1000, 2000))):
        rows.append((name, label, rms(m[f"{name}/{key}"][:, sl]), rms(i[f"{name}/{key}"][:, sl])))
    rows.append((name, "median |final x| (m)", float(np.nanmedian(np.abs(m[f"{name}/x"][:, -1]))), float(np.nanmedian(np.abs(i[f"{name}/x"][:, -1])))))
    rows.append((name, "fall rate", float(m[f"{name}/fell"].mean()), float(i[f"{name}/fell"].mean())))
    rows.append((name, "dominant pitch frequency (Hz)", dom_freq(m[f"{name}/pitch"]), dom_freq(i[f"{name}/pitch"])))
lines = ["| actor | quantity | MuJoCo | Isaac Lab | Isaac / MuJoCo |", "|---|---|---|---|---|"]
for n, l, a, b in rows:
    lines.append(f"| {n} | {l} | {a:.4f} | {b:.4f} | {b / a if a else float('nan'):.2f} |")
text = "\n".join(lines)
print(text)
(HERE / f"results/parity_stats{tag}.md").write_text(text + "\n")
