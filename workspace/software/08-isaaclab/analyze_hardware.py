# SPDX-License-Identifier: Apache-2.0
"""
Metrics for the hardware protocol (results/hardware_protocol.md) from dashboard CSV logs (100 Hz rows, state 1 = running):
time to fall (first row with state 2 after running, or the run length if it never tipped), drift (net wheel rotation in
rad, and metres at the 22.5 mm wheel radius), hunting (dominant frequency and peak-to-peak amplitude of the wheel velocity,
from the Welch spectrum of the running samples), action roughness (mean absolute change of the action between rows).

    python analyze_hardware.py log1.csv log2.csv ... [--out results/hardware_metrics.md]
Works on the logs in 07-privileged-critic/results/hardware/ as a check.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy import signal

R = 0.0225
DT = 0.01


def read(path):
    label = Path(path).stem
    rows = []
    header = None
    for line in Path(path).read_text().splitlines():
        if line.startswith("# label"):
            label = line.split(";")[0].replace("# label", "").strip()
        elif line.startswith("#") or not line.strip():
            continue
        elif header is None:
            header = line.split(",")
        else:
            rows.append([float(x) if x else np.nan for x in line.split(",")])
    return label, header, np.array(rows)


def metrics(path):
    label, header, a = read(path)
    col = {n: i for i, n in enumerate(header)}
    state = a[:, col["state"]]
    run = state == 1
    t = (a[:, col["t_ms"]] - a[0, col["t_ms"]]) / 1000.0
    out = {"label": label, "rows": len(a)}
    first_run = np.argmax(run) if run.any() else 0
    tipped = np.where((state == 2) & (np.arange(len(a)) > first_run))[0]
    out["time_to_fall_s"] = float(t[tipped[0]] - t[first_run]) if len(tipped) else float(t[-1] - t[first_run])
    out["fell"] = bool(len(tipped))
    end = tipped[0] if len(tipped) else len(a)
    seg = slice(first_run, end)
    vl, vr = a[seg, col["wheel_vel_left"]], a[seg, col["wheel_vel_right"]]
    out["drift_rad_left"], out["drift_rad_right"] = float(vl.sum() * DT), float(vr.sum() * DT)
    out["drift_m"] = float(0.5 * (abs(vl.sum()) + abs(vr.sum())) * DT * R)
    w = 0.5 * (vl + vr)
    if len(w) > 256:
        f, p = signal.welch(w - w.mean(), fs=1 / DT, nperseg=min(512, len(w)))
        k = (f > 0.3) & (f < 20)
        out["hunting_hz"] = float(f[k][np.argmax(p[k])])
    else:
        out["hunting_hz"] = float("nan")
    out["wheel_p2p_rad_s"] = float(np.percentile(w, 97.5) - np.percentile(w, 2.5)) if len(w) else float("nan")
    act = 0.5 * (a[seg, col["action_left"]] + a[seg, col["action_right"]])
    out["action_roughness"] = float(np.mean(np.abs(np.diff(a[seg, col["action_left"]])))) if len(act) > 1 else float("nan")
    out["pitch_abs_rad"] = float(np.mean(np.abs(a[seg, col["pitch"]])))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [metrics(p) for p in args.logs]
    lines = ["| log | fell | time to fall / run (s) | drift (rad L / R) | drift (m) | hunting (Hz) | wheel velocity 95% range (rad/s) | action roughness | mean abs pitch |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']} | {r['fell']} | {r['time_to_fall_s']:.1f} | {r['drift_rad_left']:+.2f} / {r['drift_rad_right']:+.2f} | {r['drift_m']:.3f} | "
                     f"{r['hunting_hz']:.1f} | {r['wheel_p2p_rad_s']:.1f} | {r['action_roughness']:.4f} | {r['pitch_abs_rad']:.3f} |")
    print("\n".join(lines))
    if args.out:
        args.out.write_text("\n".join(lines) + "\n")
