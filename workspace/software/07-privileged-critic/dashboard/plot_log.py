# SPDX-License-Identifier: Apache-2.0
"""
Plot recorded hardware logs: pitch, pitch rate, wheel velocities and policy action against time.

    python plot_log.py hardware_logs/<file>.csv [more.csv ...] [--from 2 --to 12]

Writes <file>.png next to each CSV. Several CSVs are overlaid in one figure (with --overlay). Needs matplotlib and pandas-free CSV reading.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIGNALS = [("pitch", "Pitch (rad)"), ("pitch_rate", "Pitch rate (rad/s)"),
           ("wheel_vel_left", "Left wheel velocity (rad/s)"), ("wheel_vel_right", "Right wheel velocity (rad/s)"),
           ("action_left", "Action left (-1..1)"), ("action_right", "Action right (-1..1)")]


def load(path):
    header, label = None, path.stem
    rows = []
    for line in open(path):
        if line.startswith("# label"):
            label = line.split(";")[0][8:]
        if line.startswith("#"):
            continue
        parts = line.strip().split(",")
        if header is None:
            header = parts
        else:
            rows.append(dict(zip(header, parts)))
    t0 = float(rows[0]["t_ms"])
    return label, {k: [float(r[k]) for r in rows] for k in header}, t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--overlay", action="store_true", help="draw all files in one figure")
    parser.add_argument("--from", dest="t_from", type=float, default=0.0)
    parser.add_argument("--to", dest="t_to", type=float, default=float("inf"))
    args = parser.parse_args()

    groups = [args.files] if args.overlay else [[f] for f in args.files]
    for group in groups:
        fig, axes = plt.subplots(len(SIGNALS), 1, figsize=(9, 11), sharex=True)
        for f in group:
            label, d, t0 = load(f)
            t = [(x - t0) / 1000 for x in d["t_ms"]]
            keep = [i for i, x in enumerate(t) if args.t_from <= x <= args.t_to]
            for ax, (key, title) in zip(axes, SIGNALS):
                ax.plot([t[i] for i in keep], [d[key][i] for i in keep], lw=1, label=label)
                ax.set_ylabel(title, fontsize=8)
                ax.grid(color="#e5e5e5")
        if len(group) == 1:   # shade the time the motors were running
            on = [i for i in keep if d["state"][i] == 1]
            if on:
                for ax in axes:
                    ax.axvspan(t[on[0]], t[on[-1]], color="green", alpha=0.07)
        axes[-1].set_xlabel("time (s)")
        if len(group) > 1:
            axes[0].legend(fontsize=8)
        axes[0].set_title(group[0].stem if len(group) == 1 else "overlay", fontsize=10)
        fig.tight_layout()
        out = group[0].with_suffix(".png") if len(group) == 1 else group[0].with_name("overlay.png")
        fig.savefig(out, dpi=130)
        print(out)


if __name__ == "__main__":
    main()
