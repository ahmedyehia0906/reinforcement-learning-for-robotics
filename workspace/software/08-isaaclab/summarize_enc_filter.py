# SPDX-License-Identifier: Apache-2.0
"""Tables, seed selection and a figure from results/enc_filter_eval_old.json and enc_filter_eval_new.json.

Selection inside a variant (fixed before training, results/predictions_encoder_filter.md): among seeds with no falls on
the nominal plant, the lowest action change; ties go to the lowest pitch wobble.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE / "results"
rows = []
for f in ("enc_filter_eval_old.json", "enc_filter_eval_new.json"):
    if (R / f).exists():
        rows += json.loads((R / f).read_text())
PLANTS = ["nominal", "weak_motor", "weaker_motor"]
by = defaultdict(dict)
for r in rows:
    by[r["policy"]][r["plant"]] = r


def variant(name):
    m = re.match(r"(enc_enc\w+?)_s\d+$", name)
    return m.group(1) if m else None


# --- selection
sel = {}
groups = defaultdict(list)
for name in by:
    v = variant(name)
    if v:
        groups[v].append(name)
for v, names in sorted(groups.items()):
    ok = [n for n in names if by[n]["nominal"]["falls"] == 0]
    pool = ok or names
    best = min(pool, key=lambda n: (by[n]["nominal"]["action_change"] or 9, by[n]["nominal"]["pitch_std_deg"] or 9))
    sel[v] = {"selected": best, "seeds_without_falls": len(ok), "seeds": len(names)}
(R / "selected_enc_filter.json").write_text(json.dumps(sel, indent=1))

f = lambda x, n=3: "-" if x is None else f"{x:.{n}f}"
lines = ["# Encoder, filter and smoothness penalties: firmware-style MuJoCo evaluation", "",
         "Held-out seeds 3000+, 10 episodes of 10 s per cell. Action change = mean absolute change per 5 ms step of the command the",
         "motors get (after filter, deadband and boost). Pitch wobble = standard deviation of pitch after 1 s. Drift = net wheel",
         "travel in cm. Each policy runs at the settings in its name; new policies at the settings they were trained for.", ""]
for plant in PLANTS:
    lines += [f"## Plant: {plant}", "", "| policy | settings | falls | action change | pitch wobble (deg) | wheel RMS (rad/s) | drift (cm) |", "|---|---|---|---|---|---|---|"]
    for name in sorted(by, key=lambda n: (variant(n) is not None, n)):
        r = by[name].get(plant)
        if not r:
            continue
        s = r["settings"]
        st = f"vel_n {s['n']}, alpha {s['alpha']:.2f}, deadband {s['db']:.2f}, boost {s['boost']:.2f}"
        mark = " **(selected)**" if any(name == v["selected"] for v in sel.values()) else ""
        lines.append(f"| {name}{mark} | {st} | {r['falls']}/{r['episodes']} | {f(r['action_change'], 4)} | {f(r['pitch_std_deg'], 2)} | {f(r['wheel_rms'], 2)} | {f(r['drift_cm'], 1)} |")
    lines.append("")
# per-variant means over seeds (nominal)
lines += ["## New variants, mean over seeds (nominal plant)", "", "| variant | seeds | falls (total) | action change | pitch wobble (deg) | wheel RMS | drift (cm) |", "|---|---|---|---|---|---|---|"]
for v, names in sorted(groups.items()):
    rr = [by[n]["nominal"] for n in names]
    m = lambda k: np.nanmean([x[k] if x[k] is not None else np.nan for x in rr])
    lines.append(f"| {v} | {len(names)} | {sum(x['falls'] for x in rr)} | {m('action_change'):.4f} | {m('pitch_std_deg'):.2f} | {m('wheel_rms'):.2f} | {m('drift_cm'):.1f} |")
(R / "enc_filter_eval.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# --- figure: nominal plant, one bar per old policy setting and per selected new policy
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [n for n in by if variant(n) is None and not n.startswith("enc_")] + [v["selected"] for v in sel.values()]
    order = [n for n in order if "nominal" in by[n]]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    for a, (key, title) in zip(ax, (("action_change", "Action change per step (jerk)"), ("pitch_std_deg", "Pitch wobble (deg)"), ("wheel_rms", "Wheel speed RMS (rad/s)"))):
        vals = [by[n]["nominal"][key] or 0 for n in order]
        cols = ["#9aa4b2" if variant(n) is None and "default" in n else "#2a78d6" if variant(n) is None else "#e8710a" for n in order]
        a.barh(range(len(order)), vals, color=cols)
        labels = [n + (f"  ({by[n]['nominal']['falls']}/10 fell)" if by[n]["nominal"]["falls"] else "") for n in order]
        a.set_yticks(range(len(order))); a.set_yticklabels(labels if a is ax[0] else [""] * len(order), fontsize=8)
        a.invert_yaxis(); a.set_title(title, loc="left", fontweight="bold"); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Grey: old policies at default settings; blue: old at the settings tuned on the robot; orange: new policies (selected seed)", fontsize=10)
    fig.savefig(R / "enc_filter_eval.png", dpi=110)
except Exception as e:   # plotting is optional
    print("figure skipped:", e)

# --- figure 2: share of episodes that fell, per plant (new variants: all seeds together)
try:
    def frac(names, plant):
        rr = [by[n][plant] for n in names if plant in by[n]]
        return sum(x["falls"] for x in rr) / max(1, sum(x["episodes"] for x in rr))
    groups2 = [("deployed @default", ["deployed @default"]), ("isaac_baseline @default", ["isaac_baseline @default"]),
               ("isaac_baseline @robot-tuned", ["isaac_baseline @robot-tuned"]), ("isaac_privileged @robot-tuned", ["isaac_privileged @robot-tuned"])]
    for v, names in sorted(groups.items()):
        groups2.append((v + " (own settings)", names))
    for v, names in sorted(groups.items()):
        groups2.append((v + " + boost 1.5 (post hoc)", [n + " @boost1.5 (post hoc)" for n in names]))
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    w = 0.27
    for i, plant in enumerate(PLANTS):
        ax.barh([k + (i - 1) * w for k in range(len(groups2))], [frac(n, plant) for _, n in groups2], height=w, label=plant.replace("_", " "),
                color=["#2a78d6", "#e8710a", "#b4342a"][i])
    ax.set_yticks(range(len(groups2))); ax.set_yticklabels([g for g, _ in groups2], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("share of episodes that fell   (weak motor: gain x0.6, dead zone 0.05; weaker: x0.4, dead zone 0.10)"); ax.legend(frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Falls by motor plant", loc="left", fontweight="bold")
    fig.savefig(R / "enc_filter_falls.png", dpi=110)
except Exception as e:
    print("figure 2 skipped:", e)
