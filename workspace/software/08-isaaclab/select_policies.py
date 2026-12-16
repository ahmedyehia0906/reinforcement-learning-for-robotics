# SPDX-License-Identifier: Apache-2.0
"""Apply the pre-registered selection rule (results/selection_criterion.md) to the E2 runs using the held-out Isaac-side
evaluation (seed 2000), and write results/selected_policies.json.

    python select_policies.py results/e2_isaac_eval_seed2000.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads(Path(sys.argv[1]).read_text())["results"]
sel = {}
for variant in ("baseline", "privileged"):
    cands = [(v["whole"], v["drift_m"], v["mean_abs_action"], k) for k, v in data.items() if f"e2_{variant}_" in k]
    cands.sort()
    best = cands[0]
    run = Path(best[3]).parent
    sel[variant] = {"run": run.name, "whole_falls": best[0], "drift_m": best[1], "mean_abs_action": best[2],
                    "actor_h": str(run / "actor.h"), "n_candidates": len(cands),
                    "ranking": [{"run": Path(c[3]).parent.name, "whole": c[0], "drift_m": c[1], "abs_action": c[2]} for c in cands]}
(HERE / "results/selected_policies.json").write_text(json.dumps(sel, indent=1))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "ranking"} for k, v in sel.items()}, indent=1))
