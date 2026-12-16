# SPDX-License-Identifier: Apache-2.0
"""Print grid summaries (whole grid, in range, gain 0.6, drift) of a MuJoCo eval json."""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1]))
meta, pol = d["meta"], d["policies"]
g = np.array(meta["gains"])[:, None]; m = np.array(meta["masses"])[None, :]
inr = (g >= 0.6) & (m >= 0.8 - 1e-9) & (m <= 1.2 + 1e-9)
for n, r in pol.items():
    f = np.array([[c["fall_rate"] for c in row] for row in r["grid"]])
    dr = np.mean([[c["drift"] for c in row] for row in r["grid"]])
    print(f"{n:28s} whole {f.mean():.3f} in-range {f[inr].mean():.3f} gain0.6 {f[meta['gains'].index(0.6)].mean():.2f} drift {dr:.3f}")
