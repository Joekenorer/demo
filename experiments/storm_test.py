"""Storm test on the brain as built by flybrain.setup.

For each stimulus: activity during 500 ms of stimulus, neurons still firing
100-200 ms after it stops (0 = no storm), Kenyon cell %, MN9 rate, and how
similar vinegar and geosmin responses are.

    python -m experiments.storm_test [--predicted-only]
"""
import argparse

import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build
from experiments.descending_survey import stimuli
from experiments.sugar_feeding import MN9

NAMES = ("sugar_L", "sugar_R", "vinegar(DM1)_L", "vinegar(DM1)_R",
         "geosmin(DA2)_L", "geosmin(DA2)_R", "bitter_L", "water_L", "groomingJO_L")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicted-only", action="store_true")
    a = ap.parse_args()
    c, lab, kw = build(use_known=not a.predicted_only)
    S = stimuli(lab)
    kc = lab.select(cell_class="Kenyon_Cell")
    rates = {}
    for name in NAMES:
        b = Brain(c, stim=S[name], seed=7, **kw)
        b.set_rates(150)
        b.run(500)
        r = b.counts / 0.5
        rates[name] = r.copy()
        b.set_rates(0)
        b.run(100)
        before = b.counts.copy()
        b.run(100)
        print(f"{name:16s} active {np.count_nonzero(r):6d}  after {np.count_nonzero(b.counts - before):5d}"
              f"  KC% {100*np.count_nonzero(r[kc])/len(kc):5.1f}  MN9 {r[c.index_of[MN9]]:5.0f}")
    for x, y in (("vinegar(DM1)_L", "geosmin(DA2)_L"), ("vinegar(DM1)_R", "geosmin(DA2)_R"),
                 ("vinegar(DM1)_L", "vinegar(DM1)_R")):
        v, g = rates[x], rates[y]
        m = (v > 0) | (g > 0)
        print(f"{x} ~ {y}: correlation {np.corrcoef(v[m], g[m])[0, 1]:.3f}")


if __name__ == "__main__":
    main()
