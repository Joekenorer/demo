"""Do storms depend on how hard the senses are driven?

All earlier tests drive sensory neurons at 150 Hz (the base model's
optogenetic-style default). Real odor responses vary with concentration.
For each drive rate this reports, per stimulus: neurons active during 500 ms
of stimulus, neurons still firing 100-200 ms after it stops (storm), Kenyon
cell %, and MN9. Standard brain (flybrain.setup.build), optionally with
antennal lobe depression.

    python -m experiments.stimulus_strength [--rates 25,50,75,100,150] [--al-depression U,tau]
"""
import argparse

import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build
from experiments.descending_survey import stimuli
from experiments.sugar_feeding import MN9

NAMES = ("sugar_L", "vinegar(DM1)_L", "vinegar(DM1)_R", "geosmin(DA2)_L", "geosmin(DA2)_R")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default="25,50,75,100,150")
    ap.add_argument("--al-depression", default="")
    a = ap.parse_args()
    c, lab, kw = build(verbose=False)
    S = stimuli(lab, include_smell=True)
    kc = lab.select(cell_class="Kenyon_Cell")
    if a.al_depression:
        U, tau = (float(x) for x in a.al_depression.split(","))
        al = np.union1d(lab.select(cell_class=["ALLN", "ALPN", "ALON", "ALIN"]),
                        lab.select(cell_class="olfactory"))
        u = np.zeros(c.n)
        u[al] = U
        kw = dict(kw, U=u, tau_rec=tau)
        print(f"antennal lobe depression U={U}, tau_rec={tau:.0f} ms")
    print(f"{'Hz':>4s} " + "".join(f"{n:>26s}" for n in NAMES))
    print("     " + "".join(f"{'active/after/KC%/MN9':>26s}" for _ in NAMES))
    for rate in a.rates.split(","):
        cells = []
        for name in NAMES:
            b = Brain(c, stim=S[name], seed=7, **kw)
            b.set_rates(float(rate))
            b.run(500)
            r = b.counts / 0.5
            b.set_rates(0)
            b.run(100)
            before = b.counts.copy()
            b.run(100)
            after = np.count_nonzero(b.counts - before)
            cells.append(f"{np.count_nonzero(r)}/{after}/{100*np.count_nonzero(r[kc])/len(kc):.1f}/{r[c.index_of[MN9]]:.0f}")
        print(f"{rate:>4s} " + "".join(f"{x:>26s}" for x in cells))


if __name__ == "__main__":
    main()
