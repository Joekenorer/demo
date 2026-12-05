"""Which senses reach the fly's walking command neurons?

Stimulates one labelled sensory group at a time (left or right side), runs
the brain for 1 s per trial, and reports the firing of the descending neurons
known to drive walking (forward, backward, steering) plus the most active
descending neurons of any type. Brain only: there is no body yet.

    python -m experiments.descending_survey [--trials 3] [--rate 150]
"""
import argparse
import time

import numpy as np

from flybrain.connectome import Connectome
from flybrain.fast import Brain
from flybrain.labels import Labels
from flybrain.lif import Params


def stimuli(lab):
    s = {"none": np.array([], np.int64)}
    groups = {
        "sugar": dict(cell_class="gustatory", cell_sub_class=["sugar", "sugar/low_salt"]),
        "bitter": dict(cell_class="gustatory", cell_sub_class="bitter"),
        "water": dict(cell_class="gustatory", cell_sub_class="water"),
        "vinegar(DM1)": dict(cell_type="ORN_DM1"),
        "geosmin(DA2)": dict(cell_type="ORN_DA2"),
        "groomingJO": dict(cell_class="mechanosensory", cell_sub_class="grooming"),
    }
    for name, sel in groups.items():
        for side in ("left", "right"):
            s[f"{name}_{side[0].upper()}"] = lab.select(side, **sel)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--rate", type=float, default=150.0)
    a = ap.parse_args()

    c = Connectome(version=783)
    lab = Labels(c)
    move = lab.movement_neurons()
    dn_all = lab.select(super_class="descending")
    p = Params(poisson_rate=a.rate)
    cols = list(move)
    print(f"{c.n} neurons; {len(dn_all)} descending; movement panel: "
          + ", ".join(f"{k}({len(v)})" for k, v in move.items()))
    print("rates in Hz, averaged over the neurons of each type and side\n")
    print(f"{'stimulus':16s} {'n':>4s} " + " ".join(f"{k:>8s}" for k in cols)
          + "   most active other descending neurons")
    for name, stim in stimuli(lab).items():
        counts = np.zeros(c.n)
        t0 = time.time()
        for t in range(a.trials):
            b = Brain(c, stim=stim, params=p, seed=1000 + t)
            b.set_rates(a.rate)
            b.run(1000)
            counts += b.counts
        r = counts / a.trials
        row = " ".join(f"{r[v].mean() if len(v) else float('nan'):8.1f}" for v in move.values())
        panel = set(np.concatenate(list(move.values())))
        others = [i for i in dn_all[np.argsort(-r[dn_all])] if r[i] > 0 and i not in panel][:4]
        extra = ", ".join(f"{lab.name(i)} {r[i]:.0f}" for i in others)
        n_dn = int((r[dn_all] > 0).sum())
        print(f"{name:16s} {len(stim):4d} {row}   [{n_dn} DNs active] {extra}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
