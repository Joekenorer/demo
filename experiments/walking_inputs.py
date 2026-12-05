"""What drives the walking command neurons?

For each walking-related descending neuron type (MDN, DNp09, DNa01, DNa02),
finds its strongest excitatory input cell types in the standard brain,
stimulates each input type (both sides, 50 Hz, 500 ms) and reports the
walking neurons' firing. Shows whether they can be driven at all, and from
which upstream circuits.

    python -m experiments.walking_inputs [--top 4]
"""
import argparse

import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--rate", type=float, default=50.0)
    a = ap.parse_args()
    c, lab, kw = build(verbose=False)
    move = lab.movement_neurons()
    t = lab.table
    W = c.W.tocsc()
    print(f"{'target':8s} {'input type':18s} {'class':14s} {'syn':>5s}   "
          + " ".join(f"{k:>8s}" for k in move))
    for dn in ("MDN", "DNp09", "DNa01", "DNa02"):
        tgt = lab.select(cell_type=dn)
        col = np.asarray(W[:, tgt].sum(axis=1)).ravel()
        exc = np.nonzero(col > 0)[0]
        tt = t.reindex(exc)
        tt["syn"] = col[exc]
        by = tt.groupby("cell_type").agg(syn=("syn", "sum"), cls=("super_class", "first"))
        by = by.sort_values("syn", ascending=False).head(a.top)
        for ct, row in by.iterrows():
            stim = lab.select(cell_type=ct)
            b = Brain(c, stim=stim, seed=3, **kw)
            b.set_rates(a.rate)
            b.run(500)
            r = b.counts / 0.5
            vals = " ".join(f"{r[v].mean():8.1f}" for v in move.values())
            print(f"{dn:8s} {ct:18s} {str(row.cls):14s} {row.syn:5.0f}   {vals}", flush=True)


if __name__ == "__main__":
    main()
