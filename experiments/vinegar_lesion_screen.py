"""Which cell types sustain the vinegar storm? (brain as built by flybrain.setup)

Runs vinegar (ORN_DM1, left) for 500 ms, stops it, and counts neurons still
firing 100-200 ms later. Then silences one cell type at a time (all its
outgoing connections removed), largest storm participants first.

    python -m experiments.vinegar_lesion_screen [--top 25]
"""
import argparse

import numpy as np
import scipy.sparse as sp

from flybrain.fast import Brain
from flybrain.setup import build
from experiments.descending_survey import stimuli


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    c, lab, kw = build()
    stim = stimuli(lab, include_smell=True)["vinegar(DM1)_L"]
    W0 = c.W

    def run(silence):
        mask = np.zeros(c.n, bool)
        mask[silence] = True
        coo = W0.tocoo()
        keep = ~mask[coo.row]
        c.W = sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=W0.shape)
        b = Brain(c, stim=stim, seed=7, **kw)
        b.set_rates(150)
        b.run(500)
        b.set_rates(0)
        b.run(100)
        before = b.counts.copy()
        b.run(100)
        d = b.counts - before
        return np.nonzero(d)[0], d

    act, d = run(np.array([], np.int64))
    t = lab.table.reindex(act)
    t["rate"] = d[act] / 0.1
    t["cls"] = t.cell_class.fillna(t.super_class)
    by = t.groupby(["cell_type", "cls"]).rate.agg(["size", "mean"]).sort_values("size", ascending=False)
    print(f"storm: {len(act)} neurons still firing after vinegar stops")
    print(f"{'cell type':22s} {'class':12s} {'in storm':>8s} {'Hz':>6s} {'role':>5s}  storm size with this type silenced")
    from flybrain.transmitters import assign_roles
    role, _ = assign_roles(lab)
    for (ct, cls), row in by.head(a.top).iterrows():
        idx = lab.select(cell_type=ct)
        r = role.reindex(idx).value_counts().idxmax() if len(idx) else "?"
        n_after = len(run(idx)[0])
        print(f"{ct:22s} {str(cls):12s} {int(row['size']):8d} {row['mean']:6.0f} {r:>5s}  {n_after}")


if __name__ == "__main__":
    main()
