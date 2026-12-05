"""Which smell receptor types (glomeruli) trigger a self-sustaining storm?

Drives each ORN cell type (left side) at 50 Hz for 500 ms on the standard
brain, then counts neurons still firing 100-200 ms after it stops, and
whether the excitatory antennal lobe local neurons (lLN1_bc) were recruited.

    python -m experiments.odor_channel_survey [--rate 50] [--al-depression U,tau]
"""
import argparse

import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--al-depression", default="")
    a = ap.parse_args()
    c, lab, kw = build(verbose=False)
    if a.al_depression:
        U, tau = (float(x) for x in a.al_depression.split(","))
        al = np.union1d(lab.select(cell_class=["ALLN", "ALPN", "ALON", "ALIN"]),
                        lab.select(cell_class="olfactory"))
        u = np.zeros(c.n)
        u[al] = U
        kw = dict(kw, U=u, tau_rec=tau)
    eln = lab.select(cell_type="lLN1_bc")
    kc = lab.select(cell_class="Kenyon_Cell")
    t = lab.table
    types = sorted(t[(t.cell_class == "olfactory") & (t.side == "left")].cell_type.dropna().unique())
    rows = []
    for ct in types:
        stim = lab.select("left", cell_type=ct)
        b = Brain(c, stim=stim, seed=7, **kw)
        b.set_rates(a.rate)
        b.run(500)
        r = b.counts / 0.5
        b.set_rates(0)
        b.run(100)
        before = b.counts.copy()
        b.run(100)
        after = np.count_nonzero(b.counts - before)
        rows.append((ct, len(stim), np.count_nonzero(r), after, r[eln].mean(),
                     100 * np.count_nonzero(r[kc]) / len(kc)))
    storms = [x for x in rows if x[3] > 0]
    print(f"{len(rows)} receptor types at {a.rate:.0f} Hz; {len(storms)} leave a storm\n")
    print(f"{'type':12s} {'n':>3s} {'active':>7s} {'after':>6s} {'eLN Hz':>7s} {'KC%':>5s}")
    for ct, n, act, after, e, k in sorted(rows, key=lambda x: -x[3]):
        print(f"{ct:12s} {n:3d} {act:7d} {after:6d} {e:7.0f} {k:5.1f}")


if __name__ == "__main__":
    main()
