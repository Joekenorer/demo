"""Do the object-detecting visual neurons (LC types) steer the walking neurons?

Standard brain plus hum. Drives one LC type on one side (all cells of that type
on that side) at --rate for 500 ms and reports mean Hz of the walking command
neurons on each side (MDN backward; DNp09 forward; DNa01 / DNa02 steering).
"Turn" = right minus left for DNa01 and DNa02.

    python -m experiments.lc_steering [--rate 50]
"""
import argparse
import multiprocessing as mp

import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build, hum

TYPES = ["LC4", "LC6", "LC9", "LC10a", "LC11", "LC12", "LC17", "LC18", "LC31a", "LPLC2"]
G = {}


def one(job):
    ct, side, rate = job
    c, lab, kw, H, move = G["c"], G["lab"], G["kw"], G["H"], G["move"]
    stim = lab.select(side, cell_type=ct)
    b = Brain(c, stim=stim, seed=1, **kw, **H)
    b.run(1500)
    b.set_rates(rate)
    b.counts[:] = 0
    b.run(500)
    r = b.counts / 0.5
    out = {k: r[v].mean() for k, v in move.items()}
    return ct, side, len(stim), out, int((r > 100).sum()), int((r[G["dn"]] > 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=50.0)
    a = ap.parse_args()
    c, lab, kw = build(verbose=False)
    G.update(c=c, lab=lab, kw=kw, H=hum(lab), move=lab.movement_neurons(),
             dn=lab.select(super_class="descending"))
    jobs = [(ct, s, a.rate) for ct in TYPES for s in ("left", "right")]
    keys = ["MDN", "DNp09", "DNa01", "DNa02"]
    print(f"{'driven':14s} {'n':>3s} " + " ".join(f"{k}_L {k}_R" for k in keys) + "   turn(DNa01) turn(DNa02)  DNs  >100Hz")
    with mp.get_context("fork").Pool(4) as pool:
        for ct, side, n, o, hot, dns in pool.imap(lambda_safe, jobs):
            row = " ".join(f"{o[f'{k}_L']:5.1f} {o[f'{k}_R']:5.1f}" for k in keys)
            print(f"{ct+' '+side[0].upper():14s} {n:3d} {row}   {o['DNa01_R']-o['DNa01_L']:+9.1f} {o['DNa02_R']-o['DNa02_L']:+9.1f}  {dns:4d} {hot:5d}", flush=True)


def lambda_safe(job):
    return one(job)


if __name__ == "__main__":
    main()
