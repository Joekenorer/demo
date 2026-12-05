"""Hard-clip very large connections: does it end the hum-ignited loops while
keeping sugar -> feeding intact?

For each cap (synapses per connection): connections clipped, sugar (60 Hz,
500 ms) -> MN9 Hz without hum, and with hum (5 Hz x 5 mV outside the smell
circuits) the number of neurons above 100 Hz in the last second of --sec.

    python -m experiments.clip_sweep [--caps 1000,300,200,150,100,60] [--sec 5]
"""
import argparse
import multiprocessing as mp

import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build
from experiments.hum_sweep import SMELL

G = {}


def one(cap):
    c, lab, kw = G["c"], G["lab"], G["kw"]
    n = c.clip(cap) if cap < 1e6 else 0
    sg = lab.select(cell_class="gustatory", cell_sub_class=["sugar", "sugar/low_salt"])
    mn9 = lab.select(cell_type="CB0701")
    b = Brain(c, stim=sg, seed=3, **kw)
    b.set_rates(60)
    b.run(500)
    mn = b.counts[mn9].mean() / 0.5
    m = np.ones(c.n, bool)
    m[lab.select(super_class=["sensory", "sensory_ascending"])] = False
    m[lab.select(cell_class=SMELL)] = False
    bg = np.nonzero(m)[0]
    hot = []
    for seed in (1, 2):
        b = Brain(c, bg_idx=bg, bg_rate=5, bg_kick=5.0, seed=seed, **kw)
        b.run(int(G["sec"] * 1000 - 1000))
        b.counts[:] = 0
        b.run(1000)
        hot.append(int((b.counts > 100).sum()))
    return cap, n, mn, hot, b.counts[bg].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default="1e9,300,200,150,100,60,40,25")
    ap.add_argument("--sec", type=float, default=5)
    a = ap.parse_args()
    c, lab, kw = build(verbose=False)
    G.update(c=c, lab=lab, kw=kw, sec=a.sec)
    caps = [float(x) for x in a.caps.split(",")]
    print(f"{'cap':>6s} {'clipped':>8s} {'sugar->MN9 Hz':>13s} {'hot@end (2 seeds)':>18s} {'mean Hz':>7s}")
    with mp.get_context("fork").Pool(4) as pool:
        for cap, n, mn, hot, mean in pool.imap(one, caps):
            print(f"{cap:6.0f} {n:8d} {mn:13.1f} {str(hot):>18s} {mean:7.2f}", flush=True)


if __name__ == "__main__":
    main()
