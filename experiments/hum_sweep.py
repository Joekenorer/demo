"""How much background activity ("hum") can the brain take before a
self-sustaining loop ignites?

For each hum setting (rate Hz x kick mV), applied by default to the optic
lobes and central complex (--region vision) or to every non-sensory neuron
outside the smell circuits (--region all), runs several seeds for --sec seconds and reports
per seed the number of neurons above 100 Hz in the last second (0 = quiet),
the time the first loop ignited (first 100 ms block with more than 3 neurons
above 100 Hz), the mean rate over the first second, and the fraction of
neurons that fired.

    python -m experiments.hum_sweep [--sec 6] [--seeds 4] [--settings 5x5,2x5,...] [--region vision|all]
"""
import argparse
import multiprocessing as mp
import time

import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build, hum

SMELL = ["ALIN", "ALLN", "ALON", "ALPN", "LHCENT", "LHLN"]
G = {}


def one(args):
    rate, kick, seed, sec = args
    c, lab, kw, bg = G["c"], G["lab"], G["kw"], G["bg"]
    b = Brain(c, bg_idx=bg, bg_rate=rate, bg_kick=kick, seed=seed, **kw)
    ignite = None
    b.run(1000)
    first_mean = b.counts[bg].mean()
    fired = np.count_nonzero(b.counts[bg]) / len(bg)
    for k in range(10, int(sec * 10)):
        before = b.counts.copy()
        b.run(100)
        hot = int(((b.counts - before) > 10).sum())
        if ignite is None and hot > 3:
            ignite = k / 10
        last = hot
    b.counts[:] = 0
    b.run(1000)
    return rate, kick, seed, int((b.counts > 100).sum()), ignite, first_mean, fired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=6)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--settings", default="5x5,2x5,5x3,10x2.5,20x2,50x1.5")
    ap.add_argument("--region", choices=["vision", "all"], default="vision")
    a = ap.parse_args()
    c, lab, kw = build(verbose=False)
    if a.region == "all":
        m = np.ones(c.n, bool)
        m[lab.select(super_class=["sensory", "sensory_ascending"])] = False
        m[lab.select(cell_class=SMELL)] = False
        bg = np.nonzero(m)[0]
    else:
        bg = hum(lab)["bg_idx"]
    G.update(c=c, lab=lab, kw=kw, bg=bg)
    jobs = []
    for s in a.settings.split(","):
        r, k = s.split("x")
        jobs += [(float(r), float(k), 1 + i, a.sec) for i in range(a.seeds)]
    t0 = time.time()
    print(f"{'hum':>10s} {'seed':>4s} {'hot@end':>7s} {'ignited at (s)':>14s} {'mean Hz 1st s':>13s} {'fired %':>7s}")
    with mp.get_context("fork").Pool(4) as pool:
        for rate, kick, seed, hot, ign, mean, fired in pool.imap(one, jobs):
            print(f"{rate:5.0f}x{kick:<4.1f} {seed:4d} {hot:7d} {('never' if ign is None else f'{ign:.1f}'):>14s} "
                  f"{mean:13.2f} {100 * fired:7.1f}", flush=True)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
