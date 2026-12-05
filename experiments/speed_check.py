"""How fast does the brain run? Reports wall-clock seconds per second of brain
time for a few configurations, with an LC type driven at 50 Hz (a body's
vision) so the walking neurons are active.

    python -m experiments.speed_check [--sec 2]
"""
import argparse
import time

import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build, hum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=2.0)
    a = ap.parse_args()
    c, lab, kw = build(verbose=False)
    lc = lab.select(cell_type=["LC6", "LC17", "LC9", "LC31a"])
    configs = {
        "no hum": {},
        "hum: central complex only": hum(lab, regions=("central_complex",)),
        "hum: optic lobes + central complex": hum(lab),
    }
    print(f"{'configuration':38s} {'active neurons':>14s} {'s per s of brain':>17s}")
    for name, H in configs.items():
        b = Brain(c, stim=lc, seed=1, **kw, **H)
        b.run(500)                      # settle (also compiles on first call)
        b.set_rates(50)
        t0 = time.time()
        for _ in range(int(a.sec * 10)):
            b.run(100)
        el = time.time() - t0
        print(f"{name:38s} {b.n_active:14d} {el / a.sec:17.2f}", flush=True)


if __name__ == "__main__":
    main()
