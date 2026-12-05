"""Saturating connection strength, with and without antennal lobe depression.

Runs experiments.storm_test's evaluation on the standard brain with
Connectome.saturate(cap) for each cap, optionally plus synaptic depression
limited to the antennal lobe (U=0.4, tau_rec=500 ms).

    python -m experiments.saturation_sweep [--caps 100,50,25] [--al-depression]
"""
import argparse

import numpy as np

from flybrain.setup import build
from experiments.storm_test import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default="100,50,25")
    ap.add_argument("--al-depression", action="store_true")
    ap.add_argument("--U", type=float, default=0.4)
    ap.add_argument("--tau", type=float, default=500.0)
    a = ap.parse_args()
    for cap in a.caps.split(","):
        c, lab, kw = build(verbose=False)
        c.saturate(float(cap))
        extra = ""
        if a.al_depression:
            al = np.union1d(lab.select(cell_class=["ALLN", "ALPN", "ALON", "ALIN"]),
                            lab.select(cell_class="olfactory"))
            u = np.zeros(c.n)
            u[al] = a.U
            kw = dict(kw, U=u, tau_rec=a.tau)
            extra = f", antennal lobe depression U={a.U} tau_rec={a.tau:.0f}"
        print(f"\n== saturation cap {cap} synapses{extra}")
        evaluate(c, lab, kw)


if __name__ == "__main__":
    main()
