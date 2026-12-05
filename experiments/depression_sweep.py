"""Does short-term synaptic depression stop the remaining storms?

Runs experiments.storm_test's evaluation on the standard brain
(flybrain.setup.build) for each depression setting: U is the fraction of a
neuron's ready transmitter used per spike, tau_rec its recovery time (ms).

    python -m experiments.depression_sweep [--U 0.05,0.1,0.2,0.4] [--tau 200,500]
"""
import argparse

from flybrain.setup import build
from experiments.storm_test import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--U", default="0.05,0.1,0.2,0.4")
    ap.add_argument("--tau", default="200,500")
    ap.add_argument("--spare-sensory", action="store_true",
                    help="sensory neurons' synapses do not depress")
    ap.add_argument("--antennal-lobe-only", action="store_true",
                    help="only antennal lobe neurons and smell receptor neurons depress")
    a = ap.parse_args()
    c, lab, kw = build()
    import numpy as np
    sens = lab.select(super_class=["sensory", "sensory_ascending"])
    al = np.union1d(lab.select(cell_class=["ALLN", "ALPN", "ALON", "ALIN"]),
                    lab.select(cell_class="olfactory"))
    if a.antennal_lobe_only:
        print(f"depression limited to {len(al)} antennal lobe + smell receptor neurons")
    for tau in a.tau.split(","):
        for U in a.U.split(","):
            print(f"\n== U = {U}, tau_rec = {tau} ms"
                  f"{' (sensory spared)' if a.spare_sensory else ''}"
                  f"{' (antennal lobe only)' if a.antennal_lobe_only else ''}")
            u = np.full(c.n, float(U))
            if a.antennal_lobe_only:
                u[:] = 0.0
                u[al] = float(U)
            if a.spare_sensory:
                u[sens] = 0.0
            evaluate(c, lab, dict(kw, U=u, tau_rec=float(tau)))


if __name__ == "__main__":
    main()
