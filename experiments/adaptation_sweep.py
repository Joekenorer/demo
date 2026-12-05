"""Does spike-frequency adaptation stop the runaway storm?

For each adaptation strength (delta_a, mV added per spike, decaying with
tau_a = 150 ms) and each stimulus, runs 500 ms of stimulus then 200 ms of
silence, and reports:
  after    neurons still firing 100-200 ms after the stimulus stops
  KC%      Kenyon cells that fired during the stimulus
  MN9      feeding motor neuron rate (Hz) during the stimulus
  vin~geo  correlation of whole-brain firing for vinegar vs geosmin (left);
           1.0 = identical responses, lower = the brain tells them apart

    python -m experiments.adaptation_sweep [--fixes] [--deltas 0,0.5,1,2,4]
--fixes also applies the earlier two: sensory neurons input-only and a graded
APL brake (beta=10).
"""
import argparse
import time

import numpy as np

from flybrain.connectome import Connectome
from flybrain.fast import Brain
from flybrain.labels import Labels
from experiments.descending_survey import stimuli
from experiments.sugar_feeding import MN9

CONDITIONS = ("sugar_L", "sugar_R", "vinegar(DM1)_L", "vinegar(DM1)_R",
              "geosmin(DA2)_L", "geosmin(DA2)_R", "bitter_L")


def run(c, stim, kw, seed=7):
    b = Brain(c, stim=stim, seed=seed, **kw)
    b.set_rates(150)
    b.run(500)
    during = b.counts.copy()
    b.set_rates(0)
    b.run(100)
    before = b.counts.copy()
    b.run(100)
    return during / 0.5, np.count_nonzero(b.counts - before)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deltas", default="0,0.5,1,2,4")
    ap.add_argument("--tau", type=float, default=150.0)
    ap.add_argument("--fixes", action="store_true")
    a = ap.parse_args()
    c = Connectome(783)
    lab = Labels(c)
    S = stimuli(lab, include_smell=True)
    kc = lab.select(cell_class="Kenyon_Cell")
    mn9 = c.index_of[MN9]
    base = {}
    if a.fixes:
        c.drop_inputs_to(lab.select(super_class=["sensory", "sensory_ascending"]))
        base = dict(graded=lab.select(cell_type="APL"), beta=10.0)
    print(f"fixes: {'sensory input-only + graded APL (beta=10)' if a.fixes else 'none'}; "
          f"tau_a = {a.tau:.0f} ms")
    for d in a.deltas.split(","):
        kw = dict(base, delta_a=float(d), tau_a=a.tau)
        print(f"\n== delta_a = {d} mV per spike")
        print(f"{'stimulus':16s} {'active':>7s} {'after':>6s} {'KC%':>6s} {'MN9':>6s}")
        rates = {}
        for name in CONDITIONS:
            t0 = time.time()
            r, after = run(c, S[name], kw)
            rates[name] = r
            print(f"{name:16s} {np.count_nonzero(r):7d} {after:6d} "
                  f"{100*np.count_nonzero(r[kc])/len(kc):6.1f} {r[mn9]:6.0f}"
                  f"   ({time.time()-t0:.0f}s)")
        v, g = rates["vinegar(DM1)_L"], rates["geosmin(DA2)_L"]
        m = (v > 0) | (g > 0)
        print(f"vin~geo correlation: {np.corrcoef(v[m], g[m])[0, 1]:.3f} "
              f"over {m.sum()} neurons")


if __name__ == "__main__":
    main()
