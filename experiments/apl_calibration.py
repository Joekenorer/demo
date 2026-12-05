"""Calibrate the mushroom body brake (APL) as a graded, non-spiking neuron.

In the spiking model APL hits its ~455 Hz ceiling and a few stimuli trigger a
self-sustaining storm with ~75% of Kenyon cells firing. Real odors activate
~5-10% of Kenyon cells, kept sparse by APL. This sweeps APL's graded gain
(beta, Hz of spike-equivalent output per mV of depolarisation) and reports:
  KC%     Kenyon cells that fired during 500 ms of stimulus
  active  neurons that fired during the stimulus
  after   neurons still firing 100-200 ms after the stimulus stops (storm test)
  APL     APL output rate at the end of the stimulus (Hz equivalent)
  MN9     feeding motor neuron rate during the stimulus

    python -m experiments.apl_calibration [--betas spiking,1,3,10,30,100]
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
              "geosmin(DA2)_L", "geosmin(DA2)_R")


def trial(c, stim, apl, kc, mn9, beta, seed):
    kw = {} if beta == "spiking" else dict(graded=apl, beta=float(beta))
    b = Brain(c, stim=stim, seed=seed, **kw)
    b.set_rates(150)
    b.run(500)
    during = b.counts.copy()
    apl_rate = (b.graded_rate().mean() if beta != "spiking"
                else float(during[apl].mean() / 0.5))
    b.set_rates(0)
    b.run(100)
    before = b.counts.copy()
    b.run(100)
    after = np.count_nonzero(b.counts - before)
    return dict(kc=100 * np.count_nonzero(during[kc]) / len(kc),
                active=np.count_nonzero(during), after=after, apl=apl_rate,
                mn9=during[mn9] / 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--betas", default="spiking,1,3,10,30,100")
    ap.add_argument("--sensory-input-only", action="store_true",
                    help="sensory neurons fire only from external stimulus")
    a = ap.parse_args()
    c = Connectome(783)
    lab = Labels(c)
    if a.sensory_input_only:
        sens = lab.select(super_class=["sensory", "sensory_ascending"])
        print(f"sensory neurons: {len(sens)}; removed {c.drop_inputs_to(sens)} "
              "connections onto them")
    S = stimuli(lab, include_smell=True)
    apl = lab.select(cell_type="APL")
    kc = lab.select(cell_class="Kenyon_Cell")
    mn9 = c.index_of[MN9]
    print(f"APL neurons: {len(apl)}, Kenyon cells: {len(kc)}")
    for beta in a.betas.split(","):
        print(f"\n== APL {'spiking (original)' if beta == 'spiking' else 'graded, beta=' + beta + ' Hz/mV'}")
        print(f"{'stimulus':16s} {'KC%':>6s} {'active':>7s} {'after':>6s} {'APL':>8s} {'MN9':>6s}")
        for name in CONDITIONS:
            t0 = time.time()
            r = trial(c, S[name], apl, kc, mn9, beta, seed=7)
            print(f"{name:16s} {r['kc']:6.1f} {r['active']:7d} {r['after']:6d} "
                  f"{r['apl']:8.0f} {r['mn9']:6.0f}   ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
