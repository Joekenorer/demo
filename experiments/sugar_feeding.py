"""Sanity check: does tasting sugar drive the feeding motor neuron?

Activates the 21 sugar-sensing taste neurons on the fly's right side and
reports the firing of MN9, a motor neuron that drives proboscis extension
(the fly's feeding motion). Optionally compares against the published
reference run shipped with Shiu et al.'s repository.

    python -m experiments.sugar_feeding [--rate 150] [--trials 10]
"""
import argparse
import time

import numpy as np
import pandas as pd

from flybrain.connectome import Connectome
from flybrain.lif import Params, simulate, rates_hz

# FlyWire v630 IDs, from Shiu et al.'s example notebook
SUGAR_R = [
    720575940624963786, 720575940630233916, 720575940637568838,
    720575940638202345, 720575940617000768, 720575940630797113,
    720575940632889389, 720575940621754367, 720575940621502051,
    720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543,
    720575940632425919, 720575940633143833, 720575940612670570,
    720575940628853239, 720575940629176663, 720575940611875570,
]
MN9 = 720575940660219265


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=150.0)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--ms", type=float, default=1000.0)
    ap.add_argument("--reference", default="data/Drosophila_brain_model/results/example/sugarR.parquet")
    ap.add_argument("--version", type=int, default=630,
                    help="FlyWire version; the reference run used 630")
    a = ap.parse_args()

    t0 = time.time()
    c = Connectome(version=a.version)
    print(f"loaded {c.n} neurons, {c.W.nnz} connections in {time.time()-t0:.1f}s")
    p = Params(poisson_rate=a.rate, t_run=a.ms)
    stim = c.indices(SUGAR_R)

    t0 = time.time()
    base = rates_hz(simulate(c, [], p, n_trials=a.trials, seed=1), p)
    print(f"no stimulus: {np.count_nonzero(base)} neurons active, "
          f"MN9 {base[c.index_of[MN9]]:.1f} Hz ({time.time()-t0:.0f}s)")

    t0 = time.time()
    r = rates_hz(simulate(c, stim, p, n_trials=a.trials, seed=2), p)
    print(f"sugar @ {a.rate:.0f} Hz: {np.count_nonzero(r)} neurons active, "
          f"MN9 {r[c.index_of[MN9]]:.1f} Hz ({time.time()-t0:.0f}s)")

    try:
        ref = pd.read_parquet(a.reference)
    except FileNotFoundError:
        return
    n_tr = ref.trial.nunique()
    ref_rate = ref.groupby("flywire_id").size() / n_tr / (ref.t.max() > 0.5 and 1.0)
    ours = pd.Series(r, index=c.flyids)
    ours = ours[ours > 0]
    both = ref_rate.index.intersection(ours.index)
    print(f"reference: {len(ref_rate)} active, MN9 {ref_rate.get(MN9, 0):.1f} Hz; "
          f"overlap of active sets {len(both)}/{len(ref_rate.index.union(ours.index))}")
    if len(both) > 2:
        corr = np.corrcoef(ref_rate[both], ours[both])[0, 1]
        print(f"rate correlation on shared neurons: {corr:.3f}")


if __name__ == "__main__":
    main()
