"""Speed and agreement check for the event-driven Brain (flybrain/fast.py).

Runs the sugar -> MN9 test one trial at a time, reports how long each
simulated second takes, and compares firing against the published run.

    python -m experiments.benchmark_fast [--trials 30]
"""
import argparse
import time

import numpy as np
import pandas as pd

from flybrain.connectome import Connectome
from flybrain.fast import Brain
from flybrain.lif import Params
from experiments.sugar_feeding import SUGAR_R, MN9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--rate", type=float, default=150.0)
    ap.add_argument("--reference", default="data/Drosophila_brain_model/results/example/sugarR.parquet")
    ap.add_argument("--version", type=int, default=630,
                    help="FlyWire version; the reference run used 630")
    a = ap.parse_args()

    c = Connectome(version=a.version)
    stim = c.indices(SUGAR_R)
    mn9 = c.index_of[MN9]
    p = Params(poisson_rate=a.rate)

    # warm-up compiles the kernel
    b = Brain(c, stim=stim, watch=[mn9], params=p, seed=0)
    b.set_rates(a.rate)
    b.run(10)

    total = np.zeros(c.n)
    times, peak_active = [], 0
    for t in range(a.trials):
        b = Brain(c, stim=stim, watch=[mn9], params=p, seed=100 + t)
        b.set_rates(a.rate)
        t0 = time.perf_counter()
        for _ in range(100):              # 1 s in 10 ms chunks, as a live loop would
            b.run(10)
            peak_active = max(peak_active, b.n_active)
        times.append(time.perf_counter() - t0)
        total += b.counts
    rate = total / a.trials
    print(f"wall time per simulated second: median {np.median(times)*1000:.0f} ms, "
          f"max {max(times)*1000:.0f} ms  -> {1/np.median(times):.1f}x real time")
    print(f"peak neurons in active list: {peak_active} of {c.n}")
    print(f"sugar @ {a.rate:.0f} Hz, {a.trials} trials: {np.count_nonzero(rate)} active, "
          f"MN9 {rate[mn9]:.1f} Hz")

    ref = pd.read_parquet(a.reference)
    ref_rate = ref.groupby("flywire_id").size() / ref.trial.nunique()
    ours = pd.Series(rate, index=c.flyids)
    ours = ours[ours > 0]
    both = ref_rate.index.intersection(ours.index)
    print(f"reference: {len(ref_rate)} active, MN9 {ref_rate.get(MN9, 0):.1f} Hz; "
          f"shared {len(both)}/{len(ref_rate.index.union(ours.index))}, "
          f"rate correlation {np.corrcoef(ref_rate[both], ours[both])[0, 1]:.3f}")


if __name__ == "__main__":
    main()
