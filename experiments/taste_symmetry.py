"""Are left and right taste symmetric, before and after the mirror repair?

For each labellar taste class, drives the left neurons, then the right, for
500 ms at --rate, and reports:
  active     neurons that fired
  MN9 L/R    feeding motor neuron (FlyWire label CB0701), each side, Hz
  mirror r   correlation between the left-stimulus response and the
             right-stimulus response, matching each neuron to its counterpart
             on the other side (cell types with one cell per side)
  ratio      summed rate of those neurons, right stimulus / left stimulus

for three builds: original data, weaker sensory sides mirrored (right taste
from the left),
and that plus every twinned connection averaged with its mirror.

    python -m experiments.taste_symmetry [--rate 50] [--trials 2]
"""
import argparse

import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build

CLASSES = {
    "sugar": ["sugar", "sugar/low_salt"],
    "bitter": ["bitter"],
    "water": ["water"],
    "salt(high)": ["high_salt/heavy_metal"],
    "glutamate": ["glutamate"],
    "taste_peg": ["taste peg"],
}


def pairs(lab):
    t = lab.table
    t = t[t.cell_type.notna() & t.side.isin(["left", "right"])]
    g = t.groupby(["cell_type", "side"]).groups
    out = [(g[(ty, "left")][0], g[(ty, "right")][0])
           for ty, s in g if s == "left" and (ty, "right") in g
           and len(g[(ty, "left")]) == 1 and len(g[(ty, "right")]) == 1]
    return np.array(out, np.int64)


def run(c, kw, stim, rate, trials):
    r = np.zeros(c.n)
    for k in range(trials):
        b = Brain(c, stim=stim, seed=500 + k, **kw)
        b.set_rates(rate)
        b.run(500)
        r += b.counts
    return r / trials / 0.5


CONFIGS = {
    "original sensory neurons": dict(mirror_sensory=False),
    "weaker sensory sides mirrored": dict(mirror_sensory=True),
    "mirrored + twinned connections averaged": dict(mirror_sensory=True, average_sides=True),
}


def survey(title, cfg, rate, trials):
    c, lab, kw = build(verbose=False, **cfg)
    P = pairs(lab)
    mn9 = {s: lab.select(s, cell_type="CB0701") for s in ("left", "right")}
    print(f"\n{title}; {len(P)} one-per-side cell types")
    print(f"{'class':11s} {'nL':>3s} {'nR':>3s} {'activeL':>7s} {'activeR':>7s} "
          f"{'MN9 L/R (L stim)':>17s} {'MN9 L/R (R stim)':>17s} {'mirror r':>8s} {'ratio':>6s}")
    for name, sub in CLASSES.items():
        sl = lab.select("left", cell_class="gustatory", nerve="MxLbN", cell_sub_class=sub)
        sr = lab.select("right", cell_class="gustatory", nerve="MxLbN", cell_sub_class=sub)
        rl = run(c, kw, sl, rate, trials)
        rr = run(c, kw, sr, rate, trials)
        a, b = rl[P[:, 0]], rr[P[:, 1]]          # same-side response
        a2, b2 = rl[P[:, 1]], rr[P[:, 0]]        # opposite-side response
        x, y = np.concatenate([a, a2]), np.concatenate([b, b2])
        m = (x > 0) | (y > 0)
        corr = np.corrcoef(x[m], y[m])[0, 1] if m.sum() > 2 and x[m].std() and y[m].std() else np.nan
        ratio = y.sum() / x.sum() if x.sum() else np.nan
        f = lambda r: f"{r[mn9['left']].mean():7.1f}/{r[mn9['right']].mean():<7.1f}"
        print(f"{name:11s} {len(sl):3d} {len(sr):3d} {np.count_nonzero(rl):7d} {np.count_nonzero(rr):7d} "
              f"{f(rl):>17s} {f(rr):>17s} {corr:8.2f} {ratio:6.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--trials", type=int, default=2)
    a = ap.parse_args()
    for title, cfg in CONFIGS.items():
        survey(title, cfg, a.rate, a.trials)


if __name__ == "__main__":
    main()
