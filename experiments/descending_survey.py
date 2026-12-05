"""Which senses reach the fly's walking command neurons?

Standard brain (flybrain.setup.build). Drives one labelled sensory group at a
time, left or right side, for 500 ms, and reports:
  active   neurons that fired
  after    neurons still firing 100-200 ms after the stimulus stops (storm)
  the walking-related descending neurons: MDN (backward), DNp09 (forward),
           DNa01/DNa02 (steering), mean Hz per type and side
  DNs      how many descending neurons fired, and the most active others

Smell (antennal lobe) is excluded by default: the model's olfactory system is
either silent or runaway (see README). --include-smell adds two odor channels.

    python -m experiments.descending_survey [--rate 50] [--trials 2] [--include-smell] [--raw-sides]
"""
import argparse

import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build

GROUPS = {
    # taste
    "sugar": dict(cell_class="gustatory", cell_sub_class=["sugar", "sugar/low_salt"]),
    "bitter": dict(cell_class="gustatory", cell_sub_class="bitter"),
    "water": dict(cell_class="gustatory", cell_sub_class="water"),
    "salt(high)": dict(cell_class="gustatory", cell_sub_class="high_salt/heavy_metal"),
    "glutamate": dict(cell_class="gustatory", cell_sub_class="glutamate"),
    "taste_attract": dict(cell_class="gustatory", cell_sub_class="putative_attractive"),
    "taste_aversive": dict(cell_class="gustatory", cell_sub_class="putative_aversive"),
    "taste_peg": dict(cell_class="gustatory", cell_sub_class="taste peg"),
    # touch and body sense
    "grooming": dict(cell_class="mechanosensory", cell_sub_class="grooming"),
    "wind_gravity": dict(cell_class="mechanosensory", cell_sub_class="wind_gravity"),
    "auditory": dict(cell_class="mechanosensory", cell_sub_class="auditory"),
    "head_bristle": dict(cell_class="mechanosensory", cell_sub_class="head bristle"),
    "eye_bristle": dict(cell_class="mechanosensory", cell_sub_class="eye bristle"),
    "mech_taste_peg": dict(cell_class="mechanosensory", cell_sub_class="taste peg"),
    "leg_SA_DMT": dict(cell_class="AN", cell_sub_class="SA_DMT_DMetaN"),
    # humidity and temperature
    "dry": dict(cell_class="hygrosensory", cell_sub_class="dry"),
    "moist": dict(cell_class="hygrosensory", cell_sub_class="moist"),
    "cold": dict(cell_class="thermosensory", cell_sub_class="cold"),
    "heating": dict(cell_class="thermosensory", cell_sub_class="heating"),
    # light
    "ocellar": dict(cell_class="visual", cell_sub_class="ocellar"),
}
SMELL = {
    "vinegar(DM1)": dict(cell_type="ORN_DM1"),
    "geosmin(DA2)": dict(cell_type="ORN_DA2"),
}


def stimuli(lab, include_smell=False):
    s = {}
    groups = dict(GROUPS, **(SMELL if include_smell else {}))
    for name, sel in groups.items():
        for side in ("left", "right"):
            idx = lab.select(side, **sel)
            if len(idx):
                s[f"{name}_{side[0].upper()}"] = idx
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--include-smell", action="store_true")
    ap.add_argument("--raw-sides", action="store_true", help="skip averaging twinned connections")
    a = ap.parse_args()

    c, lab, kw = build(average_sides=not a.raw_sides)
    move = lab.movement_neurons()
    panel = set(np.concatenate(list(move.values())))
    dn_all = lab.select(super_class="descending")
    cols = list(move)
    print(f"drive {a.rate:.0f} Hz, 500 ms, {a.trials} trials; rates in Hz (mean per type and side)\n")
    print(f"{'stimulus':18s} {'n':>4s} {'active':>6s} {'after':>5s} "
          + " ".join(f"{k:>8s}" for k in cols) + "   DNs  most active other descending neurons")
    for name, stim in stimuli(lab, a.include_smell).items():
        counts = np.zeros(c.n)
        after = 0
        for t in range(a.trials):
            b = Brain(c, stim=stim, seed=1000 + t, **kw)
            b.set_rates(a.rate)
            b.run(500)
            counts += b.counts
            b.set_rates(0)
            b.run(100)
            before = b.counts.copy()
            b.run(100)
            after = max(after, np.count_nonzero(b.counts - before))
        r = counts / a.trials / 0.5
        row = " ".join(f"{r[v].mean():8.1f}" for v in move.values())
        others = [i for i in dn_all[np.argsort(-r[dn_all])] if r[i] > 0 and i not in panel][:3]
        extra = ", ".join(f"{lab.name(i)} {r[i]:.0f}" for i in others)
        print(f"{name:18s} {len(stim):4d} {np.count_nonzero(r):6d} {after:5d} {row}   "
              f"{int((r[dn_all] > 0).sum()):3d}  {extra}", flush=True)


if __name__ == "__main__":
    main()
