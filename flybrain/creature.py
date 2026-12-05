"""The interface between the fly brain and a body.

A body does two things each tick:
  1. sense: say how strongly each object-detector neuron group is driven
     (`drive[(lc_type, side)] = Hz`, side 'left' / 'right'), and whether the
     mouth is touching sugar;
  2. act: read back three numbers from the walking command neurons:
       forward  mean Hz of DNp09 (forward walking), both sides
       turn     (DNa01 + DNa02 on the right) - (DNa01 + DNa02 on the left), Hz;
                positive = turn right (these neurons fire on the side the fly
                turns toward)
       back     mean Hz of MDN (backward walking)
       feed     mean Hz of the feeding motor neurons (CB0701)

The brain is the standard one (flybrain.setup.build): symmetric sides,
unmodified connectome. Everything on the body side is ours. LC types:
LC6 / LC17 / LC18 / LPLC2 / LC4 drive steering away from the driven side;
LC9 / LC31a drive forward walking (same side) with steering (see README).
"""
from dataclasses import dataclass

import numpy as np

from .fast import Brain
from .setup import build, hum

LC_TYPES = ["LC4", "LC6", "LC9", "LC10a", "LC11", "LC12", "LC17", "LC18", "LC31a", "LPLC2"]


@dataclass
class Commands:
    forward: float
    turn: float
    back: float
    feed: float


class Creature:
    def __init__(self, seed=0, central_hum=False, window_ms=100.0, built=None):
        c, lab, kw = built or build(verbose=False)
        self.c, self.lab = c, lab
        self.window_ms = window_ms
        groups, self._slot = [], {}
        n = 0
        for t in LC_TYPES:
            for side in ("left", "right"):
                idx = lab.select(side, cell_type=t)
                self._slot[(t, side)] = slice(n, n + len(idx))
                groups.append(idx)
                n += len(idx)
        sugar = lab.select(cell_class="gustatory", cell_sub_class=["sugar", "sugar/low_salt"])
        self._slot["sugar"] = slice(n, n + len(sugar))
        groups.append(sugar)
        stim = np.concatenate(groups)
        mv = lab.movement_neurons()
        self._watch_names = ["DNp09_L", "DNp09_R", "DNa01_L", "DNa01_R", "DNa02_L", "DNa02_R", "MDN_L", "MDN_R"]
        watch, self._wslot = [], {}
        for k in self._watch_names:
            self._wslot[k] = slice(len(watch), len(watch) + len(mv[k]))
            watch += list(mv[k])
        mn9 = lab.select(cell_type="CB0701")
        self._wslot["MN9"] = slice(len(watch), len(watch) + len(mn9))
        watch += list(mn9)
        H = hum(lab, regions=("central_complex",)) if central_hum else {}
        self.brain = Brain(c, stim=stim, watch=watch, seed=seed, **kw, **H)
        self._rates = np.zeros(len(stim))
        self._stim_len = len(stim)
        self._hist = []  # recent per-tick spike counts of watched neurons
        self.brain.run(200)

    def sense(self, drive=None, sugar=False):
        r = np.zeros(self._stim_len)
        for key, hz in (drive or {}).items():
            r[self._slot[key]] = hz
        if sugar:
            r[self._slot["sugar"]] = 60.0
        self.brain.set_rates(r)

    def tick(self, ms=50):
        rec = self.brain.run(ms)                       # (steps, n_watch)
        self._hist.append((ms, rec.sum(0)))
        while sum(m for m, _ in self._hist) > self.window_ms and len(self._hist) > 1:
            self._hist.pop(0)
        total_ms = sum(m for m, _ in self._hist)
        counts = sum(c for _, c in self._hist)
        hz = lambda k: counts[self._wslot[k]].mean() / (total_ms / 1000.0)
        return Commands(
            forward=(hz("DNp09_L") + hz("DNp09_R")) / 2,
            turn=(hz("DNa01_R") + hz("DNa02_R")) - (hz("DNa01_L") + hz("DNa02_L")),
            back=(hz("MDN_L") + hz("MDN_R")) / 2,
            feed=hz("MN9"))
