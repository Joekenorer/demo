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
import copy
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .fast import Brain
from .setup import build, hum

LC_TYPES = ["LC4", "LC6", "LC9", "LC10a", "LC11", "LC12", "LC17", "LC18", "LC31a", "LPLC2"]


@dataclass
class Commands:
    forward: float
    turn: float
    back: float
    feed: float


# command neurons the learned layer can drive, and the explore drive acts on
COMMANDS = ["DNp09_L", "DNp09_R", "DNa02_L", "DNa02_R"]
LEARN_K = 300.0   # synapse counts shared by one pre-group at gain 1 (calibrated: gain 0.5 gives ~27 Hz, 1.0 gives ~70 Hz at 50 Hz drive)


class Creature:
    """learn=True adds a plastic layer (OUR addition, off by default): every
    cell of each LC group gets a connection to every cell of the four command
    groups in COMMANDS, strength gain[x, c] * LEARN_K / (cells in group x),
    starting at 0. Set the gains with set_gain(); the brain itself is
    untouched. `explore` in sense() activates DNp09 and DNa02 directly (a
    central drive state, as optogenetic P9 activation does in flies)."""

    def __init__(self, seed=0, central_hum=False, window_ms=100.0, built=None, learn=False):
        c, lab, kw = built or build(verbose=False)
        if learn:
            c = copy.copy(c)             # shallow copy: we only replace W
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
        n += len(sugar)
        mv = lab.movement_neurons()
        for k in COMMANDS:
            self._slot[("explore", k)] = slice(n, n + len(mv[k]))
            groups.append(mv[k])
            n += len(mv[k])
        stim = np.concatenate(groups)
        self.pre_keys = [(t, sd) for t in LC_TYPES for sd in ("left", "right")]
        self.pre_idx = [groups[i] for i in range(len(self.pre_keys))]
        self.post_idx = [mv[k] for k in COMMANDS]
        self.learn = learn
        if learn:
            # add (almost) zero connections so the entries exist, then remember where they are
            rows = np.concatenate([np.repeat(p, len(q)) for p in self.pre_idx for q in self.post_idx])
            cols = np.concatenate([np.tile(q, len(p)) for p in self.pre_idx for q in self.post_idx])
            add = sp.csr_matrix((np.full(len(rows), 1e-9, np.float32), (rows, cols)), shape=c.W.shape)
            c.W = (c.W.tocsr() + add).tocsr()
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
        self._prev = self.brain.counts.copy()
        if learn:
            B = self.brain
            self._pos, self._cell_of = [], []
            for x, p in enumerate(self.pre_idx):
                for ci, q in enumerate(self.post_idx):
                    pos = np.array([B.indptr[a] + np.searchsorted(B.indices[B.indptr[a]:B.indptr[a + 1]], b)
                                    for a in p for b in q])
                    self._pos.append((x, ci, pos))
            self._base = {(x, ci): B.data[pos].copy() for x, ci, pos in self._pos}
            self.gain = np.zeros((len(self.pre_keys), len(COMMANDS)))
        self._rates = np.zeros(len(stim))
        self._stim_len = len(stim)
        self._hist = []  # recent per-tick spike counts of watched neurons
        self.brain.run(200)

    def sense(self, drive=None, sugar=False, explore=None):
        """explore: dict command name -> Hz, e.g. {"DNp09_L": 20, "DNa02_R": 12}."""
        r = np.zeros(self._stim_len)
        for key, hz in (drive or {}).items():
            r[self._slot[key]] = hz
        if sugar:
            r[self._slot["sugar"]] = 60.0
        for k, hz in (explore or {}).items():
            r[self._slot[("explore", k)]] = hz
        self.brain.set_rates(r)

    def set_gain(self, gain):
        """Set the learned layer's gains (n_pre x 4, each in [0, 1])."""
        self.gain = np.asarray(gain, float).copy()
        for x, ci, pos in self._pos:
            n_cells = max(len(self.pre_idx[x]), 1)
            self.brain.data[pos] = self._base[(x, ci)] + self.gain[x, ci] * LEARN_K / n_cells

    def group_rates(self, ms):
        """Mean Hz over the last tick of each pre group and each command group."""
        cnt = self.brain.counts
        d = cnt - self._prev
        self._prev = cnt.copy()
        pre = np.array([d[p].mean() for p in self.pre_idx]) / (ms / 1000.0)
        post = np.array([d[q].mean() for q in self.post_idx]) / (ms / 1000.0)
        return pre, post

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
