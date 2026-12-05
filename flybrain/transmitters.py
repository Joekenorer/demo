"""Assign each neuron a synaptic role from its transmitter.

  excitatory  acetylcholine
  inhibitory  GABA, glutamate (inhibitory via GluCl in flies), histamine
  modulatory  serotonin, dopamine, octopamine, tyramine: no fast effect; in
              flies these act mostly slowly, through metabotropic receptors

Source per neuron: FlyWire's experimentally known transmitter (`known_nt`)
where it names one, otherwise the image-based prediction (`top_nt`).
In `known_nt`, the first fast transmitter listed wins (a neuron listed as
"acetylcholine, nitric oxide, dopamine" is excitatory); a modulator counts
only if no fast transmitter is listed; "-negative" entries are ignored.
"""
import re

import numpy as np
import scipy.sparse as sp

EXC = {"acetylcholine"}
INH = {"gaba", "glutamate", "histamine"}
MOD = {"serotonin", "dopamine", "octopamine", "tyramine"}


def role_from_known(text):
    if not isinstance(text, str):
        return None
    tokens = [t.strip().lower() for t in re.split(r"[;,]", text)]
    tokens = [t for t in tokens if t and not t.endswith("-negative")]
    for t in tokens:
        if t in EXC:
            return "exc"
        if t in INH:
            return "inh"
    for t in tokens:
        if t in MOD:
            return "mod"
    return None


def role_from_predicted(text):
    if not isinstance(text, str):
        return None
    t = text.lower()
    return "exc" if t in EXC else "inh" if t in INH else "mod" if t in MOD else None


def assign_roles(labels, use_known=True):
    """Series index -> 'exc' / 'inh' / 'mod' (labelled neurons only), and
    the source used for each ('known' / 'predicted')."""
    t = labels.table
    known = t.known_nt.map(role_from_known) if use_known else t.known_nt.map(lambda _: None)
    pred = t.top_nt.map(role_from_predicted)
    role = known.fillna(pred)
    source = np.where(known.notna(), "known", np.where(pred.notna(), "predicted", "none"))
    return role, source


def apply_roles(conn, role):
    """Re-sign every outgoing connection of each labelled neuron from its role,
    and drop the fast connections of modulatory neurons. Unlabelled neurons
    keep the base model's sign. Returns counts of changes."""
    sign = np.zeros(conn.n)
    keep_base = np.ones(conn.n, bool)
    for r, s in (("exc", 1.0), ("inh", -1.0), ("mod", 0.0)):
        idx = role.index[role == r].to_numpy()
        sign[idx] = s
        keep_base[idx] = False
    coo = conn.W.tocoo()
    base_sign = np.sign(coo.data)
    new_sign = np.where(keep_base[coo.row], base_sign, sign[coo.row])
    flipped = int(((new_sign != base_sign) & (new_sign != 0)).sum())
    dropped = int((new_sign == 0).sum())
    data = np.abs(coo.data) * new_sign
    keep = data != 0
    conn.W = sp.csr_matrix((data[keep], (coo.row[keep], coo.col[keep])), shape=conn.W.shape)
    return dict(flipped=flipped, dropped=dropped)
