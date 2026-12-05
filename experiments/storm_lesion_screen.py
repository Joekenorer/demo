"""Lesion screen: which neuron groups sustain the runaway storm?

Setup: v783 brain, sensory neurons input-only, APL graded (beta=30), vinegar
(ORN_DM1, left) for 500 ms. Then the stimulus stops. Each run silences one
cell class brain-wide (its outgoing connections removed) and counts the
neurons still firing 100-200 ms after the stimulus. A big drop means that
group is part of the self-sustaining loop.

    PYTHONPATH=. python experiments/storm_lesion_screen.py
"""
import numpy as np, scipy.sparse as sp
from flybrain.connectome import Connectome
from flybrain.fast import Brain
from flybrain.labels import Labels
from experiments.descending_survey import stimuli

c = Connectome(783); lab = Labels(c); S = stimuli(lab, include_smell=True)
c.drop_inputs_to(lab.select(super_class=["sensory", "sensory_ascending"]))
apl = lab.select(cell_type="APL"); W0 = c.W
stim = S["vinegar(DM1)_L"]

def after_count(silence_idx):
    mask = np.zeros(c.n, bool); mask[silence_idx] = True
    coo = W0.tocoo(); keep = ~mask[coo.row]          # silenced neurons send nothing
    c.W = sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=W0.shape)
    b = Brain(c, stim=stim, seed=7, graded=apl, beta=30); b.set_rates(150); b.run(500)
    b.set_rates(0); b.run(100); before = b.counts.copy(); b.run(100)
    return np.count_nonzero(b.counts - before)

# who is in the storm?
base_n = after_count(np.array([], np.int64))
b = Brain(c, stim=stim, seed=7, graded=apl, beta=30); b.set_rates(150); b.run(500); b.set_rates(0); b.run(100)
before = b.counts.copy(); b.run(200); act = np.nonzero(b.counts - before)[0]
t = lab.table.reindex(act)
t["grp"] = t.cell_class.fillna(t.super_class).fillna("unlabelled")
groups = t.grp.value_counts()
print(f"baseline: {base_n} neurons still firing after stimulus; storm groups:\n{groups.head(15).to_string()}\n")
print("silence one group (all its neurons, brain-wide), rerun:")
for grp in groups.index[:15]:
    if grp == "olfactory": continue
    col = "cell_class" if grp in set(lab.table.cell_class.dropna()) else "super_class"
    idx = lab.select(**{col: grp}) if grp != "unlabelled" else np.array([], np.int64)
    if not len(idx): continue
    print(f"  {grp:28s} ({len(idx):5d} neurons): after = {after_count(idx)}")
