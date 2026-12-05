"""Does removing lLN1_bc -> lLN1_bc connections stop the vinegar storm? (It mostly does not.)

    PYTHONPATH=. python experiments/eln_self_connection_test.py
"""
import numpy as np, scipy.sparse as sp
from flybrain.fast import Brain
from flybrain.setup import build
from experiments.descending_survey import stimuli
from experiments.storm_test import NAMES
from experiments.sugar_feeding import MN9
c, lab, kw = build()
eln = lab.select(cell_type="lLN1_bc")
m = np.zeros(c.n, bool); m[eln] = True
coo = c.W.tocoo(); keep = ~(m[coo.row] & m[coo.col])
print(f"removed {int((~keep).sum())} lLN1_bc -> lLN1_bc connections; all their other outputs kept")
c.W = sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=c.W.shape)
S = stimuli(lab, include_smell=True); kc = lab.select(cell_class="Kenyon_Cell"); rates = {}
for name in NAMES:
    b = Brain(c, stim=S[name], seed=7, **kw); b.set_rates(150); b.run(500)
    r = b.counts / 0.5; rates[name] = r.copy()
    b.set_rates(0); b.run(100); before = b.counts.copy(); b.run(100)
    print(f"{name:16s} active {np.count_nonzero(r):6d}  after {np.count_nonzero(b.counts-before):5d}  "
          f"KC% {100*np.count_nonzero(r[kc])/len(kc):5.1f}  MN9 {r[c.index_of[MN9]]:5.0f}  eLN Hz {r[eln].mean():5.0f}")
for x, y in (("vinegar(DM1)_L", "geosmin(DA2)_L"), ("vinegar(DM1)_R", "geosmin(DA2)_R"), ("vinegar(DM1)_L", "vinegar(DM1)_R")):
    v, g = rates[x], rates[y]; mm = (v > 0) | (g > 0)
    print(f"{x} ~ {y}: {np.corrcoef(v[mm], g[mm])[0,1]:.3f}")
