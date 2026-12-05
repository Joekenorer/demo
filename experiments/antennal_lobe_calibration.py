"""Give the antennal lobe its own parameters and score them against
qualitative fly physiology, over all 53 smell receptor (ORN) types.

Parameters
  s_orn  multiplies every output connection of ORNs (receptor-to-projection
         neuron synapses are unusually strong and reliable in flies)
  U_orn  depression of ORN synapses (strong and well documented)
  U_al   depression of all other antennal lobe neurons (ALLN/ALPN/ALON/ALIN)
  tau_rec = 500 ms for both

Score, each ORN type driven alone (left side, 50 Hz, 500 ms):
  storms   types that leave activity 100-200 ms after the stimulus stops (want 0)
  own PN   types whose own glomerulus's projection neurons fire (want all)
  KC%      median Kenyon cells active per type, and how many types land in
           1-20% (want sparse but present)

    python -m experiments.antennal_lobe_calibration [--s 1,2,4] [--Uorn 0,0.5] [--Ual 0,0.2,0.4]
"""
import argparse
import itertools
import time

import numpy as np
import scipy.sparse as sp

from flybrain.fast import Brain
from flybrain.setup import build


def score(c, lab, kw, types, rate=50.0):
    kc = lab.select(cell_class="Kenyon_Cell")
    t = lab.table
    pn_types = t[t.cell_class == "ALPN"].cell_type.dropna().unique()
    res = []
    for ct in types:
        stim = lab.select("left", cell_type=ct)
        glom = ct[4:]
        own = lab.select(cell_type=[p for p in pn_types if p.startswith(glom + "_")])
        b = Brain(c, stim=stim, seed=7, **kw)
        b.set_rates(rate)
        b.run(500)
        r = b.counts / 0.5
        b.set_rates(0)
        b.run(100)
        before = b.counts.copy()
        b.run(100)
        res.append(dict(type=ct, after=np.count_nonzero(b.counts - before),
                        own_pn=(r[own].max() if len(own) else np.nan),
                        kc=100 * np.count_nonzero(r[kc]) / len(kc),
                        active=np.count_nonzero(r)))
    return res


def configure(c0, lab, kw0, s_orn, U_orn, U_al, tau=500.0):
    orn = lab.select(cell_class="olfactory")
    al = lab.select(cell_class=["ALLN", "ALPN", "ALON", "ALIN"])
    scale = np.ones(c0.n)
    scale[orn] = s_orn
    c0.W = sp.diags(scale) @ c0.W0
    u = np.zeros(c0.n)
    u[orn] = U_orn
    u[al] = U_al
    return dict(kw0, U=u, tau_rec=tau)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s", default="1,2,4")
    ap.add_argument("--Uorn", default="0,0.5")
    ap.add_argument("--Ual", default="0,0.2,0.4")
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    c, lab, kw0 = build(verbose=False)
    c.W0 = c.W.tocsr().copy()
    t = lab.table
    types = sorted(t[(t.cell_class == "olfactory") & (t.side == "left")].cell_type.dropna().unique())
    print(f"{len(types)} ORN types, 50 Hz, left side\n")
    print(f"{'s_orn':>5s} {'U_orn':>5s} {'U_al':>5s} {'storms':>7s} {'own PN':>7s} "
          f"{'KC% med':>8s} {'KC 1-20%':>9s} {'time':>5s}")
    for s, uo, ua in itertools.product(*(map(float, x.split(",")) for x in (a.s, a.Uorn, a.Ual))):
        t0 = time.time()
        kw = configure(c, lab, kw0, s, uo, ua)
        res = score(c, lab, kw, types)
        with_pn = [x for x in res if not np.isnan(x["own_pn"])]
        kcs = np.array([x["kc"] for x in res])
        print(f"{s:5.1f} {uo:5.2f} {ua:5.2f} {sum(x['after'] > 0 for x in res):7d} "
              f"{sum(x['own_pn'] > 0 for x in with_pn):3d}/{len(with_pn):<3d} "
              f"{np.median(kcs):8.1f} {int(((kcs >= 1) & (kcs <= 20)).sum()):9d} "
              f"{time.time()-t0:4.0f}s", flush=True)
        if a.detail:
            for x in res:
                print(f"    {x['type']:10s} after {x['after']:5d} ownPN {x['own_pn']:6.0f} "
                      f"KC% {x['kc']:5.1f} active {x['active']}")


if __name__ == "__main__":
    main()
