"""Storm test with neuromodulators given no fast effect.

Applies all three fixes: sensory neurons input-only, graded APL (beta=10),
and no fast synaptic effect from neurons predicted to use serotonin, dopamine
or octopamine (Kenyon cells excluded: FlyWire predicts dopamine for them but
they are known to be cholinergic). Reports activity during 500 ms of stimulus,
neurons still firing 100-200 ms after it stops, Kenyon cell %, MN9, and how
similar the brain's responses to vinegar and geosmin are.

    python -m experiments.modulator_test
"""
import numpy as np

from flybrain.connectome import Connectome
from flybrain.fast import Brain
from flybrain.labels import Labels
from experiments.descending_survey import stimuli
from experiments.sugar_feeding import MN9


def main():
    c = Connectome(783)
    lab = Labels(c)
    S = stimuli(lab, include_smell=True)
    kc = lab.select(cell_class="Kenyon_Cell")
    apl = lab.select(cell_type="APL")
    n_s = c.drop_inputs_to(lab.select(super_class=["sensory", "sensory_ascending"]))
    mods = np.setdiff1d(lab.select(top_nt=["serotonin", "dopamine", "octopamine"]), kc)
    n_m = c.drop_outputs_from(mods)
    print(f"removed {n_s} connections onto sensory neurons; "
          f"{n_m} fast connections from {len(mods)} modulatory neurons")
    rates = {}
    for name in ("sugar_L", "sugar_R", "vinegar(DM1)_L", "vinegar(DM1)_R",
                 "geosmin(DA2)_L", "geosmin(DA2)_R", "bitter_L", "water_L", "grooming_L"):
        b = Brain(c, stim=S[name], seed=7, graded=apl, beta=10.0)
        b.set_rates(150)
        b.run(500)
        r = b.counts / 0.5
        rates[name] = r.copy()
        b.set_rates(0)
        b.run(100)
        before = b.counts.copy()
        b.run(100)
        print(f"{name:16s} active {np.count_nonzero(r):6d}  after {np.count_nonzero(b.counts - before):5d}"
              f"  KC% {100*np.count_nonzero(r[kc])/len(kc):5.1f}  MN9 {r[c.index_of[MN9]]:5.0f}")
    for x, y in (("vinegar(DM1)_L", "geosmin(DA2)_L"), ("vinegar(DM1)_R", "geosmin(DA2)_R"),
                 ("vinegar(DM1)_L", "vinegar(DM1)_R")):
        v, g = rates[x], rates[y]
        m = (v > 0) | (g > 0)
        print(f"{x} ~ {y}: correlation {np.corrcoef(v[m], g[m])[0, 1]:.3f}")


if __name__ == "__main__":
    main()
