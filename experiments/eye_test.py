"""Does what the body sees reach the walking neurons?

The retina (flybrain/eye.py) turns an image into photoreceptor drive: a bright
background (60 Hz) with objects as darker patches. Standard brain plus hum.
Each condition runs 1 s of bright field, then 1 s of the stimulus, in 20 ms
frames; reported is the mean Hz over the stimulus second minus the same
neurons' rate in a bright-field control (same seed).

    python -m experiments.eye_test
"""
import numpy as np

from flybrain.eye import Eye, uniform, dark_disk
from flybrain.fast import Brain
from flybrain.setup import build, hum

FRAME = 20  # ms
LC = ["LC4", "LC6", "LC9", "LC10a", "LC11", "LC12", "LC17", "LC18", "LC31a", "LPLC2"]


def stimuli():
    n = 50
    return {
        "bright (control)": lambda k: uniform(1.0),
        "lights off": lambda k: uniform(0.0),
        "dark disk 25deg ahead, static": lambda k: dark_disk(0, 0, 25),
        "dark disk 25deg, left side, static": lambda k: dark_disk(-70, 0, 25),
        "dark disk 25deg, right side, static": lambda k: dark_disk(70, 0, 25),
        "looming disk ahead (5->60deg)": lambda k: dark_disk(0, 0, 5 + 55 * k / n),
        "disk crossing left to right (-80->80)": lambda k: dark_disk(-80 + 160 * k / n, 0, 15),
        "disk crossing right to left": lambda k: dark_disk(80 - 160 * k / n, 0, 15),
        "disk above, static (elev +50)": lambda k: dark_disk(0, 50, 25),
    }


def main():
    c, lab, kw = build(verbose=False)
    eye = Eye(lab)
    H = hum(lab)
    move = lab.movement_neurons()
    lc = {n: lab.select(cell_type=n) for n in LC}
    dn = lab.select(super_class="descending")
    names = ["MDN", "DNp09", "DNa01", "DNa02"]

    def trial(f_at, seed=1):
        b = Brain(c, stim=eye.neurons, seed=seed, **kw, **H)
        b.set_rates(eye.rates(uniform(1.0)))
        b.run(1500)
        b.counts[:] = 0
        for k in range(1000 // FRAME):
            b.set_rates(eye.rates(uniform(1.0))); b.run(FRAME)
        b.counts[:] = 0
        for k in range(1000 // FRAME):
            b.set_rates(eye.rates(f_at(k))); b.run(FRAME)
        return b.counts.astype(float)        # spikes in 1 s = Hz

    ctrl = trial(lambda k: uniform(1.0))
    print(f"{'stimulus':40s} {'LC (mean Hz, all types)':>10s}  " + "  ".join(f"{n}_L {n}_R" for n in names) + "   DNs active   >100 Hz")
    for name, mk in stimuli().items():
        if name.startswith("bright"):
            r = ctrl
        else:
            r = trial(lambda k, mk=mk: mk(k))
        d = r - ctrl
        lcm = np.mean([r[v].mean() for v in lc.values()])
        cols = []
        for n in names:
            for s in "LR":
                cols.append(f"{r[move[f'{n}_{s}']].mean():5.1f}")
        print(f"{name:40s} {lcm:10.2f}  " + "  ".join(f"{x:>7s}" for x in cols) + f"   {int((r[dn] > 0).sum()):4d}      {int((r > 100).sum()):3d}", flush=True)


if __name__ == "__main__":
    main()
