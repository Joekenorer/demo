"""With the vision/central-complex hum on: do the walking neurons stay quiet at
rest, do sugar and object-detecting vision still work, and does light on the
eyes reduce activity in its direct targets?

    python -m experiments.hum_checks
"""
import numpy as np

from flybrain.fast import Brain
from flybrain.setup import build, hum


def main():
    c, lab, kw = build(verbose=False)
    t = lab.table
    H = hum(lab)
    move = lab.movement_neurons()
    sg = lab.select(cell_class="gustatory", cell_sub_class=["sugar", "sugar/low_salt"])
    mn9 = lab.select(cell_type="CB0701")
    lc = lab.select(cell_type=["LC31a", "LC9"])
    eyes = np.array([i for i in lab.select(super_class="sensory", cell_class="visual")
                     if t.cell_sub_class.get(i) not in ("ocellar", "DRA")])
    W = c.W.tocsr()
    tgt = np.nonzero(np.asarray(abs(W[eyes]).sum(0)).ravel() >= 20)[0]

    def run(stim, rate, with_hum, seed=1):
        b = Brain(c, stim=stim, seed=seed, **kw, **(H if with_hum else {}))
        b.run(1500)
        out = []
        for ms, r in [(1000, 0), (1000, rate), (1000, 0)]:
            b.set_rates(r); b.counts[:] = 0; b.run(ms); out.append(b.counts / (ms / 1000))
        return out

    names = ["MDN", "DNp09", "DNa01", "DNa02"]
    def dn(r):
        return " ".join(f"{n} {np.mean([r[move[f'{n}_{s}']].mean() for s in 'LR']):5.1f}" for n in names)

    for label, with_hum in (("no hum", False), ("hum", True)):
        pre, on, post = run(sg, 60, with_hum)
        print(f"[{label}] sugar 60 Hz: MN9 rest {pre[mn9].mean():.1f}  sugar {on[mn9].mean():.1f}  after {post[mn9].mean():.1f}; "
              f"neurons >100 Hz at rest {(pre > 100).sum()}")
        pre, on, post = run(lc, 50, with_hum)
        print(f"[{label}] LC31a/LC9 50 Hz: walking neurons rest: {dn(pre)} | driven: {dn(on)} | after: {dn(post)}")
    pre, on, post = run(eyes, 50, True)
    act = tgt[pre[tgt] > 0.5]
    print(f"[hum] eyes (photoreceptors) 50 Hz: direct targets active at rest {len(act)}: "
          f"{pre[act].mean():.2f} -> {on[act].mean():.2f} Hz in light ({(on[act] < pre[act] - 0.5).sum()} down, "
          f"{(on[act] > pre[act] + 0.5).sum()} up), {post[act].mean():.2f} after")
    print(f"[hum] walking neurons, eyes lit: rest {dn(pre)} | light {dn(on)} | after {dn(post)}; "
          f"hot in light {(on > 100).sum()}, after {(post > 100).sum()}")


if __name__ == "__main__":
    main()
