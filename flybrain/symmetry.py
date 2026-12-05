"""Left/right symmetry repairs for the FlyWire connectome.

Finding (README, "Symmetry"): the brain as a whole is symmetric, but many
sensory classes are not. Labellar taste is the clearest case. The gustatory
neurons in the right maxillary-labial nerve exist in normal numbers (141 vs
145) but carry about half the output synapses of the left ones (sugar: median
80 vs 219). Mechanosensory neurons in the same nerve are symmetric. So this is
incomplete reconstruction of those axons, not biology. Other classes are
lopsided in either direction: head bristles (right half), leg sense (left
1/8), hearing (left 2/3).

1. mirror_sensory: for each sensory class whose two sides differ by more than
   `ratio` in total output synapses, replace the weaker side's neurons with
   mirror twins of the stronger side's. Labellar taste is mirrored as one block
   (left onto right) whatever the per-class ratio, since the nerve-level
   evidence is clear. The dorsal rim of the eye (DRA, polarized light) is
   not mirrored: its targets are optic-lobe columns, a map of the sky that
   type labels can't pair.

   A twin copies one source neuron's labels and outgoing connections, with
   every target swapped for its counterpart on the other side:
     - target with a twin (mirror_map: one cell per side, or matched by
       wiring in types of up to 10 cells per side): that twin
     - otherwise: shared evenly among the type's untwinned cells on the
       mirrored side, scaled so each receives what one untwinned cell
       receives on average; dropped if there are none (that cell has no
       counterpart). Each cell keeps its own amount of input: spreading the
       input of 4 left CB2065 cells over the 2 labelled right ones instead
       doubled their drive and tipped the feeding program on one side only.
     - midline neurons (side "center"): the same neuron
     - untyped, or no cell of that type on the mirrored side: dropped (counted)
   Connections onto other sensory neurons are skipped (they are input-only in
   the standard build). The replaced neurons lose their outputs and leave the
   labels, so `select(side=..., ...)` returns the twins. Twins get synthetic
   negative root IDs.

2. mirror_map: pairs each neuron with its counterpart across the midline.

3. average_sides: average each connection between two twinned neurons with
   its mirror image. Then, for the types that have too many cells per side to
   pair one by one (LC types, hundreds of cells), average at the population
   level: the total input from the left cells of the type onto each twinned
   neuron is made equal to the average of that and what the right cells give
   its mirror twin (ipsilateral and contralateral separately), by scaling the
   individual synapse counts. Done for outputs of such types onto twinned
   neurons, and for inputs onto them from twinned neurons.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

OTHER = {"left": "right", "right": "left"}
SENSORY = ["sensory", "sensory_ascending"]


# retinotopic: their targets are optic-lobe columns that type labels can't pair
NOT_MIRRORED = {("visual", "DRA")}


def _units(labels, ratio, min_n, out_syn):
    """[(name, source idx, replaced idx)] for each class to mirror."""
    t = labels.table
    s = t[t.super_class.isin(SENSORY) & t.side.isin(["left", "right"])]
    taste = (s.cell_class == "gustatory") & (s.nerve == "MxLbN")
    units = [("labellar taste", np.array(sorted(s[taste & (s.side == "left")].index)),
              np.array(sorted(s[taste & (s.side == "right")].index)))]
    rest = s[~taste]
    for (cc, sub), g in rest.groupby([rest.cell_class.fillna("-"), rest.cell_sub_class.fillna("-")]):
        L = np.array(sorted(g[g.side == "left"].index))
        R = np.array(sorted(g[g.side == "right"].index))
        if min(len(L), len(R)) < min_n or (cc, sub) in NOT_MIRRORED:
            continue
        oL, oR = out_syn[L].sum(), out_syn[R].sum()
        if oR > ratio * oL:
            units.append((f"{cc}/{sub}", R, L))
        elif oL > ratio * oR:
            units.append((f"{cc}/{sub}", L, R))
    return units


def mirror_sensory(conn, labels, ratio=1.5, min_n=3, verbose=True):
    t = labels.table
    W = conn.W.tocsr()
    out_syn = np.asarray(abs(W).sum(1)).ravel()
    units = _units(labels, ratio, min_n, out_syn)
    sensory = np.zeros(conn.n, bool)
    sensory[labels.select(super_class=SENSORY)] = True

    typ = t.cell_type.reindex(range(conn.n)).to_numpy(object)
    side = t.side.reindex(range(conn.n)).to_numpy(object)
    typed = t[t.cell_type.notna() & t.side.isin(["left", "right"])]
    members = {k: np.array(sorted(g.index)) for k, g in typed.groupby(["cell_type", "side"])}
    twin = mirror_map(labels, conn.n, W)
    # cells without a twin, per type and side
    spare = {}
    for k, idx in members.items():
        u = idx[twin[idx] < 0]
        if len(u):
            spare[k] = u

    rows, cols, vals = [], [], []
    base = conn.n
    twin_rows, replaced, report = [], [], []
    for name, src, dst in units:
        kept = dropped = 0.0
        for i in src:
            k = base + len(twin_rows)
            lo, hi = W.indptr[i], W.indptr[i + 1]
            for j, w in zip(W.indices[lo:hi], W.data[lo:hi]):
                if sensory[j]:
                    continue
                if side[j] == "center":
                    tgt, share = np.array([j]), np.array([1.0])
                elif twin[j] >= 0:
                    tgt, share = np.array([twin[j]]), np.array([1.0])
                elif isinstance(typ[j], str) and side[j] in OTHER and (typ[j], OTHER[side[j]]) in spare:
                    tgt = spare[(typ[j], OTHER[side[j]])]
                    nl = len(spare[(typ[j], side[j])])
                    share = np.full(len(tgt), 1.0 / nl)
                else:
                    dropped += abs(w)
                    continue
                kept += abs(w)
                rows += [k] * len(tgt)
                cols += list(tgt)
                vals += list(w * share)
            twin_rows.append(i)
        replaced.append(dst)
        report.append((name, len(dst), len(src), OTHER[side[src[0]]], out_syn[dst].sum() / out_syn[src].sum(),
                       kept / (kept + dropped) if kept + dropped else 1.0))

    replaced = np.concatenate(replaced)
    conn.drop_outputs_from(replaced)
    n_new = base + len(twin_rows)
    old = conn.W.tocoo()
    conn.W = sp.csr_matrix(
        (np.concatenate([old.data, np.asarray(vals, np.float32)]),
         (np.concatenate([old.row, rows]).astype(np.int64),
          np.concatenate([old.col, cols]).astype(np.int64))),
        shape=(n_new, n_new))
    conn.W.sum_duplicates()
    new_ids = -np.arange(1, len(twin_rows) + 1, dtype=np.int64)
    conn.flyids = np.concatenate([conn.flyids, new_ids])
    for k, f in enumerate(new_ids):
        conn.index_of[int(f)] = base + k
    conn.n = n_new

    twins = t.loc[twin_rows].copy()
    twins["root_id"] = new_ids
    twins["side"] = twins.side.map(OTHER)
    twins["status"] = "mirror_twin"
    twins.index = pd.Index(np.arange(base, n_new), name=t.index.name)
    labels.table = pd.concat([t.drop(index=replaced), twins])

    if verbose:
        print(f"[symmetry] mirrored {len(units)} sensory classes, {len(replaced)} neurons replaced by "
              f"{len(twin_rows)} twins:")
        for name, nd, ns, sd, r, f in report:
            print(f"    {name:42s} {sd:5s} side: {nd:3d} -> {ns:3d} neurons; "
                  f"had {r:4.2f}x the synapses; {f:.1%} mapped")
    return report


def mirror_map(labels, n, W=None, max_cells=10, rounds=2):
    """index -> index of its mirror twin, -1 where there is none.

    Cell types with exactly one cell per side are twinned directly. If the
    connectivity W is given, cells of types with 2..max_cells cells per side
    are then matched one-to-one across the midline: each cell is described by
    its input and output synapses to/from already-twinned neurons (expressed
    on the left side), and left and right cells are paired by the best total
    cosine similarity (Hungarian assignment). Repeated `rounds` times, since
    each round twins more neurons to compare against. With unequal counts the
    extra cells stay unmatched.

    Check (README): matching on outputs alone and on inputs alone agree for
    78% of cells in 2-cell types (chance 50%), 70% for 3-5 (29%), 54% for
    6-10 (14%), 24% for 11-30 (6%). Above ~10 cells per side the cells of a
    type are close to interchangeable, hence the default max_cells."""
    from scipy.optimize import linear_sum_assignment
    t = labels.table
    t = t[t.cell_type.notna() & t.side.isin(["left", "right"])]
    groups = {ty: (np.array(sorted(g[g.side == "left"].index)), np.array(sorted(g[g.side == "right"].index)))
              for ty, g in t.groupby("cell_type")}
    m = np.full(n, -1, np.int64)
    for L, R in groups.values():
        if len(L) == 1 and len(R) == 1:
            m[L[0]], m[R[0]] = R[0], L[0]
    if W is None:
        return m
    A = abs(W).tocsr().astype(np.float32)
    AT = A.T.tocsr()
    is_left = np.zeros(n, bool)
    is_left[t.index[t.side == "left"]] = True
    multi = [(L, R) for L, R in groups.values() if 2 <= min(len(L), len(R)) and max(len(L), len(R)) <= max_cells]
    for _ in range(rounds):
        # canonical partner index: twinned neurons, expressed by their left member
        canon = np.where(m >= 0, np.where(is_left, np.arange(n), m), -1)
        keep = canon >= 0
        P = sp.csr_matrix((np.ones(keep.sum(), np.float32), (np.nonzero(keep)[0], canon[keep])), shape=(n, n))
        F = sp.hstack([A @ P, AT @ P]).tocsr()          # outputs, inputs
        norm = np.sqrt(np.asarray(F.multiply(F).sum(1)).ravel()) + 1e-9
        for L, R in multi:
            S = (F[L] @ F[R].T).toarray() / norm[L][:, None] / norm[R][None, :]
            a, b = linear_sum_assignment(-S)
            m[L[a]], m[R[b]] = R[b], L[a]
    return m


def average_sides(conn, labels, population=True, verbose=True):
    """Replace each connection between two twinned neurons with the mean of it
    and its mirror image (in place). Connections that involve a neuron without
    an exact twin are left alone.

    Left/right counterparts in FlyWire often differ 1.5-2x in synapse count,
    from both real individual variation and reconstruction. Averaging gives a
    'typical' fly whose two sides are wired alike where we can tell which cell
    matches which."""
    m = mirror_map(labels, conn.n, conn.W)
    W = conn.W.tocoo()
    both = (m[W.row] >= 0) & (m[W.col] >= 0)
    A = sp.csr_matrix((W.data[both], (W.row[both], W.col[both])), shape=conn.W.shape)
    B = sp.csr_matrix((W.data[both], (m[W.row[both]], m[W.col[both]])), shape=conn.W.shape)
    rest = sp.csr_matrix((W.data[~both], (W.row[~both], W.col[~both])), shape=conn.W.shape)
    conn.W = (rest + (A + B) * 0.5).tocsr()
    conn.W.sum_duplicates()
    conn.W.eliminate_zeros()
    if population:
        W1, n1 = _population_average(conn.W, m, labels, conn.n)
        W2, n2 = _population_average(W1.T.tocsr(), m, labels, conn.n)
        conn.W = W2.T.tocsr()
        conn.W.eliminate_zeros()
        if verbose:
            print(f"[symmetry] population averaging: {n1} output and {n2} input synapse groups rescaled")
    if verbose:
        tw = (m >= 0).sum()
        print(f"[symmetry] {tw} twinned neurons; {both.sum()} connections "
              f"({abs(W.data[both]).sum() / abs(W.data).sum():.1%} of synapses) averaged with their mirror")
    return m


def _population_average(W, twin, labels, n):
    """Population-level averaging of connections from untwinned multi-cell
    types onto twinned neurons (rows of W are presynaptic). Returns a new
    csr matrix and the number of rescaled connections; connections of twinned
    or untyped presynaptic neurons are untouched."""
    t = labels.table
    side_of = t.side.reindex(range(n)).to_numpy(object)
    t = t[t.cell_type.notna() & t.side.isin(["left", "right"])]
    t = t[twin[t.index] < 0]
    W = W.tocsr()
    twinned = twin >= 0
    rows_out, cols_out, data_out = [], [], []
    changed = np.zeros(n, bool)
    n_scaled = 0
    for ty, g in t.groupby("cell_type"):
        L = np.array(sorted(g[g.side == "left"].index))
        R = np.array(sorted(g[g.side == "right"].index))
        if len(L) < 2 or len(R) < 2:
            continue
        S = {"L": np.asarray(abs(W[L]).sum(0)).ravel(), "R": np.asarray(abs(W[R]).sum(0)).ravel()}
        tj = np.nonzero(twinned & (S["L"] + S["R"] > 0))[0]
        if len(tj) == 0:
            continue
        m = twin[tj]
        for key, idx in (("L", L), ("R", R)):
            other = "R" if key == "L" else "L"
            # my total onto tj averaged with the other side's total onto tj's mirror twin
            avg = 0.5 * (S[key][tj] + S[other][m])
            factor = np.ones(n)
            ok = S[key][tj] > 0
            factor[tj[ok]] = avg[ok] / S[key][tj][ok]
            sub = W[idx].tocoo()
            f = factor[sub.col]
            n_scaled += int((f != 1.0).sum())
            rows_out.append(idx[sub.row]); cols_out.append(sub.col); data_out.append(sub.data * f)
            changed[idx] = True
    if not rows_out:
        return W, 0
    keep = sp.diags((~changed).astype(np.float32))
    new = sp.csr_matrix((np.concatenate(data_out).astype(np.float32),
                         (np.concatenate(rows_out), np.concatenate(cols_out))), shape=W.shape)
    return (keep @ W + new).tocsr(), n_scaled
