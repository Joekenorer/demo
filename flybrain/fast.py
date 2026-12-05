"""Event-driven, Numba-compiled version of the whole-brain LIF model.

Same equations, constants and update order as flybrain/lif.py (the readable
reference), but it only touches neurons that are not sitting at rest, plus the
synapses of neurons that just fired. A neuron drops out of the active list
once it is out of its refractory period and both its voltage offset and its
synaptic drive are below `eps` (1e-3 mV by default), at which point it is
snapped exactly to rest. That is the only approximation versus lif.py.
At 1e-3 mV (7000x below the gap between rest and threshold) the sugar test
gives the same active neurons and MN9 rate as 1e-6.

Graded neurons: some neurons (e.g. APL, the mushroom body's brake) do not
spike in real flies; they release transmitter continuously in proportion to
how depolarized they are. A graded neuron here integrates its voltage like any
other but never fires or resets. Each step it acts on its targets as if it
were spiking at rate = beta * max(0, v - v_rest) Hz (capped at rmax), i.e.
g[target] += w_syn * signed_count * rate * dt. No synaptic delay is applied.

Adaptation (off by default, delta_a=0): real neurons tire when they fire a
lot. Each neuron has an adaptation variable a (mV) that jumps by delta_a at
every spike and decays with time constant tau_a; it is subtracted from the
membrane drive:  dv/dt = (v_rest - v + g - a) / tau_m,  da/dt = -a / tau_a.
Integrated exactly like g. a keeps decaying during the refractory period.

Short-term synaptic depression (off by default, U=0): each neuron has a
pool of ready transmitter x in [0, 1]. A spike delivers its synapses scaled
by x, then uses up a fraction U of it (x -= U*x); x recovers toward 1 with
time constant tau_rec. All synapses of one neuron share its pool. Recovery
is computed lazily at the next spike. U can be a scalar or one value per
neuron (e.g. 0 for neurons that should not depress). With U=0 every spike has full strength,
as in the base model.

Background activity (off by default, bg_rate=0): real neurons are never
silent; synaptic bombardment from the rest of the brain and intrinsic noise
keep them near threshold. Each neuron in bg_idx receives excitatory kicks of
bg_kick mV at bg_rate Hz (Poisson), sampled as one global event stream.

A Brain keeps its state between calls, so it can run in short chunks with
changing sensory input: the shape a live creature needs.
"""
import numpy as np
from numba import njit

from .lif import Params


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _run(n_steps, step0, indptr, indices, data, w_syn,
         v, g, ref, ref_steps, active, n_active, in_active,
         ring, ring_n, delay, stim, stim_p, kick,
         em, es, k, v_rest, v_reset, v_th, eps,
         counts, watch_slot, rec,
         graded, is_graded, beta, rmax, dt,
         a, ea, ka, delta_a,
         ring_s, xpool, last_spk, U, tau_rec_steps,
         bg_idx, bg_lambda, bg_kick):
    for s in range(n_steps):
        slot = (step0 + s) % delay
        # 1. deliver spikes emitted `delay` steps ago
        for q in range(ring_n[slot]):
            pre = ring[slot, q]
            sc = w_syn * ring_s[slot, q]
            for kk in range(indptr[pre], indptr[pre + 1]):
                post = indices[kk]
                g[post] += sc * data[kk]
                if in_active[post] == 0:
                    in_active[post] = 1
                    active[n_active] = post
                    n_active += 1
        ring_n[slot] = 0
        # 2. integrate active neurons (frozen while refractory)
        for q in range(n_active):
            i = active[q]
            if ref[i] > 0:
                ref[i] -= 1
            else:
                v[i] = v_rest + (v[i] - v_rest) * em + g[i] * k - a[i] * ka
                g[i] *= es
            a[i] *= ea
        # 2b. graded neurons release continuously in proportion to depolarisation
        for q in range(graded.shape[0]):
            j = graded[q]
            depol = v[j] - v_rest
            if depol > 0.0:
                rate = beta * depol
                if rate > rmax:
                    rate = rmax
                amt = w_syn * rate * dt / 1000.0
                for kk in range(indptr[j], indptr[j + 1]):
                    post = indices[kk]
                    g[post] += amt * data[kk]
                    if in_active[post] == 0:
                        in_active[post] = 1
                        active[n_active] = post
                        n_active += 1
        # 3. Poisson kicks into stimulated neurons
        for q in range(stim.shape[0]):
            if stim_p[q] > 0.0 and np.random.random() < stim_p[q]:
                i = stim[q]
                v[i] += kick
                if in_active[i] == 0:
                    in_active[i] = 1
                    active[n_active] = i
                    n_active += 1
        # 3b. background (spontaneous) kicks: a Poisson number of events per
        # step, each landing on a random neuron of the background set
        if bg_lambda > 0.0:
            for _e in range(np.random.poisson(bg_lambda)):
                i = bg_idx[np.random.randint(bg_idx.shape[0])]
                v[i] += bg_kick
                if in_active[i] == 0:
                    in_active[i] = 1
                    active[n_active] = i
                    n_active += 1
        # 4. threshold, reset, and drop neurons that have settled
        m = 0
        for q in range(n_active):
            i = active[q]
            if v[i] > v_th and is_graded[i] == 0:
                v[i] = v_reset
                g[i] = 0.0
                a[i] += delta_a
                ref[i] = ref_steps[i]
                counts[i] += 1
                scale = 1.0
                if U[i] > 0.0:
                    now = step0 + s
                    xi = 1.0 - (1.0 - xpool[i]) * np.exp(-(now - last_spk[i]) / tau_rec_steps)
                    scale = xi
                    xpool[i] = xi - U[i] * xi
                    last_spk[i] = now
                ring[slot, ring_n[slot]] = i
                ring_s[slot, ring_n[slot]] = scale
                ring_n[slot] += 1
                if watch_slot[i] >= 0:
                    rec[s, watch_slot[i]] += 1
            if ref[i] == 0 and abs(v[i] - v_rest) < eps and abs(g[i]) < eps \
                    and a[i] < eps:
                v[i] = v_rest
                g[i] = 0.0
                a[i] = 0.0
                in_active[i] = 0
            else:
                active[m] = i
                m += 1
        n_active = m
    return n_active


class Brain:
    """One fly brain with persistent state.

    stim: neuron indices that can be driven (sensory neurons). Their drive
    rate (Hz) can change between run() calls via set_rates().
    watch: neuron indices whose spikes are reported per step (e.g. motor or
    descending neurons that will drive a body).
    """

    def __init__(self, conn, stim=(), watch=(), params=Params(), seed=0, eps=1e-3,
                 graded=(), beta=0.0, rmax=np.inf, delta_a=0.0, tau_a=150.0,
                 U=0.0, tau_rec=200.0, bg_idx=(), bg_rate=0.0, bg_kick=0.0):
        p = self.p = params
        N = conn.n
        W = conn.W.tocsr()
        self.indptr = W.indptr.astype(np.int64)
        self.indices = W.indices.astype(np.int32)
        self.data = W.data.astype(np.float64)
        self.v = np.full(N, p.v_rest)
        self.g = np.zeros(N)
        self.ref = np.zeros(N, np.int32)
        self.stim = np.asarray(stim, np.int64)
        self.stim_p = np.zeros(len(self.stim))
        self.ref_steps = np.full(N, round(p.t_ref / p.dt), np.int32)
        self.ref_steps[self.stim] = 0
        self.active = np.zeros(N, np.int64)
        self.in_active = np.zeros(N, np.uint8)
        self.n_active = 0
        self.delay = round(p.t_delay / p.dt)
        self.ring = np.zeros((self.delay, N), np.int64)
        self.ring_n = np.zeros(self.delay, np.int64)
        self.ring_s = np.ones((self.delay, N))
        self.xpool = np.ones(N)
        self.last_spk = np.zeros(N, np.int64)
        self.U = np.broadcast_to(np.asarray(U, float), (N,)).copy()  # scalar or per neuron
        self.tau_rec_steps = tau_rec / p.dt
        self.counts = np.zeros(N, np.int64)
        self.watch = np.asarray(watch, np.int64)
        self.watch_slot = np.full(N, -1, np.int64)
        self.watch_slot[self.watch] = np.arange(len(self.watch))
        self.graded = np.asarray(graded, np.int64)
        self.is_graded = np.zeros(N, np.uint8)
        self.is_graded[self.graded] = 1
        self.beta, self.rmax = float(beta), float(rmax)
        self.a = np.zeros(N)
        self.delta_a = float(delta_a)
        self.ea = np.exp(-p.dt / tau_a)
        self.ka = tau_a / (tau_a - p.tau_m) * (self.ea - np.exp(-p.dt / p.tau_m))
        self.bg_idx = np.asarray(bg_idx, np.int64) if len(bg_idx) else np.zeros(1, np.int64)
        self.bg_lambda = len(bg_idx) * bg_rate * p.dt / 1000.0
        self.bg_kick = float(bg_kick)
        self.step = 0
        self.eps = eps
        dt = p.dt
        self.em, self.es = np.exp(-dt / p.tau_m), np.exp(-dt / p.tau_syn)
        self.k = p.tau_syn / (p.tau_syn - p.tau_m) * (self.es - self.em)
        _seed(seed)

    def set_rates(self, hz):
        """hz: one rate per stim neuron, or a single number for all."""
        self.stim_p[:] = np.asarray(hz, float) * self.p.dt / 1000.0

    def run(self, ms):
        """Advance by `ms` milliseconds. Returns spikes of watched neurons,
        shape (steps, n_watch)."""
        p = self.p
        n = round(ms / p.dt)
        rec = np.zeros((n, len(self.watch)), np.int64)
        self.n_active = _run(
            n, self.step, self.indptr, self.indices, self.data, p.w_syn,
            self.v, self.g, self.ref, self.ref_steps, self.active, self.n_active,
            self.in_active, self.ring, self.ring_n, self.delay,
            self.stim, self.stim_p, p.w_syn * p.poisson_scale,
            self.em, self.es, self.k, p.v_rest, p.v_reset, p.v_th, self.eps,
            self.counts, self.watch_slot, rec,
            self.graded, self.is_graded, self.beta, self.rmax, p.dt,
            self.a, self.ea, self.ka, self.delta_a,
            self.ring_s, self.xpool, self.last_spk, self.U, self.tau_rec_steps,
            self.bg_idx, self.bg_lambda, self.bg_kick)
        self.step += n
        return rec

    def graded_rate(self):
        """Current spike-equivalent output rate (Hz) of each graded neuron."""
        d = np.maximum(self.v[self.graded] - self.p.v_rest, 0.0)
        return np.minimum(self.beta * d, self.rmax)
