"""Leaky integrate-and-fire model of the whole fly brain.

Our own NumPy implementation of the model in Shiu et al. 2024, same equations
and constants, written to be readable rather than to wrap Brian2:

    dv/dt = (v_rest - v + g) / tau_m     membrane voltage leaks toward rest
    dg/dt = -g / tau_syn                 synaptic drive decays
    spike when v > v_th; then v = v_reset, g = 0, refractory for t_ref
    each arriving spike (after t_delay) does g += w_syn * signed_synapse_count

Stimulated neurons get Poisson "kicks" straight into v that are big enough
to make each kick a spike (modelling optogenetic activation).

All trials run side by side as columns of one array.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Params:
    dt: float = 0.1          # ms
    t_run: float = 1000.0    # ms
    v_rest: float = -52.0    # mV
    v_reset: float = -52.0
    v_th: float = -45.0
    tau_m: float = 20.0      # ms
    tau_syn: float = 5.0
    t_ref: float = 2.2
    t_delay: float = 1.8
    w_syn: float = 0.275     # mV per synapse
    poisson_rate: float = 150.0   # Hz, for stimulated neurons
    poisson_scale: float = 250.0  # kick = w_syn * scale


def simulate(conn, stim_idx, params=Params(), n_trials=10, seed=0, silence_idx=()):
    """Returns spike counts, shape (n_neurons, n_trials)."""
    p = params
    rng = np.random.default_rng(seed)
    N, T = conn.n, n_trials
    W = conn.W
    if len(silence_idx):
        W = W.tolil()
        for i in silence_idx:   # remove all synapses to and from silenced neurons
            W[i, :] = 0
            W[:, i] = 0
        W = W.tocsr()
        W.eliminate_zeros()

    # exact solution of the linear ODE pair over one step dt
    em, es = np.exp(-p.dt / p.tau_m), np.exp(-p.dt / p.tau_syn)
    k = p.tau_syn / (p.tau_syn - p.tau_m) * (es - em)  # g's contribution to v

    v = np.full((N, T), p.v_rest, np.float64)
    g = np.zeros((N, T))
    ref_left = np.zeros((N, T), np.int32)
    ref_steps = np.full(N, round(p.t_ref / p.dt), np.int32)
    ref_steps[stim_idx] = 0     # stimulated neurons have no refractory period
    delay = round(p.t_delay / p.dt)
    pending = [None] * delay    # ring buffer of (neuron, trial) spikes in transit
    counts = np.zeros((N, T), np.int32)
    kick = p.w_syn * p.poisson_scale
    p_kick = p.poisson_rate * p.dt / 1000.0
    stim_idx = np.asarray(stim_idx)

    for step in range(round(p.t_run / p.dt)):
        # 1. deliver spikes emitted `delay` steps ago
        arriving = pending[step % delay]
        if arriving is not None and len(arriving[0]):
            nrn, trl = arriving
            for t in np.unique(trl):
                src = nrn[trl == t]
                g[:, t] += p.w_syn * np.asarray(W[src].sum(axis=0)).ravel()
        # 2. integrate (frozen while refractory)
        free = ref_left == 0
        v_new = p.v_rest + (v - p.v_rest) * em + g * k
        v = np.where(free, v_new, v)
        g = np.where(free, g * es, g)
        ref_left[~free] -= 1
        # 3. Poisson kicks into stimulated neurons
        if len(stim_idx):
            hits = rng.random((len(stim_idx), T)) < p_kick
            v[stim_idx] += hits * kick
        # 4. threshold, reset
        spk = v > p.v_th
        nrn, trl = np.nonzero(spk)
        v[spk] = p.v_reset
        g[spk] = 0.0
        ref_left[nrn, trl] = ref_steps[nrn]
        counts[nrn, trl] += 1
        pending[step % delay] = (nrn, trl)
    return counts


def rates_hz(counts, params=Params()):
    return counts.mean(axis=1) / (params.t_run / 1000.0)
