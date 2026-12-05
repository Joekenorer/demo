"""Load the FlyWire whole-brain connectome (as packaged by Shiu et al. 2024,
github.com/philshiu/Drosophila_brain_model, MIT licence) into a sparse matrix.

The data files are NOT in this repository. Point FLYBRAIN_DATA (or the
`data_dir` argument) at a clone of that repository. It holds two versions:
    630: 2023_03_23_completeness_630_final.csv / ..._connectivity_630_final.parquet
         (the version Shiu et al. published with)
    783: Completeness_783.csv / Connectivity_783.parquet
         (the public release that FlyWire's cell-type labels use)

Signs: each row's "Excitatory x Connectivity" is the synapse count, made
negative for inhibitory (GABA/glutamate) presynaptic neurons.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

FILES = {
    630: ("2023_03_23_completeness_630_final.csv",
          "2023_03_23_connectivity_630_final.parquet"),
    783: ("Completeness_783.csv", "Connectivity_783.parquet"),
}


class Connectome:
    def __init__(self, version=783, data_dir=None):
        d = Path(data_dir or os.environ.get("FLYBRAIN_DATA", "data/Drosophila_brain_model"))
        comp_file, conn_file = FILES[version]
        self.version = version
        comp = pd.read_csv(d / comp_file, index_col=0)
        conn = pd.read_parquet(d / conn_file, columns=[
            "Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
        self.flyids = comp.index.to_numpy()
        self.n = len(self.flyids)
        self.index_of = {int(f): i for i, f in enumerate(self.flyids)}
        # rows = presynaptic neuron, so W[spiking_rows].sum(0) is the
        # summed signed synapse count arriving at every neuron.
        self.W = sp.csr_matrix(
            (conn["Excitatory x Connectivity"].to_numpy(np.float32),
             (conn["Presynaptic_Index"].to_numpy(), conn["Postsynaptic_Index"].to_numpy())),
            shape=(self.n, self.n))
        self.W.sum_duplicates()

    def drop_inputs_to(self, idx):
        """Remove every connection onto the neurons in `idx` (in place).

        Used for sensory neurons: in the fly, synapses onto sensory axon
        terminals inside the brain modulate how much they release; they do not
        make the sensory neuron fire. Spikes start at the sense organ. A
        point-neuron model can't express that, and lets the brain drive its
        own sensory neurons into self-sustaining loops, so here sensory
        neurons fire only from external stimulation.
        Returns the number of connections removed."""
        mask = np.zeros(self.n, bool)
        mask[np.asarray(idx, np.int64)] = True
        coo = self.W.tocoo()
        keep = ~mask[coo.col]
        removed = int((~keep).sum())
        self.W = sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])),
                               shape=self.W.shape)
        return removed

    def drop_outputs_from(self, idx):
        """Remove every connection made by the neurons in `idx` (in place).

        Used for neuromodulatory neurons (serotonin, dopamine, octopamine):
        in the fly these mostly act slowly through metabotropic receptors,
        changing how other neurons behave rather than firing them directly.
        The base model counts them as fast excitation. Returns the number of
        connections removed."""
        mask = np.zeros(self.n, bool)
        mask[np.asarray(idx, np.int64)] = True
        coo = self.W.tocoo()
        keep = ~mask[coo.row]
        removed = int((~keep).sum())
        self.W = sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])),
                               shape=self.W.shape)
        return removed

    def saturate(self, cap):
        """Make connection strength level off with synapse count (in place):
        n_eff = cap * (1 - exp(-n / cap)). Nearly linear for small n (most
        connections have a handful of synapses), approaching `cap` for very
        large connections. The base model is strictly linear, so a single
        spike across a connection of a few hundred synapses drives the target
        ~20x past threshold. Sign is preserved."""
        n = np.abs(self.W.data)
        self.W.data = np.sign(self.W.data) * cap * (1.0 - np.exp(-n / cap))

    def clip(self, cap):
        """Limit every connection to `cap` synapses (in place), sign kept.
        Unlike `saturate`, connections at or below `cap` are untouched; only
        the extreme tail changes. In the base model one spike across a
        connection of 450 synapses drives its target 18x past threshold,
        which turns reciprocal pairs into flip-flops. Returns the number of
        connections clipped."""
        n = np.abs(self.W.data)
        k = int((n > cap).sum())
        self.W.data = np.sign(self.W.data) * np.minimum(n, cap)
        return k

    def indices(self, flyids):
        return np.array([self.index_of[int(f)] for f in flyids], dtype=np.int64)
