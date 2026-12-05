"""Load the FlyWire whole-brain connectome (as packaged by Shiu et al. 2024,
github.com/philshiu/Drosophila_brain_model, MIT licence) into a sparse matrix.

The data files are NOT in this repository. Point FLYBRAIN_DATA (or the
`data_dir` argument) at a folder holding:
    2023_03_23_completeness_630_final.csv
    2023_03_23_connectivity_630_final.parquet

Signs: each row's "Excitatory x Connectivity" is the synapse count, made
negative for inhibitory (GABA/glutamate) presynaptic neurons.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

COMP = "2023_03_23_completeness_630_final.csv"
CONN = "2023_03_23_connectivity_630_final.parquet"


class Connectome:
    def __init__(self, data_dir=None):
        d = Path(data_dir or os.environ.get("FLYBRAIN_DATA", "data"))
        comp = pd.read_csv(d / COMP, index_col=0)
        conn = pd.read_parquet(d / CONN, columns=[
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

    def indices(self, flyids):
        return np.array([self.index_of[int(f)] for f in flyids], dtype=np.int64)
