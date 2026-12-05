"""FlyWire cell-type labels (Schlegel et al. 2024, github.com/flyconnectome/
flywire_annotations), matched to FlyWire v783 root IDs.

Expects a clone at data/flywire_annotations (or FLYBRAIN_LABELS).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

TSV = "supplemental_files/Supplemental_file1_neuron_annotations.tsv"

# Descending neurons with known walking roles in the literature:
#   MDN   "moonwalker": backward walking (Bidaye et al. 2014)
#   DNp09 "P9": forward walking, with turning when one side is active (Bidaye et al. 2020)
#   DNa01, DNa02: steering, firing more on the side the fly turns toward
#                 (Rayshubskiy et al. 2020; Yang et al. 2023)
MOVEMENT_TYPES = ("MDN", "DNp09", "DNa01", "DNa02")


class Labels:
    def __init__(self, conn, path=None):
        d = Path(path or os.environ.get("FLYBRAIN_LABELS", "data/flywire_annotations"))
        a = pd.read_csv(d / TSV, sep="\t", low_memory=False)
        a = a[a.root_id.isin(conn.index_of)].copy()
        a["idx"] = [conn.index_of[r] for r in a.root_id]
        self.table = a.set_index("idx")

    def select(self, side=None, **cols):
        t = self.table
        for col, val in cols.items():
            vals = val if isinstance(val, (list, tuple, set)) else [val]
            t = t[t[col].isin(vals)]
        if side:
            t = t[t.side == side]
        return np.array(sorted(t.index), np.int64)

    def name(self, idx):
        r = self.table.loc[idx]
        return f"{r.cell_type}_{r.side[0].upper()}" if isinstance(r.cell_type, str) else str(idx)

    def movement_neurons(self):
        """{"MDN_L": [idx, ...], ...} for the walking-related descending types."""
        out = {}
        for t in MOVEMENT_TYPES:
            for side in ("left", "right"):
                out[f"{t}_{side[0].upper()}"] = self.select(side, cell_type=t)
        return out
