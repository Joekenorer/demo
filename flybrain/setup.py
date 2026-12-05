"""Build the brain the way we currently think it should be run.

Fixes over the base Shiu et al. model, each motivated in the README's
"Runaway investigation" section:
  1. sensory neurons fire only from external stimulation
  2. synapse signs from transmitters, known transmitter over prediction;
     modulatory neurons (serotonin, dopamine, octopamine, tyramine) have no
     fast effect
  3. APL (mushroom body brake) is graded, non-spiking, beta = 10 Hz/mV
  4. sensory classes whose two sides differ >1.5x in output synapses
     (under-reconstructed) get the weaker side replaced by mirror copies of
     the stronger side (flybrain/symmetry.py)
  5. every connection between two neurons with a twin across the midline is
     averaged with its mirror image: a 'typical' fly with matching sides
     (average_sides=False to keep the raw wiring)
"""
from .connectome import Connectome
from .labels import Labels
from .symmetry import mirror_sensory as _mirror_sensory, average_sides as _average_sides
from .transmitters import assign_roles, apply_roles

APL_BETA = 10.0


def build(use_known=True, mirror_sensory=True, average_sides=True, verbose=True):
    """Returns (connectome, labels, brain_kwargs). Pass brain_kwargs to Brain."""
    c = Connectome(783)
    lab = Labels(c)
    if mirror_sensory:
        _mirror_sensory(c, lab, verbose=verbose)
    n_s = c.drop_inputs_to(lab.select(super_class=["sensory", "sensory_ascending"]))
    role, source = assign_roles(lab, use_known=use_known)
    ch = apply_roles(c, role)
    if verbose:
        print(f"[setup] {n_s} connections onto sensory neurons removed; "
              f"transmitter roles from {'known+predicted' if use_known else 'predicted only'}: "
              f"{(role == 'exc').sum()} exc, {(role == 'inh').sum()} inh, {(role == 'mod').sum()} mod "
              f"({(source == 'known').sum()} known); {ch['flipped']} connections changed sign, "
              f"{ch['dropped']} modulatory connections dropped")
    if average_sides:
        _average_sides(c, lab, verbose=verbose)
    kw = dict(graded=lab.select(cell_type="APL"), beta=APL_BETA)
    return c, lab, kw


# Background activity ("hum"). A real fly brain is never silent; here neurons
# in these regions get Poisson kicks (HUM_RATE Hz x HUM_KICK mV), so that
# inhibitory input (e.g. light, via histamine) has activity to reduce.
# Restricted to the optic lobes and central complex: everywhere else the
# hum ignites self-sustaining loops (README, "Resting activity").
HUM_RATE, HUM_KICK = 5.0, 5.0
HUM_REGIONS = {
    "vision": dict(super_class=["optic", "visual_projection", "visual_centrifugal"]),
    "central_complex": dict(cell_class="CX"),
}


def hum(lab, regions=("vision", "central_complex"), rate=HUM_RATE, kick=HUM_KICK):
    """Brain keyword arguments for the background hum in the given regions."""
    import numpy as np
    idx = np.unique(np.concatenate([lab.select(**HUM_REGIONS[r]) for r in regions]))
    return dict(bg_idx=idx, bg_rate=rate, bg_kick=kick)
