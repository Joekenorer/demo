"""A retina for the whole-brain model: turns an image into photoreceptor drive.

Photoreceptors R1-6 (about 4,000 per eye) have a 3D position in FlyWire; they
form a flat, contiguous sheet (the lamina), so their (x, y) position is a map
of the visual field. R7 and R8 (about 650 per eye) have scattered positions
that do not form a usable lattice, so they get each eye's average brightness
instead of a per-point image.

Mapping (ASSUMPTIONS, not verified against ground truth; they decide which way
the fly turns, not whether signals reach its walking neurons):
  - the right eye is mirrored (x -> -x) so both eyes share one frame
  - u = centred x scaled by its 5-95 percentile half-range -> [-1, 1],
    taken as front (u > 0) to back (u < 0)
  - v = centred y likewise, taken as dorsal (v < 0, small y) to ventral
  - azimuth theta (0 = ahead, positive = right): left eye -(75 - 70u),
    right eye +(75 - 70u): each eye spans 140 degrees, centred 75 off ahead,
    overlapping 10 degrees in front
  - elevation phi = -70 v degrees

Brightness f in [0, 1] -> Poisson rate  dark + (bright - dark) * f  Hz.
Photoreceptors release histamine (inhibitory), so light inhibits their
targets and darkness releases them; with a bright background, a dark moving
object is the signal.
"""
import numpy as np


class Eye:
    def __init__(self, lab, bright=60.0, dark=5.0):
        t = lab.table
        self.bright, self.dark = bright, dark
        sens = t[(t.super_class == "sensory") & (t.cell_class == "visual")
                 & ~t.cell_sub_class.isin(["ocellar", "DRA"])]
        parts, theta, phi, self.eye_of = [], [], [], []
        for side, sgn in (("left", -1.0), ("right", 1.0)):
            g = sens[(sens.side == side) & (sens.cell_type == "R1-6")]
            x = g.pos_x.to_numpy(float) * (-1.0 if side == "right" else 1.0)
            y = g.pos_y.to_numpy(float)
            u = (x - np.median(x)) / np.ptp(np.percentile(x, [5, 95])) * 2
            v = (y - np.median(y)) / np.ptp(np.percentile(y, [5, 95])) * 2
            parts.append(g.index.to_numpy())
            theta.append(sgn * (75.0 - 70.0 * u))
            phi.append(-70.0 * v)
            self.eye_of.append(np.full(len(g), side == "right"))
        self.r16 = np.concatenate(parts)
        self.theta = np.concatenate(theta)
        self.phi = np.concatenate(phi)
        self.eye_of = np.concatenate(self.eye_of)
        rest = sens[~sens.cell_type.eq("R1-6")]
        self.r78 = rest.index.to_numpy()
        self.r78_right = (rest.side == "right").to_numpy()
        self.neurons = np.concatenate([self.r16, self.r78])

    def rates(self, f):
        """f(theta_deg, phi_deg) -> brightness in [0, 1] (vectorised).
        Returns one rate per neuron in `self.neurons`."""
        b = np.clip(f(self.theta, self.phi), 0.0, 1.0)
        mean = [b[~self.eye_of].mean(), b[self.eye_of].mean()]
        b78 = np.where(self.r78_right, mean[1], mean[0])
        return self.dark + (self.bright - self.dark) * np.concatenate([b, b78])


def uniform(level=1.0):
    return lambda th, ph: np.full_like(th, level, dtype=float)


def dark_disk(theta0, phi0, radius, background=1.0, inside=0.0):
    """A dark disk of angular radius `radius` degrees on a bright background."""
    def f(th, ph):
        # angular distance on the sphere
        a, b = np.radians(th), np.radians(ph)
        a0, b0 = np.radians(theta0), np.radians(phi0)
        cosd = np.sin(b) * np.sin(b0) + np.cos(b) * np.cos(b0) * np.cos(a - a0)
        d = np.degrees(np.arccos(np.clip(cosd, -1, 1)))
        return np.where(d < radius, inside, background)
    return f
