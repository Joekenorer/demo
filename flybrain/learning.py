"""Reward-gated learning for the creature's plastic layer (OUR addition; the
fly brain underneath is unmodified).

Three-factor rule with an eligibility trace. Each tick, for every pair of an
object-detector group x (LC type, side) and command group c (DNp09_L/R,
DNa02_L/R):
    e[x, c]  <- e[x, c] * exp(-dt / tau_e) + a_x * y_c * dt
where a_x = max(pre rate / 50 Hz - a_thresh, 0) (only strongly driven
groups count, so that credit goes to the feature of the object that is close,
not to every object in view) and y_c = (post rate - baseline_c) / scale_c
(baseline 10 Hz for the steering neuron, whose explore drive is centred there,
so that y is signed: positive when it fires above its resting level).
When a reward r (+ or -) arrives:
    g[x, c]  <- clip(g[x, c] + eta * r * e[x, c], -1, 1)
and all gains forget slowly toward 0 (tau_f), so a training can be reversed.
So a connection that was active together with a command just before a reward
is strengthened, and just before a punishment weakened. A negative gain is an
inhibitory connection onto the command neuron.
"""
import numpy as np

# baseline and scale of the command groups [DNp09_L, DNp09_R, DNa02_L, DNa02_R]
BASE = np.array([0.0, 0.0, 10.0, 10.0])
SCALE = np.array([30.0, 30.0, 10.0, 10.0])


class RewardLearner:
    def __init__(self, n_pre, eta=0.04, tau_e=2.0, tau_f=900.0, gmin=-1.0, a_thresh=1.0):
        self.eta, self.tau_e, self.tau_f, self.gmin, self.a_thresh = eta, tau_e, tau_f, gmin, a_thresh
        self.e = np.zeros((n_pre, len(BASE)))
        self.g = np.zeros((n_pre, len(BASE)))

    def step(self, pre_hz, post_hz, dt):
        a = np.clip(np.asarray(pre_hz) / 50.0 - self.a_thresh, 0, 3)
        y = np.clip((np.asarray(post_hz) - BASE) / SCALE, -2, 2)
        self.e = self.e * np.exp(-dt / self.tau_e) + np.outer(a, y) * dt
        self.g *= np.exp(-dt / self.tau_f)

    def reward(self, r):
        self.g = np.clip(self.g + self.eta * r * self.e, self.gmin, 1.0)
        return self.g
