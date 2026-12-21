"""
Pulse envelopes: square, or flat-top with Gaussian or sin^2 edges.

``PulseShape`` is what experiments take as an option (e.g. the two-photon drives), and the
programs in experiments.py turn it into a qick pulse. The numpy functions below describe the
same envelope for models and plots. No qick import, so this works on a laptop too.

    amplitude
      1 |      ______________________
        |     /                      \\        ramp_us   = length of each edge
        |    /                        \\       flat part = total length - 2 * ramp_us
      0 |___/                          \\___   total     = the pulse length you ask for
            <-ramp->              <-ramp->
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

F_FABRIC_MHZ = 614.4        # generator fabric clock of the RFSoC4x2 (only used for the minimum flat part)
MIN_FLAT_CYCLES = 3         # shortest flat segment qick plays
MIN_FLAT_US = MIN_FLAT_CYCLES / F_FABRIC_MHZ

_trapz = getattr(np, "trapezoid", None) or np.trapz         # np.trapezoid is NumPy >= 2.0


@dataclass
class PulseShape:
    """Envelope of a drive pulse.

    shape    "const" (square) or "flat_top" (shaped edges + flat middle)
    edge     "gauss" or "sin" (sin^2 / raised cosine), for flat_top
    ramp_us  length of each edge
    nsigma   Gaussian edge: ramp_us = nsigma * sigma (3 -> the edge starts at 1.1% of the peak)

    The total pulse length stays what the experiment asks for (edges included), and the flat
    part plays at the same amplitude as a square pulse of the same gain.
    """
    shape: str = "const"
    edge: str = "gauss"
    ramp_us: float = 0.10
    nsigma: float = 3.0

    def __post_init__(self):
        if self.shape not in ("const", "flat_top"):
            raise ValueError("shape must be 'const' or 'flat_top'")
        if self.edge not in ("gauss", "sin"):
            raise ValueError("edge must be 'gauss' or 'sin'")

    @classmethod
    def square(cls) -> "PulseShape":
        return cls("const")

    @classmethod
    def gaussian(cls, ramp_us: float = 0.10, nsigma: float = 3.0) -> "PulseShape":
        return cls("flat_top", "gauss", ramp_us, nsigma)

    @classmethod
    def sine(cls, ramp_us: float = 0.10) -> "PulseShape":
        return cls("flat_top", "sin", ramp_us)

    @property
    def shaped(self) -> bool:
        return self.shape == "flat_top"

    def label(self) -> str:
        return "square" if not self.shaped else f"{self.edge} edges, ramp {self.ramp_us} us"


def edge_shape(x, pulse: PulseShape):
    """Ramp-up shape s(x), x in [0, 1] from the pulse start to the top of the edge."""
    x = np.asarray(x, float)
    if pulse.edge == "gauss":
        return np.exp(-0.5 * (pulse.nsigma * (x - 1)) ** 2)
    return np.sin(0.5 * np.pi * x) ** 2


def pulse_times(total_us, pulse: PulseShape):
    """(actual total, flat part, ramp) in us for a requested pulse length (as the programs play it)."""
    total_us = np.asarray(total_us, float)
    if not pulse.shaped:
        return total_us, total_us, 0.0 * total_us
    r = pulse.ramp_us
    flat = np.maximum(total_us - 2 * r, MIN_FLAT_US)
    return flat + 2 * r, flat, r + 0 * flat


def effective_time(total_us, pulse: PulseShape, power: int = 4):
    """Integral of s(t)^power over the pulse. power=4 for a two-photon rate: g ~ s^2, rate ~ g^2."""
    _, flat, r = pulse_times(total_us, pulse)
    if not pulse.shaped:
        return flat
    x = np.linspace(0, 1, 2001)
    return flat + 2 * r * _trapz(edge_shape(x, pulse) ** power, x)


def envelope(t_us, total_us, pulse: PulseShape):
    """Normalised envelope s(t) of a pulse of requested length total_us, for plotting."""
    T, flat, r = (float(v) for v in pulse_times(total_us, pulse))
    t = np.asarray(t_us, float)
    if not pulse.shaped:
        return ((t >= 0) & (t <= T)).astype(float)
    s = np.zeros_like(t)
    up, top, down = (t >= 0) & (t < r), (t >= r) & (t <= r + flat), (t > r + flat) & (t <= T)
    s[up] = edge_shape(t[up] / r, pulse)
    s[top] = 1.0
    s[down] = edge_shape((T - t[down]) / r, pulse)
    return s


def plot_envelopes(pulses, total_us: float = 1.0):
    """Preview several PulseShapes (dict label -> PulseShape)."""
    import matplotlib.pyplot as plt
    t = np.linspace(-0.05 * total_us, 1.05 * total_us, 2000)
    fig, ax = plt.subplots(figsize=(8, 3))
    for label, p in pulses.items():
        ax.plot(t, envelope(t, total_us, p), lw=1.5, label=f"{label}: {p.label()}")
    ax.set_xlabel("time (us)")
    ax.set_ylabel("envelope")
    ax.set_title(f"Drive envelopes, pulse length {total_us} us")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig
