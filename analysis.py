"""
Fitting and plotting for the calibration experiments.

Pure numpy / scipy / matplotlib (no qick), so data saved on the board can be re-analysed
on a laptop with ``save.load_run``.

Every ``fit_*`` function returns a plain dict of results (and raises on failure) and takes
an optional ``p0`` dict that overrides the automatic initial guess of any parameter by name,
e.g. ``fit_lorentzian(f, y, p0={"f0": 4476.9})``. Every ``plot_*`` function returns a Figure.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


# ======================================================================================
# IQ helpers
# ======================================================================================
def rotate_iq(I, Q, angle: float):
    """Rotate IQ data with qick's convention (the one used by acquire(angle=...)):
    I' = I cos(a) + Q sin(a),  Q' = -I sin(a) + Q cos(a)."""
    I, Q = np.asarray(I, float), np.asarray(Q, float)
    c, s = np.cos(angle), np.sin(angle)
    return I * c + Q * s, -I * s + Q * c


def project_iq(I, Q, angle: Optional[float] = None) -> np.ndarray:
    """One real signal from IQ data.

    angle given -> rotated I (use the single-shot calibrated angle: excited reads higher).
    angle None  -> projection on the direction of largest variance (PCA), which picks up
                   the qubit response without any calibration. The sign is arbitrary.
    """
    I, Q = np.asarray(I, float), np.asarray(Q, float)
    if angle is not None:
        return rotate_iq(I, Q, angle)[0]
    pts = np.stack([I.ravel() - I.mean(), Q.ravel() - Q.mean()])
    if pts.shape[1] < 2 or not np.any(pts):
        return I.copy()
    _, vecs = np.linalg.eigh(np.cov(pts))
    v = vecs[:, -1]                                   # principal axis
    return (I * v[0] + Q * v[1]).reshape(I.shape)


# --------------------------------------------------------------------------------------
# What to fit / plot: every experiment records I and Q; these turn them into one trace.
# --------------------------------------------------------------------------------------
IQ_QUANTITIES = ("I", "Q", "magnitude", "phase")
QUANTITY_LABELS = {
    "I": "I (a.u.)",
    "Q": "Q (a.u.)",
    "magnitude": "|I + iQ| (a.u.)",
    "phase": "Phase (deg)",
    "population": "P_e (normalised to g/e refs)",
    "threshold": "P_e (single-shot threshold)",
}


def iq_quantity(I, Q, name: str) -> np.ndarray:
    """'I', 'Q', 'magnitude' or 'phase' (degrees, unwrapped along the last axis)."""
    I, Q = np.asarray(I, float), np.asarray(Q, float)
    if name == "I":
        return I
    if name == "Q":
        return Q
    if name == "magnitude":
        return np.hypot(I, Q)
    if name == "phase":
        return np.degrees(np.unwrap(np.arctan2(Q, I), axis=-1))
    raise ValueError(f"unknown quantity {name!r}: choose from {IQ_QUANTITIES}")


def normalized_population(I, Q, ref_g, ref_e) -> np.ndarray:
    """Pseudo-population from averaged IQ: position along the line from the |g> reference
    (0) to the |e> reference (1). Works even when single-shot blobs overlap, because the
    averaged signal is linear in the excited-state population."""
    z = np.asarray(I, float) + 1j * np.asarray(Q, float)
    g, e = complex(*ref_g), complex(*ref_e)
    d = e - g
    return np.real((z - g) * np.conj(d)) / abs(d) ** 2


def plot_quantities(x, panels, overlays: Optional[Mapping[str, Dict]] = None, xlabel: str = "",
                    title: str = "", span: Optional[Tuple[float, float]] = None):
    """One stacked panel per (name, y, ylabel) in ``panels``.

    overlays: {panel name: dict(x=..., y=..., label=..., vlines=[...])} - fit curve and/or
              marker lines drawn on that panel (x/y may be None for markers only).
    span:     (lo, hi) x-range used for the fit, shaded on every panel.
    """
    overlays = overlays or {}
    n = len(panels)
    fig, axs = plt.subplots(n, 1, figsize=(10, 1.2 + 2.6 * n), sharex=True, squeeze=False)
    for ax, (name, y, label) in zip(axs[:, 0], panels):
        ax.plot(x, y, "o-", ms=3, lw=0.8, label="Data")
        if span is not None:
            ax.axvspan(*span, color="tab:orange", alpha=0.12, label="fit range")
        ov = overlays.get(name)
        if ov:
            if ov.get("x") is not None:
                ax.plot(ov["x"], ov["y"], "r-", lw=1.5, label=ov.get("label", "Fit"))
            for k, v in enumerate(ov.get("vlines", ())):
                ax.axvline(v, ls="--", c="k", lw=0.8,
                           label=ov.get("label") if ov.get("x") is None and k == 0 else None)
        if ov or span is not None:
            ax.legend(fontsize=9)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.4)
    axs[-1, 0].set_xlabel(xlabel)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def _with_p0(names: Sequence[str], p0: Sequence[float], overrides: Optional[Mapping[str, float]],
             lo: Optional[Sequence[float]] = None, hi: Optional[Sequence[float]] = None):
    """Replace automatic initial guesses by the user's (by parameter name), kept inside bounds."""
    p0 = [float(v) for v in p0]
    if overrides:
        unknown = set(overrides) - set(names)
        if unknown:
            raise ValueError(f"unknown p0 parameter(s) {sorted(unknown)}; this model's parameters are {list(names)}")
        p0 = [float(overrides.get(n, v)) for n, v in zip(names, p0)]
    if lo is not None:
        p0 = [min(max(v, l + 1e-12 * max(1.0, abs(l))), h - 1e-12 * max(1.0, abs(h)))
              if np.isfinite(l) or np.isfinite(h) else v for v, l, h in zip(p0, lo, hi)]
    return p0


def magnitude_db(I, Q) -> np.ndarray:
    return 20 * np.log10(np.abs(np.asarray(I) + 1j * np.asarray(Q)))


def phase_deg(I, Q) -> np.ndarray:
    return np.angle(np.asarray(I) + 1j * np.asarray(Q), deg=True)


def _fft_freq_guess(t, y) -> float:
    """Dominant oscillation frequency (zero-padded FFT), in 1/units of t."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    dt = t[1] - t[0]
    n_pad = 8 * len(y)
    fr = np.fft.rfftfreq(n_pad, dt)
    spec = np.abs(np.fft.rfft(y - y.mean(), n_pad))
    return fr[1:][np.argmax(spec[1:])]


def _errors(pcov) -> np.ndarray:
    return np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else np.full(len(pcov), np.nan)


# ======================================================================================
# Resonator
# ======================================================================================
def lorentzian_power_dip(f, f0, kappa, A, offset):
    """|S21|^2 notch: offset - A / (1 + ((f-f0)/(kappa/2))^2)."""
    return offset - A / (1 + ((f - f0) / (kappa / 2.0)) ** 2)


RESONATOR_PARAMS = ("f0", "kappa", "A", "offset")


def fit_resonator_dip(freqs, magnitude, window_MHz: float = 3.0, p0: Optional[Mapping] = None) -> Dict:
    """Fit |S21|^2 = magnitude^2 within window_MHz around the minimum (or around p0["f0"]).
    Returns f0, kappa (MHz) and Q_L. Parameters: f0, kappa, A, offset."""
    f = np.asarray(freqs, float)
    power = np.asarray(magnitude, float) ** 2
    f0_guess = (p0 or {}).get("f0", f[np.argmin(power)])
    mask = np.abs(f - f0_guess) <= window_MHz / 2
    f_fit, p_fit = f[mask], power[mask]
    if len(f_fit) < 5:
        raise RuntimeError("fewer than 5 points inside the fit window")
    offset0 = p_fit.max()
    kappa0 = max(5 * (f[1] - f[0]), (f_fit[-1] - f_fit[0]) / 10)
    lo, hi = [f_fit[0], 1e-4, 0, 0], [f_fit[-1], np.inf, np.inf, np.inf]
    guess = _with_p0(RESONATOR_PARAMS, [f0_guess, kappa0, offset0 - p_fit.min(), offset0], p0, lo, hi)
    popt, pcov = curve_fit(lorentzian_power_dip, f_fit, p_fit, p0=guess, bounds=(lo, hi))
    err = _errors(pcov)
    f0, kappa = popt[0], popt[1]
    q_l = f0 / kappa
    q_l_err = q_l * np.hypot(err[0] / f0, err[1] / kappa)
    return dict(f0_MHz=f0, f0_err_MHz=err[0], kappa_MHz=kappa, kappa_err_MHz=err[1],
                Q_L=q_l, Q_L_err=q_l_err, popt=popt, fit_range_MHz=[f_fit[0], f_fit[-1]])


def analyze_punchout(freqs, gains, I_map, Q_map, edge_points: int = 20) -> Dict:
    """Dip frequency vs readout gain, with the drive strength divided out."""
    mag = magnitude_db(I_map, Q_map)
    gains = np.asarray(gains, float)
    norm = mag - 20 * np.log10(gains)[:, None]
    dip = np.asarray(freqs)[np.argmin(mag, axis=1)]
    edge = norm[:, :edge_points].mean(axis=1)
    return dict(dip_MHz=dip, norm_db=norm, edge_change_db=edge - edge[0],
                low_power_f_MHz=dip[0], high_power_f_MHz=dip[-1],
                dispersive_shift_MHz=dip[0] - dip[-1])


def plot_punchout(freqs, gains, fit: Dict):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    pcm = axs[0].pcolormesh(freqs, gains, fit["norm_db"], shading="nearest", cmap="viridis")
    axs[0].plot(fit["dip_MHz"], gains, "r.", label="dip")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("Readout frequency (MHz)")
    axs[0].set_ylabel("Readout gain")
    axs[0].set_title("Punch-out (drive divided out)")
    fig.colorbar(pcm, ax=axs[0], label="dB")
    axs[0].legend()
    axs[1].semilogx(gains, fit["dip_MHz"], "o-")
    axs[1].set_xlabel("Readout gain")
    axs[1].set_ylabel("Dip frequency (MHz)")
    axs[1].set_title("Dip position")
    axs[2].semilogx(gains, fit["edge_change_db"], "o-")
    axs[2].set_xlabel("Readout gain")
    axs[2].set_ylabel("Change in level (dB)")
    axs[2].set_title("Amplifier check (should stay flat)")
    for ax in axs[1:]:
        ax.grid(True, which="both", alpha=0.4)
    fig.tight_layout()
    return fig


# ======================================================================================
# Qubit spectroscopy
# ======================================================================================
def lorentzian(f, f0, fwhm, A, offset):
    return offset + A / (1 + ((f - f0) / (fwhm / 2)) ** 2)


LORENTZIAN_PARAMS = ("f0", "fwhm", "A", "offset", "slope")


def lorentzian_sloped(f, f0, fwhm, A, offset, slope):
    return lorentzian(f, f0, fwhm, A, offset) + slope * (f - f0)


def fit_lorentzian(freqs, y, p0: Optional[Mapping] = None, sloped: bool = False) -> Dict:
    """Peak or dip (the sign of A is free). Parameters: f0, fwhm, A, offset (+ slope if sloped=True,
    a linear background)."""
    f, y = np.asarray(freqs, float), np.asarray(y, float)
    edge = max(3, len(y) // 20)
    slope0 = (y[-edge:].mean() - y[:edge].mean()) / (f[-1] - f[0]) if sloped else 0.0
    flat = y - slope0 * (f - f.mean())
    base = np.median(flat)
    k = int(np.argmax(np.abs(flat - base)))
    guess = [f[k], max(3 * abs(f[1] - f[0]), (f[-1] - f[0]) / 20), flat[k] - base, base + slope0 * (f[k] - f.mean())]
    lo, hi = [f.min(), 0, -np.inf, -np.inf], [f.max(), f.max() - f.min(), np.inf, np.inf]
    model, names = lorentzian, LORENTZIAN_PARAMS[:4]
    if sloped:
        guess, lo, hi, model, names = guess + [slope0], lo + [-np.inf], hi + [np.inf], lorentzian_sloped, LORENTZIAN_PARAMS
    if p0 and "slope" in p0 and not sloped:
        raise ValueError("p0['slope'] needs sloped=True")
    popt, pcov = curve_fit(model, f, y, p0=_with_p0(names, guess, p0, lo, hi), maxfev=20000, bounds=(lo, hi))
    err = _errors(pcov)
    return dict(f0_MHz=popt[0], f0_err_MHz=err[0], fwhm_MHz=popt[1], fwhm_err_MHz=err[1], amplitude=popt[2],
                popt=popt)


def lorentzian_curve(f, fit: Dict):
    p = fit["popt"]
    return lorentzian_sloped(f, *p) if len(p) == 5 else lorentzian(f, *p)


# ======================================================================================
# Rabi
# ======================================================================================
def damped_cosine(t, A, f, phi, tau, C):
    return A * np.exp(-t / tau) * np.cos(2 * np.pi * f * t + phi) + C


RABI_PARAMS = ("A", "f", "phi", "tau", "C")


def fit_rabi(t_us, y, p0: Optional[Mapping] = None) -> Dict:
    """Length Rabi: damped cosine. f in MHz (t in us). The pi time is half a period.
    Parameters: A, f (MHz), phi, tau (us), C."""
    t, y = np.asarray(t_us, float), np.asarray(y, float)
    span = t[-1] - t[0]
    f0 = _fft_freq_guess(t, y)
    lo = [0, 0, -2 * np.pi, span / 50, -np.inf]
    hi = [np.inf, 0.5 / (t[1] - t[0]), 2 * np.pi, np.inf, np.inf]
    best = None
    for phi0 in (0, np.pi):
        guess = _with_p0(RABI_PARAMS, [np.ptp(y) / 2, f0, phi0, 2 * span, y.mean()], p0, lo, hi)
        try:
            p, c = curve_fit(damped_cosine, t, y, p0=guess, maxfev=20000, bounds=(lo, hi))
        except (RuntimeError, ValueError):
            continue
        res = np.sum((y - damped_cosine(t, *p)) ** 2)
        if best is None or res < best[2]:
            best = (p, c, res)
    if best is None:
        raise RuntimeError("Rabi fit did not converge")
    p, c, _ = best
    err = _errors(c)
    t_pi = 1 / (2 * p[1])
    return dict(rabi_freq_MHz=p[1], rabi_freq_err_MHz=err[1], pi_length_us=t_pi,
                pi_length_err_us=t_pi * err[1] / p[1], pi2_length_us=t_pi / 2,
                decay_us=p[3], amplitude=p[0], popt=p)


def rabi_nonlinear(g, A, a, b, C):
    """Power Rabi with a quadratic correction to the rotation angle (b = 0 is a linear drive)."""
    return C + A * np.cos(a * g + b * g ** 2)


def _gain_for_angle(theta, a, b):
    r = np.roots([b, a, -theta]) if abs(b) > 1e-15 else np.array([theta / a])
    r = r[np.isreal(r)].real
    r = r[r > 0]
    if not len(r):
        raise RuntimeError("no positive gain for this rotation angle")
    return r.min()


POWER_RABI_PARAMS = ("A", "a", "b", "C")


def fit_power_rabi(gains, y, method: str = "cosine", p0: Optional[Mapping] = None) -> Dict:
    """pi and pi/2 gains from an amplitude Rabi.

    method='cosine': fit C + A cos(a g + b g^2) (allows a slightly nonlinear drive).
                     Parameters: A, a (rad per gain unit), b, C.
    method='peak'  : parabola around the first extremum = pi; pi/2 where the signal crosses
                     halfway between the ground level and the pi level (no model).
    """
    g, y = np.asarray(gains, float), np.asarray(y, float)
    if method == "cosine":
        f0 = _fft_freq_guess(g, y)                      # cycles per gain unit
        guess = _with_p0(POWER_RABI_PARAMS, [y[0] - y.mean(), 2 * np.pi * f0, 0.0, y.mean()], p0)
        popt, pcov = curve_fit(rabi_nonlinear, g, y, p0=guess, maxfev=20000)
        g_pi = _gain_for_angle(np.pi, popt[1], popt[2])
        g_pi2 = _gain_for_angle(np.pi / 2, popt[1], popt[2])
        return dict(pi_gain=g_pi, pi2_gain=g_pi2, method=method, popt=popt)
    if method == "peak":
        dev = np.abs(y - y[:3].mean())
        k = int(np.argmax(dev[: max(4, int(0.75 * len(y)))]))   # first big extremum
        win = slice(max(k - 4, 0), min(k + 5, len(y)))
        c2, c1, c0 = np.polyfit(g[win], y[win], 2)
        g_pi = -c1 / (2 * c2)
        y_top, y_bot = np.polyval([c2, c1, c0], g_pi), y[:3].mean()
        y_mid = (y_top + y_bot) / 2
        rise = (y[: k + 1] - y_mid) * np.sign(y_top - y_bot)
        j = int(np.where(rise >= 0)[0][0])
        g_pi2 = np.interp(0, [rise[j - 1], rise[j]], [g[j - 1], g[j]]) if j > 0 else g[0]
        return dict(pi_gain=g_pi, pi2_gain=g_pi2, method=method, parabola=[c2, c1, c0],
                    window=[g[win][0], g[win][-1]], y_mid=y_mid)
    raise ValueError(f"unknown method {method!r}")


def fit_pulse_train(gains, y, n_pulses: int, theta0: float, center: float) -> Dict:
    """n repeated pulses of nominal angle theta0: y = C + A cos(n theta0 g / g0). Returns g0."""
    g, y = np.asarray(gains, float), np.asarray(y, float)
    model = lambda g, A, g0, C: C + A * np.cos(n_pulses * theta0 * g / g0)
    mid = len(y) // 2
    popt, pcov = curve_fit(model, g, y, p0=[y.mean() - y[mid], center, y.mean()],
                           bounds=([-np.inf, g[0], -np.inf], [np.inf, g[-1], np.inf]))
    return dict(gain=popt[1], gain_err=_errors(pcov)[1], popt=popt, n=n_pulses, theta0=theta0)


def combine_weighted(values, errors) -> float:
    v, e = np.asarray(values, float), np.asarray(errors, float)
    ok = np.isfinite(e) & (e > 0)
    if not ok.any():
        return float(np.mean(v))
    w = 1 / e[ok] ** 2
    return float(np.sum(w * v[ok]) / w.sum())


# ======================================================================================
# Chevron
# ======================================================================================
def fit_chevron(freqs, t_us, signal_map, min_contrast: float = 0.3) -> Dict:
    """Rabi frequency per drive-frequency row, then f_R = sqrt(f_R0^2 + (k (f - f0))^2)."""
    freqs, t = np.asarray(freqs, float), np.asarray(t_us, float)
    dt, span = t[1] - t[0], t[-1] - t[0]
    lo = [0, 0, -2 * np.pi, 0, -np.inf]
    hi = [np.inf, 0.5 / dt, 2 * np.pi, 20 / span, np.inf]
    rabi_model = lambda t, A, f, phi, gamma, C: A * np.exp(-gamma * t) * np.cos(2 * np.pi * f * t + phi) + C
    f_rabi, amp = [], []
    for row in np.asarray(signal_map, float):
        y = row - row.mean()
        p0 = [np.ptp(row) / 2, _fft_freq_guess(t, row), 0.0 if y[0] > 0 else np.pi, 1 / span, row.mean()]
        try:
            p, _ = curve_fit(rabi_model, t, row, p0=p0, bounds=(lo, hi), maxfev=20000)
            f_rabi.append(p[1]); amp.append(p[0])
        except (RuntimeError, ValueError):
            f_rabi.append(np.nan); amp.append(np.nan)
    f_rabi, amp = np.array(f_rabi), np.array(amp)

    hyperbola = lambda f, f0, fR0, k: np.sqrt(fR0 ** 2 + (k * (f - f0)) ** 2)
    ok = (np.isfinite(f_rabi) & (amp > min_contrast * np.nanmax(amp))
          & (f_rabi < 3 * np.nanmedian(f_rabi)))
    i0 = np.argmin(f_rabi[ok])
    p, c = curve_fit(hyperbola, freqs[ok], f_rabi[ok], p0=[freqs[ok][i0], f_rabi[ok][i0], 1.0],
                     loss="soft_l1", bounds=([freqs.min(), 0, 0], [freqs.max(), np.inf, 10]))
    err = _errors(c)
    return dict(f0_MHz=p[0], f0_err_MHz=err[0], rabi_on_resonance_MHz=p[1], slope=p[2],
                rabi_freq_MHz=f_rabi, rabi_amplitude=amp, used=ok, popt=p)


def plot_chevron(freqs, t_us, signal_map, fit: Optional[Dict] = None, title: str = "",
                 zlabel: str = "Signal (a.u.)"):
    fig, axs = plt.subplots(1, 2 if fit else 1, figsize=(16 if fit else 10, 6), squeeze=False)
    axs = axs[0]
    pcm = axs[0].pcolormesh(np.asarray(t_us) * 1e3, freqs, signal_map, shading="nearest", cmap="viridis")
    fig.colorbar(pcm, ax=axs[0], label=zlabel)
    axs[0].set_xlabel("Pulse length (ns)")
    axs[0].set_ylabel("Drive frequency (MHz)")
    axs[0].set_title(title or "Rabi chevron")
    if fit:
        hyperbola = lambda f, f0, fR0, k: np.sqrt(fR0 ** 2 + (k * (f - f0)) ** 2)
        ok = fit["used"]
        ff = np.linspace(min(freqs), max(freqs), 500)
        axs[1].plot(np.asarray(freqs)[~ok], fit["rabi_freq_MHz"][~ok], "o", ms=3, color="0.7", label="excluded")
        axs[1].plot(np.asarray(freqs)[ok], fit["rabi_freq_MHz"][ok], "o", ms=3, label="fit")
        axs[1].plot(ff, hyperbola(ff, *fit["popt"]), "r-")
        axs[1].axvline(fit["f0_MHz"], ls="--", c="r", lw=0.8)
        axs[1].set_ylim(0, 1.2 * np.nanmax(fit["rabi_freq_MHz"][ok]))
        axs[1].set_xlabel("Drive frequency (MHz)")
        axs[1].set_ylabel("Rabi frequency (MHz)")
        axs[1].set_title(f"f_ge = {fit['f0_MHz']:.4f} MHz")
        axs[1].legend()
        axs[1].grid(alpha=0.4)
    fig.tight_layout()
    return fig


# ======================================================================================
# Single shot
# ======================================================================================
def single_shot(Ig, Qg, Ie, Qe, bins: int = 100) -> Dict:
    """Readout discrimination from shots prepared in |g> and |e>.

    angle (qick convention) rotates the g->e axis onto +I, so the excited state reads higher.
    The threshold maximises the separation of the two cumulative histograms.
    """
    Ig, Qg, Ie, Qe = (np.asarray(a, float) for a in (Ig, Qg, Ie, Qe))
    xg, yg, xe, ye = np.median(Ig), np.median(Qg), np.median(Ie), np.median(Qe)
    angle = float(np.arctan2(ye - yg, xe - xg))
    ig_r, qg_r = rotate_iq(Ig, Qg, angle)
    ie_r, qe_r = rotate_iq(Ie, Qe, angle)

    lo, hi = min(ig_r.min(), ie_r.min()), max(ig_r.max(), ie_r.max())
    ng, edges = np.histogram(ig_r, bins=bins, range=(lo, hi))
    ne, _ = np.histogram(ie_r, bins=bins, range=(lo, hi))
    contrast = np.abs(np.cumsum(ng) - np.cumsum(ne)) / (0.5 * ng.sum() + 0.5 * ne.sum())
    k = int(np.argmax(contrast))
    threshold = float(edges[k + 1])
    p_e_g = float(np.mean(ig_r > threshold))
    p_g_e = float(np.mean(ie_r <= threshold))
    return dict(angle_rad=angle, threshold=threshold, fidelity=float(contrast[k]),
                p_e_given_g=p_e_g, p_g_given_e=p_g_e,
                g_center=[xg, yg], e_center=[xe, ye],
                rotated=dict(Ig=ig_r, Qg=qg_r, Ie=ie_r, Qe=qe_r), bins=bins)


def plot_single_shot(Ig, Qg, Ie, Qe, fit: Dict, title: str = ""):
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    axs[0].scatter(Ig, Qg, s=2, c="b", label="g", alpha=0.5)
    axs[0].scatter(Ie, Qe, s=2, c="r", label="e", alpha=0.5)
    axs[0].scatter(*fit["g_center"], c="k", marker="o")
    axs[0].scatter(*fit["e_center"], c="k", marker="o")
    axs[0].set_title("Raw")
    r = fit["rotated"]
    axs[1].scatter(r["Ig"], r["Qg"], s=2, c="b", label="g", alpha=0.5)
    axs[1].scatter(r["Ie"], r["Qe"], s=2, c="r", label="e", alpha=0.5)
    axs[1].axvline(fit["threshold"], c="k", ls="--", lw=0.8)
    axs[1].set_title(f"Rotated by {np.degrees(fit['angle_rad']):.1f} deg")
    for ax in axs[:2]:
        ax.set_xlabel("I (a.u.)")
        ax.set_ylabel("Q (a.u.)")
        ax.axis("equal")
        ax.legend(loc="upper right", markerscale=5)
    lo = min(r["Ig"].min(), r["Ie"].min())
    hi = max(r["Ig"].max(), r["Ie"].max())
    axs[2].hist(r["Ig"], bins=fit["bins"], range=(lo, hi), color="b", alpha=0.5, label="g")
    axs[2].hist(r["Ie"], bins=fit["bins"], range=(lo, hi), color="r", alpha=0.5, label="e")
    axs[2].axvline(fit["threshold"], c="k", ls="--", lw=0.8)
    axs[2].set_xlabel("Rotated I (a.u.)")
    axs[2].set_title(f"Fidelity = {fit['fidelity'] * 100:.2f}%")
    axs[2].legend()
    fig.suptitle(title or "Single shot readout")
    fig.tight_layout()
    return fig


def excited_population(I, Q, angle: float, threshold: float) -> np.ndarray:
    """Per-shot excited-state decisions (1 = e)."""
    return (rotate_iq(I, Q, angle)[0] > threshold).astype(float)


def mitigate_population(p_meas, p_e_given_g: Optional[float], p_g_given_e: Optional[float]):
    """Undo readout assignment errors: p_meas = p_e_g (1 - p) + (1 - p_g_e) p."""
    if p_e_given_g is None or p_g_given_e is None:
        return p_meas
    return (np.asarray(p_meas) - p_e_given_g) / (1 - p_e_given_g - p_g_given_e)


# ======================================================================================
# Coherence
# ======================================================================================
def exp_decay(t, A, T, C):
    return A * np.exp(-t / T) + C


EXP_DECAY_PARAMS = ("A", "T", "C")


def fit_exp_decay(t_us, y, p0: Optional[Mapping] = None) -> Dict:
    """A exp(-t/T) + C. Parameters: A, T (us), C."""
    t, y = np.asarray(t_us, float), np.asarray(y, float)
    tail = max(3, len(y) // 10)
    C0 = y[-tail:].mean()
    lo, hi = [-np.inf, 1e-3, -np.inf], [np.inf, 100 * t[-1], np.inf]
    guess = _with_p0(EXP_DECAY_PARAMS, [y[0] - C0, (t[-1] - t[0]) / 3, C0], p0, lo, hi)
    popt, pcov = curve_fit(exp_decay, t, y, p0=guess, maxfev=20000, bounds=(lo, hi))
    err = _errors(pcov)
    return dict(T_us=popt[1], T_err_us=err[1], amplitude=popt[0], offset=popt[2], popt=popt)


def decaying_cosine(t, A, T2, f, phi, C, n=1.0):
    """A exp(-(t/T2)^n) cos(2 pi f t + phi) + C; n=1 exponential, n=2 Gaussian envelope."""
    return A * np.exp(-(t / T2) ** n) * np.cos(2 * np.pi * f * t + phi) + C


DECAYING_COSINE_PARAMS = ("A", "T2", "f", "phi", "C", "n")


def fit_decaying_cosine(t_us, y, f_guess_MHz: Optional[float] = None, stretch: bool = False,
                        p0: Optional[Mapping] = None) -> Dict:
    """Ramsey / echo / CPMG fringes. Tries several starting phases and keeps the best fit.
    stretch=True also fits the envelope exponent n (between 0.8 and 3).
    Parameters: A, T2 (us), f (MHz), phi, C, n (only with stretch=True)."""
    t, y = np.asarray(t_us, float), np.asarray(y, float)
    dt = t[1] - t[0]
    f0 = _fft_freq_guess(t, y)
    if f_guess_MHz and abs(f0 - f_guess_MHz) > 0.5 * f_guess_MHz:   # FFT confused -> trust the setting
        f0 = f_guess_MHz
    A0, C0, T0 = np.ptp(y) / 2, y.mean(), (t[-1] - t[0]) / 3
    lo = [0, dt, 0, -2 * np.pi, -np.inf]
    hi = [np.inf, 50 * t[-1], 0.5 / dt, 2 * np.pi, np.inf]
    if stretch:
        model, lo, hi, extra = decaying_cosine, lo + [0.8], hi + [3.0], [1.5]
    else:
        model = lambda t, A, T2, f, phi, C: decaying_cosine(t, A, T2, f, phi, C, 1.0)
        extra = []
    best = None
    names = DECAYING_COSINE_PARAMS[:len(lo)]
    if p0 and "n" in p0 and not stretch:
        raise ValueError("p0['n'] needs stretch=True")
    for phi0 in (0, np.pi / 2, np.pi, -np.pi / 2):
        guess = _with_p0(names, [A0, T0, f0, phi0, C0] + extra, p0, lo, hi)
        try:
            p, c = curve_fit(model, t, y, p0=guess, bounds=(lo, hi), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        res = np.sum((y - model(t, *p)) ** 2)
        if best is None or res < best[2]:
            best = (p, c, res)
    if best is None:
        raise RuntimeError("decaying-cosine fit did not converge")
    p, c, _ = best
    err = _errors(c)
    return dict(T2_us=p[1], T2_err_us=err[1], fringe_MHz=p[2], fringe_err_MHz=err[2],
                amplitude=p[0], n=(p[5] if stretch else 1.0), popt=p)


def decaying_cosine_curve(t, fit: Dict):
    p = fit["popt"]
    return decaying_cosine(t, p[0], p[1], p[2], p[3], p[4], n=p[5] if len(p) == 6 else 1.0)


def fit_t2_vs_n(n_pulses, t2_us, t2_err_us) -> Dict:
    """T2 = T2_1 * N^gamma; noise exponent alpha = gamma / (1 - gamma) for S(f) ~ 1/f^alpha."""
    N, T, E = (np.asarray(a, float) for a in (n_pulses, t2_us, t2_err_us))
    power = lambda N, T1, g: T1 * N ** g
    (pT, pg), cov = curve_fit(power, N, T, p0=[T[0], 0.5], sigma=E, absolute_sigma=True)
    alpha = pg / (1 - pg) if pg < 1 else np.inf
    return dict(T2_single_us=pT, gamma=pg, gamma_err=np.sqrt(cov[1, 1]), alpha=alpha)


# ======================================================================================
# Time of flight
# ======================================================================================
def find_arrival(t_us, I, Q, edge_fraction: float = 0.5, baseline_fraction: float = 0.1) -> Dict:
    """When the readout pulse reaches the ADC: first sample whose magnitude rises above
    baseline + edge_fraction * (plateau - baseline). The baseline is the median of the first
    baseline_fraction of the trace; the plateau the 95th percentile."""
    t = np.asarray(t_us, float)
    mag = np.hypot(np.asarray(I, float), np.asarray(Q, float))
    n0 = max(3, int(baseline_fraction * len(mag)))
    base, top = np.median(mag[:n0]), np.percentile(mag, 95)
    if top - base <= 5 * np.std(mag[:n0]):
        raise RuntimeError("no clear pulse in the trace (raise the gain or the number of rounds)")
    level = base + edge_fraction * (top - base)
    k = int(np.argmax(mag > level))
    return dict(arrival_us=float(t[k]), baseline=float(base), plateau=float(top), level=float(level))


def plot_time_of_flight(t_us, I, Q, fit: Optional[Dict], title: str = "Time of flight"):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(t_us, I, lw=0.8, label="I")
    ax.plot(t_us, Q, lw=0.8, label="Q")
    ax.plot(t_us, np.hypot(I, Q), "k", lw=1.0, label="|IQ|")
    if fit:
        ax.axhline(fit["level"], c="gray", ls=":", lw=0.8)
        ax.axvline(fit["arrival_us"], c="r", ls="--", label=f"arrival {fit['arrival_us']:.3f} us")
    ax.set_xlabel("Time after ADC trigger (us)")
    ax.set_ylabel("ADC (a.u.)")
    ax.set_title(title)
    ax.grid(alpha=0.4)
    ax.legend()
    fig.tight_layout()
    return fig


# ======================================================================================
# Readout optimisation
# ======================================================================================
def plot_fidelity_map(gains, lengths_us, fidelity, best: Optional[Tuple[float, float]] = None,
                      title: str = "Readout fidelity"):
    fig, ax = plt.subplots(figsize=(9, 6))
    pcm = ax.pcolormesh(lengths_us, gains, np.asarray(fidelity) * 100, shading="nearest", cmap="viridis")
    fig.colorbar(pcm, ax=ax, label="Fidelity (%)")
    if best is not None:
        ax.plot(best[1], best[0], "r*", ms=16, label=f"best: gain {best[0]:.0f}, {best[1]:.2f} us")
        ax.legend()
    ax.set_xlabel("Readout length (us)")
    ax.set_ylabel("Readout gain")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ======================================================================================
# Bloch sphere
# ======================================================================================
def bloch_from_rotation(angle_deg: float, phase_deg: float) -> np.ndarray:
    """Bloch vector after rotating |0> by angle_deg about the equatorial axis at phase_deg
    (phase 0 = X, 90 = Y): (sin(phi) sin(theta), -cos(phi) sin(theta), cos(theta))."""
    th, ph = np.radians(angle_deg), np.radians(phase_deg)
    return np.array([np.sin(ph) * np.sin(th), -np.cos(ph) * np.sin(th), np.cos(th)])


def rotation_for_bloch(vector) -> Tuple[float, float]:
    """(angle_deg, phase_deg) of the single rotation that takes |0> to the Bloch vector."""
    x, y, z = np.asarray(vector, float) / np.linalg.norm(vector)
    angle = np.degrees(np.arccos(np.clip(z, -1, 1)))
    phase = np.degrees(np.arctan2(x, -y)) if np.hypot(x, y) > 1e-9 else 0.0
    return float(angle), float(phase % 360)


def plot_bloch(vectors: Mapping[str, Sequence[float]], expected: Optional[Sequence[float]] = None,
               title: str = "State tomography"):
    """3-D Bloch sphere with each measured vector, and a bar chart of the components."""
    fig = plt.figure(figsize=(13, 5.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="0.85", lw=0.5)
    for a, lbl in zip(np.eye(3), ("x", "y", "z")):
        ax.plot(*np.stack([-a, a]).T, color="0.5", lw=0.8)
        ax.text(*(1.15 * a), lbl)
    ax.text(0, 0, -1.3, "|1>")
    ax.text(0, 0, 1.2, "|0>")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for (name, r), c in zip(vectors.items(), colors):
        ax.quiver(0, 0, 0, *r, color=c, lw=2.5, arrow_length_ratio=0.12, label=name)
    if expected is not None:
        ax.quiver(0, 0, 0, *expected, color="k", lw=1.5, ls="--", arrow_length_ratio=0.1, label="target")
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.legend(loc="upper left", fontsize=9)

    ax2 = fig.add_subplot(1, 2, 2)
    series = dict(vectors)
    if expected is not None:
        series = {"target": expected, **series}
    width = 0.8 / len(series)
    for i, (name, r) in enumerate(series.items()):
        ax2.bar(np.arange(3) + (i - (len(series) - 1) / 2) * width, r, width,
                color="k" if name == "target" else colors[(i - (expected is not None)) % len(colors)],
                alpha=0.35 if name == "target" else 0.9, label=name)
    ax2.set_xticks(range(3), ["<x>", "<y>", "<z>"])
    ax2.set_ylim(-1.05, 1.05)
    ax2.axhline(0, c="k", lw=0.8)
    ax2.grid(axis="y", alpha=0.4)
    ax2.legend(fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
