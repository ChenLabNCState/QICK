"""
Theory for two-photon pumping and dissipation engineering, as a function of the qubit-drive
detuning epsilon. No qick import (works on a laptop on saved data).

Drives: cavity at f_c - delta, qubit at f_q + delta + epsilon (both on at once).

    process   transition                         resonance (s_q, s_c = drive-induced Stark shifts)
    pump      |g,0> -> |e,1> -> (kappa) |e,0>    eps0 = s_q + s_c           (near 0)
    diss      |e,0> -> |g,1> -> (kappa) |g,0>    eps0 = -2 delta + s_q - s_c (near -2 delta)

Effective model near resonance: one transition |a> <-> |b> with coupling g (g ~ Omega_q Omega_c / delta),
the photon in |b> leaks at kappa:  H = -Delta |b><b| + g (|a><b| + |b><a|),  Delta = 2 pi (eps - eps0).

* rate limit (g << kappa):  Gamma(eps) = 4 g^2 kappa / (kappa^2 + 4 Delta^2)   -> Lorentzian, FWHM = kappa/2pi
      pump: P_e(T) = P_ss [1 - exp(-(Gamma + Gamma1) T)],  P_ss = Gamma / (Gamma + Gamma1)
      diss: P_e(T) = P_0 exp(-(Gamma + Gamma1) T)
* full model: 4-level master equation on |g0>, |g1>, |e0>, |e1> (includes the coherent onset ~2/kappa)

Consequences tested by the experiments: the width of a P_e(eps) spectrum depends on the drive length
(Fourier-limited at short T, saturation-broadened at long T) so only the *rate* spectrum has FWHM kappa/2pi;
g ~ qubit gain, Gamma_peak ~ gain^2, eps0 moves ~ gain^2 (Stark shift).

Shaped drives: with a flat-top envelope s(t), g(t) = g s(t)^2; the master equation integrates the edges
step by step and the rate model uses T_eff = integral of s^4 dt.

Units: eps, eps0, g_MHz, kappa_MHz in MHz; times in us; rates (Gamma) in 1/us.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.optimize import curve_fit

from pulses import PulseShape, edge_shape, effective_time, pulse_times

TWO_PI = 2 * np.pi
PARAM_NAMES = ["eps0", "g_MHz", "kappa_MHz", "I_off", "I_scale"]


# ======================================================================================
# Rates and populations
# ======================================================================================
def rate_lorentzian(eps, eps0, g_MHz, kappa_MHz):
    """Weak-coupling limit: Gamma(eps) = 4 g^2 kappa / (kappa^2 + 4 Delta^2), FWHM in eps = kappa/2pi."""
    g, k, D = TWO_PI * g_MHz, TWO_PI * kappa_MHz, TWO_PI * (np.asarray(eps) - eps0)
    return 4 * g ** 2 * k / (k ** 2 + 4 * D ** 2)


def rate(eps, eps0, g_MHz, kappa_MHz):
    """Two-photon transfer rate (1/us): -2 Im of the slow eigenvalue of [[0, g], [g, -Delta - i kappa/2]].
    Equals rate_lorentzian() for g << kappa and stays accurate up to g ~ kappa/4."""
    g, k, D = TWO_PI * g_MHz, TWO_PI * kappa_MHz, TWO_PI * (np.asarray(eps, float) - eps0)
    z = D + 0.5j * k
    root = np.sqrt(z ** 2 + 4 * g ** 2 + 0j)
    lam1, lam2 = 0.5 * (-z + root), 0.5 * (-z - root)
    lam_slow = np.where(lam1.imag > lam2.imag, lam1, lam2)
    return -2 * lam_slow.imag


def pe_analytic(eps, T, eps0, g_MHz, kappa_MHz, Gamma1, process="pump", p0=None,
                pulse: Optional[PulseShape] = None):
    """Excited population after a drive of total length T (rate model)."""
    G = rate(eps, eps0, g_MHz, kappa_MHz)
    Te = effective_time(T, pulse) if pulse is not None else np.asarray(T, float)
    Ttot = pulse_times(T, pulse)[0] if pulse is not None else np.asarray(T, float)   # T1 acts all the time
    decay = np.exp(-G * Te - Gamma1 * Ttot)
    if process == "pump":
        P0 = 0.0 if p0 is None else p0
        Pss = G / (G + Gamma1)
        return Pss + (P0 - Pss) * decay
    return (1.0 if p0 is None else p0) * decay


# ---- 4-level Lindblad model: |g0>, |g1>, |e0>, |e1> ---------------------------------
_G0, _G1, _E0, _E1 = 0, 1, 2, 3
_I4 = np.eye(4)


def _op(i, j):                                    # |i><j|
    m = np.zeros((4, 4))
    m[i, j] = 1
    return m


def _dissipator(Ls):
    D = np.zeros((16, 16), complex)
    for C in Ls:
        CdC = C.conj().T @ C
        D += np.kron(C.conj(), C) - 0.5 * np.kron(_I4, CdC) - 0.5 * np.kron(CdC.T, _I4)
    return D


def _ham_super(H):
    """-i[H, .] as a 16x16 superoperator (column-stacked rho); H may be a stack (..., 4, 4)."""
    Ht = np.swapaxes(H, -1, -2)
    return -1j * (np.einsum("ij,...kl->...ikjl", _I4, H).reshape(H.shape[:-2] + (16, 16))
                  - np.einsum("...ij,kl->...ikjl", Ht, _I4).reshape(H.shape[:-2] + (16, 16)))


def _collapse(kappa, Gamma1, Gamma_phi=0.0, n_th=0.0):
    a = _op(_G0, _G1) + _op(_E0, _E1)
    sm = _op(_G0, _E0) + _op(_G1, _E1)
    sz = _op(_E0, _E0) + _op(_E1, _E1) - _op(_G0, _G0) - _op(_G1, _G1)
    Ls = [np.sqrt(kappa) * a, np.sqrt(Gamma1 * (1 + n_th)) * sm]
    if n_th > 0:
        Ls.append(np.sqrt(Gamma1 * n_th) * sm.T)
    if Gamma_phi > 0:
        Ls.append(np.sqrt(Gamma_phi / 2) * sz)
    return Ls


def pe_lindblad(eps, T, eps0, g_MHz, kappa_MHz, Gamma1, process="pump", p0=None,
                pulse: Optional[PulseShape] = None, Gamma_phi=0.0, n_th=0.0, n_ramp_steps=24):
    """P_e(eps, T) from the 4-level master equation, as an array [n_eps, n_T].
    Includes the coherent onset the rate model misses; shaped edges are integrated step by step."""
    eps = np.atleast_1d(np.asarray(eps, float))
    T = np.atleast_1d(np.asarray(T, float))
    g, k = TWO_PI * g_MHz, TWO_PI * kappa_MHz
    Dsup = _dissipator(_collapse(k, Gamma1, Gamma_phi, n_th))
    if process == "pump":
        a, b = _G0, _E1
        P0 = 0.0 if p0 is None else p0
        rho0 = (1 - P0) * _op(_G0, _G0) + P0 * _op(_E0, _E0)
    else:
        a, b = _E0, _G1
        P0 = 1.0 if p0 is None else p0
        rho0 = P0 * _op(_E0, _E0) + (1 - P0) * _op(_G0, _G0)
    v0 = rho0.reshape(-1, order="F").astype(complex)
    proj = np.zeros(16)
    proj[[_E0 * 5, _E1 * 5]] = 1                   # diagonal of e0, e1 in the column-stacked vector
    Pb, cpl = _op(b, b), _op(a, b) + _op(b, a)
    D = TWO_PI * (eps - eps0)[:, None, None]

    def Lstack(scale):
        return _ham_super(-D * Pb + g * scale * cpl) + Dsup

    lam, V = np.linalg.eig(Lstack(1.0))           # flat part: eigen-decomposition, all T at once
    Vinv = np.linalg.inv(V)
    v = np.broadcast_to(v0, (eps.size, 16)).copy()
    flat = T
    steps = None
    if pulse is not None and pulse.shaped:
        dt = pulse.ramp_us / n_ramp_steps
        xs = (np.arange(n_ramp_steps) + 0.5) / n_ramp_steps
        steps = [expm(Lstack(edge_shape(x, pulse) ** 2) * dt) for x in xs]
        for S in steps:                            # ramp up
            v = np.einsum("nij,nj->ni", S, v)
        flat = np.atleast_1d(pulse_times(T, pulse)[1])
    w = np.einsum("nij,nj->ni", Vinv, v)
    vt = np.einsum("nij,ntj->nti", V, np.exp(lam[:, None, :] * flat[None, :, None]) * w[:, None, :])
    if steps is not None:
        for S in steps[::-1]:                      # ramp down
            vt = np.einsum("nij,ntj->nti", S, vt)
    return np.real(vt @ proj)


# ======================================================================================
# Fitting: signal = I_off + I_scale * P_e(eps, T)
# ======================================================================================
def make_dataset(eps, T, y, process: str) -> Dict[str, Any]:
    """One data set: y[n_eps, n_T] measured at eps (MHz) x T (us)."""
    eps = np.atleast_1d(np.asarray(eps, float))
    T = np.atleast_1d(np.asarray(T, float))
    return dict(eps=eps, T=T, y=np.asarray(y, float).reshape(eps.size, T.size), process=process)


def model_surface(ds, par, Gamma1, pulse=None, method="lindblad", P_init=None):
    if method == "analytic":
        P = pe_analytic(ds["eps"][:, None], ds["T"][None, :], par["eps0"], par["g_MHz"], par["kappa_MHz"],
                        Gamma1, ds["process"], P_init, pulse)
    else:
        P = pe_lindblad(ds["eps"], ds["T"], par["eps0"], par["g_MHz"], par["kappa_MHz"],
                        Gamma1, ds["process"], P_init, pulse)
    return par["I_off"] + par["I_scale"] * P


def guess_p0(datasets, Gamma1, pulse=None) -> Dict[str, float]:
    """Rough starting values (spectrum: line position and width; trace: time scale)."""
    proc = datasets[0]["process"]
    spec = max(datasets, key=lambda d: d["eps"].size)
    e, y = spec["eps"], spec["y"][:, -1]
    edge = max(3, e.size // 10)
    base = np.median(np.r_[y[:edge], y[-edge:]])
    k = int(np.argmax(np.abs(y - base)))
    half = np.abs(y - base) > np.abs(y[k] - base) / 2
    width = max(np.ptp(e[half]) if half.sum() > 1 else 0.5, 2 * np.abs(np.diff(e)).min()) if e.size > 1 else 0.5
    T = spec["T"][-1]
    kappa0 = float(np.clip(width / 2, 0.05, 5.0))
    Gam0 = 3.0 / (effective_time(T, pulse) if pulse is not None else T)     # assume the peak is ~saturated
    g0 = np.sqrt(Gam0 * TWO_PI * kappa0) / 2 / TWO_PI
    if proc == "pump":
        P_wing, P_peak = 0.0, Gam0 / (Gam0 + Gamma1)
    else:
        Ttot = pulse_times(T, pulse)[0] if pulse is not None else T
        P_wing, P_peak = float(np.exp(-Gamma1 * Ttot)), 0.0
    scale = (y[k] - base) / (P_peak - P_wing)
    return dict(eps0=float(e[k]), g_MHz=float(g0), kappa_MHz=kappa0,
                I_off=float(base - scale * P_wing), I_scale=float(scale))


def fit_eps_model(datasets, Gamma1, p0=None, fixed=None, pulse=None, method="lindblad",
                  P_init=None, share_scale=True) -> Dict[str, Any]:
    """Least-squares fit of one or several data sets (shared eps0, g, kappa).
    method "lindblad" (master equation) or "analytic" (rate model, quick).
    share_scale=False gives each data set its own I_off / I_scale."""
    if isinstance(datasets, dict):
        datasets = [datasets]
    p0 = dict(p0 or guess_p0(datasets, Gamma1, pulse))
    fixed = dict(fixed or {})
    names = ["eps0", "g_MHz", "kappa_MHz"]
    if share_scale:
        names += ["I_off", "I_scale"]
    else:
        for i in range(len(datasets)):
            names += [f"I_off_{i}", f"I_scale_{i}"]
            p0.setdefault(f"I_off_{i}", p0.get("I_off", 0.0))
            p0.setdefault(f"I_scale_{i}", p0.get("I_scale", 1.0))
    free = [n for n in names if n not in fixed]
    eps_all = np.concatenate([d["eps"] for d in datasets])
    lo = {"eps0": eps_all.min() - 1, "g_MHz": 1e-5, "kappa_MHz": 1e-3}
    hi = {"eps0": eps_all.max() + 1, "g_MHz": 20.0, "kappa_MHz": 50.0}

    def params_for(i, par):
        q = dict(par)
        if not share_scale:
            q["I_off"], q["I_scale"] = par[f"I_off_{i}"], par[f"I_scale_{i}"]
        return q

    def f(_, *vals):
        par = {**fixed, **dict(zip(free, vals))}
        return np.concatenate([model_surface(d, params_for(i, par), Gamma1, pulse, method, P_init).ravel()
                               for i, d in enumerate(datasets)])

    y_all = np.concatenate([d["y"].ravel() for d in datasets])
    start = [float(np.clip(p0[n], lo.get(n, -np.inf) + 1e-9, hi.get(n, np.inf) - 1e-9)) for n in free]
    popt, pcov = curve_fit(f, None, y_all, p0=start, maxfev=20000,
                           bounds=([lo.get(n, -np.inf) for n in free], [hi.get(n, np.inf) for n in free]))
    perr = np.sqrt(np.abs(np.diag(pcov)))
    vals = {**fixed, **dict(zip(free, popt))}
    errs = {**{n: 0.0 for n in fixed}, **dict(zip(free, perr))}
    vals["Gamma_peak"] = float(rate(vals["eps0"], vals["eps0"], vals["g_MHz"], vals["kappa_MHz"]))
    errs["Gamma_peak"] = float(vals["Gamma_peak"] * np.hypot(2 * errs["g_MHz"] / vals["g_MHz"],
                                                             errs["kappa_MHz"] / vals["kappa_MHz"]))
    resid = y_all - f(None, *popt)
    return {"values": vals, "errors": errs, "free": free, "datasets": datasets, "Gamma1": Gamma1,
            "pulse": pulse, "method": method, "P_init": P_init, "share_scale": share_scale,
            "process": datasets[0]["process"], "rms_resid": float(np.sqrt(np.mean(resid ** 2))),
            "surface": lambda i, d=None: model_surface(d or datasets[i], params_for(i, vals), Gamma1, pulse,
                                                       method, P_init)}


def fit_eps_model_auto(datasets, Gamma1, pulse=None, fixed=None, P_init=None, share_scale=True, p0=None,
                       method="lindblad"):
    """Rate-model fits from several starting kappa values (avoids the g >> kappa branch), then the
    requested model from the best one."""
    if isinstance(datasets, dict):
        datasets = [datasets]
    fixed = dict(fixed or {})
    base = dict(p0 or guess_p0(datasets, Gamma1, pulse))
    best = None
    for fk in ([1.0] if "kappa_MHz" in fixed else [1.0, 0.3, 3.0]):
        start = dict(base)
        if "kappa_MHz" not in fixed:
            start["kappa_MHz"] = base["kappa_MHz"] * fk
            start["g_MHz"] = base["g_MHz"] * np.sqrt(fk)          # keeps the starting peak rate 4g^2/kappa
        try:
            r = fit_eps_model(datasets, Gamma1, p0=start, fixed=fixed, pulse=pulse, method="analytic",
                              P_init=P_init, share_scale=share_scale)
            if method != "analytic":
                r = fit_eps_model(datasets, Gamma1, p0={n: r["values"][n] for n in r["free"]}, fixed=fixed,
                                  pulse=pulse, method=method, P_init=P_init, share_scale=share_scale)
        except Exception:                                          # noqa: BLE001 - try the next start
            continue
        if best is None or r["rms_resid"] < best["rms_resid"]:
            best = r
    if best is None:
        raise RuntimeError("epsilon-model fit did not converge from any starting point")
    return best


def fit_summary(res) -> Dict[str, Any]:
    """Plain dict of a fit result (for printing / saving)."""
    v, e = res["values"], res["errors"]
    out = {k: float(v[k]) for k in v}
    out.update({k + "_err": float(e.get(k, 0.0)) for k in v})
    out.update(process=res["process"], method=res["method"], Gamma1=res["Gamma1"], rms_resid=res["rms_resid"])
    return out


def print_fit(res, title: str = "Epsilon-model fit") -> None:
    v, e = res["values"], res["errors"]
    print("=" * 62)
    print(f"  {title}  ({res['process']}, {res['method']}, {len(res['datasets'])} data set(s))")
    print("=" * 62)
    print(f"  eps0          = {v['eps0']:.4f} +- {e['eps0']:.4f} MHz")
    print(f"  g/2pi         = {v['g_MHz'] * 1e3:.2f} +- {e['g_MHz'] * 1e3:.2f} kHz")
    print(f"  kappa/2pi     = {v['kappa_MHz']:.4f} +- {e['kappa_MHz']:.4f} MHz   (FWHM of the rate Gamma(eps))")
    print(f"  Gamma_peak    = {v['Gamma_peak']:.4f} +- {e['Gamma_peak']:.4f} 1/us   (1/Gamma_peak = {1 / v['Gamma_peak']:.2f} us)")
    print(f"  g/kappa       = {v['g_MHz'] / v['kappa_MHz']:.3f}   (rate model is accurate for g/kappa << 1)")
    if res["share_scale"]:
        print(f"  signal        = {v['I_off']:.4f} + ({v['I_scale']:.4f}) * P_e")
    print(f"  rms residual  = {res['rms_resid']:.4f}")
    loose = [n for n in ("g_MHz", "kappa_MHz") if n in res["free"] and e[n] > 0.5 * abs(v[n])]
    if loose:
        print(f"  ! {', '.join(loose)} not constrained by these data (error > 50%): add drive lengths "
              f"(TwoPhotonMap), or fix the readout scale or kappa.")
    print("=" * 62)


# ======================================================================================
# Rate spectrum: Gamma_eff(eps) from the time trace at each eps
# ======================================================================================
def rate_spectrum(eps, T, P, Gamma1, kappa_MHz, process="pump", pulse=None) -> Dict[str, Any]:
    """Fit P_e(T) at every eps (after the coherent onset ~2/kappa) with a single rate, then fit the
    rates with Gamma(eps) + Gamma1 (Lorentzian, FWHM = kappa/2pi). P is P_e[n_eps, n_T]."""
    eps, T, P = np.asarray(eps, float), np.asarray(T, float), np.asarray(P, float)
    Te = effective_time(T, pulse) if pulse is not None else T
    use = T >= 2 / (TWO_PI * kappa_MHz)
    if use.sum() < 3:
        use = np.ones(T.size, bool)

    if process == "pump":
        def trace(t, A, G):
            return np.clip((G - Gamma1) / G, 0, 1) - A * np.exp(-G * t)
        p0, lo, hi = [0.9, Gamma1 + 0.05], [0, Gamma1 * 1.0001], [2, 20]
    else:
        def trace(t, A, G):
            return A * np.exp(-G * t)
        p0, lo, hi = [1.0, Gamma1 + 0.1], [0, 1e-4], [2, 20]

    G_eff, G_err = np.full(eps.size, np.nan), np.full(eps.size, np.nan)
    for i in range(eps.size):
        try:
            p, c = curve_fit(trace, Te[use], P[i, use], p0=p0, bounds=(lo, hi), maxfev=5000)
            G_eff[i], G_err[i] = p[1], np.sqrt(c[1, 1])
        except Exception:                                            # noqa: BLE001
            pass
    ok = np.isfinite(G_eff) & (G_err < 5 * np.nanmedian(G_err))
    out: Dict[str, Any] = dict(eps=eps, Gamma_eff=G_eff, Gamma_err=G_err, used=ok)
    if ok.sum() >= 4:
        lor = lambda e, e0, gm, k: rate_lorentzian(e, e0, gm, k) + Gamma1
        i0 = int(np.nanargmax(np.where(ok, G_eff, -np.inf)))
        g0 = np.sqrt(max(G_eff[i0] - Gamma1, 1e-4) * TWO_PI * kappa_MHz) / 2 / TWO_PI
        try:
            pL, cL = curve_fit(lor, eps[ok], G_eff[ok], p0=[eps[i0], g0, kappa_MHz], sigma=G_err[ok],
                               bounds=([eps.min(), 1e-5, 1e-3], [eps.max(), 20, 50]), maxfev=10000)
            out.update(lorentzian=pL, lorentzian_err=np.sqrt(np.diag(cL)), kappa_MHz=float(pL[2]),
                       kappa_err_MHz=float(np.sqrt(cL[2, 2])))
        except Exception:                                            # noqa: BLE001
            pass
    return out


# ======================================================================================
# Plots
# ======================================================================================
def plot_fit(res, title: str = "", ylabel: str = "signal"):
    """Data vs model for every data set (spectra vs eps, traces vs T)."""
    n = len(res["datasets"])
    fig, axs = plt.subplots(1, n, figsize=(6.5 * n, 4.4), squeeze=False)
    v = res["values"]
    for i, d in enumerate(res["datasets"]):
        ax = axs[0, i]
        if d["eps"].size >= d["T"].size:
            fine = dict(d, eps=np.linspace(d["eps"].min(), d["eps"].max(), 400))
            M = res["surface"](i, fine)
            for j, T in enumerate(d["T"]):
                c = plt.cm.viridis(j / max(1, d["T"].size - 1))
                ax.plot(d["eps"], d["y"][:, j], "o", ms=3, color=c, label=f"T = {T:g} us")
                ax.plot(fine["eps"], M[:, j], "-", color=c, lw=1.5)
            ax.axvline(v["eps0"], color="k", ls=":", lw=1)
            ax.set_xlabel("epsilon (MHz)")
        else:
            fine = dict(d, T=np.linspace(d["T"].min(), d["T"].max(), 400))
            M = res["surface"](i, fine)
            for j, e in enumerate(d["eps"]):
                ax.plot(d["T"], d["y"][j], "o", ms=3, label=f"eps = {e:g} MHz")
                ax.plot(fine["T"], M[j], "r-", lw=1.5)
            ax.set_xlabel("drive length (us)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle(f"{title}  |  eps0 = {v['eps0']:.3f} MHz, g/2pi = {v['g_MHz'] * 1e3:.1f} kHz, "
                 f"kappa/2pi = {v['kappa_MHz']:.3f} MHz")
    fig.tight_layout()
    return fig


def plot_map(eps, T, data, model, title: str = "", zlabel: str = "signal"):
    """Data / model / residual maps over eps x drive length."""
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.4), sharey=True)
    for ax, Z, ttl in zip(axs, [data, model, data - model], ["data", "model", "residual"]):
        im = ax.pcolormesh(np.arange(len(T)), eps, Z, shading="nearest",
                           cmap="RdBu_r" if ttl == "residual" else "viridis")
        ax.set_xticks(np.arange(len(T)))
        ax.set_xticklabels([f"{t:g}" for t in T], rotation=60, fontsize=8)
        ax.set_xlabel("drive length (us)")
        ax.set_title(ttl)
        fig.colorbar(im, ax=ax, label=zlabel if ttl != "residual" else "")
    axs[0].set_ylabel("epsilon (MHz)")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_rate_spectrum(rs, res, title: str = "Rate spectrum"):
    v = res["values"]
    eps, ok = rs["eps"], rs["used"]
    ef = np.linspace(eps.min(), eps.max(), 400)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.errorbar(eps[ok], rs["Gamma_eff"][ok], rs["Gamma_err"][ok], fmt="o", ms=4, label="Gamma_eff from traces")
    ax.plot(ef, rate(ef, v["eps0"], v["g_MHz"], v["kappa_MHz"]) + res["Gamma1"], "r-", lw=2,
            label="global fit: Gamma(eps) + Gamma1")
    if "lorentzian" in rs:
        ax.plot(ef, rate_lorentzian(ef, *rs["lorentzian"]) + res["Gamma1"], "k--",
                label=f"Lorentzian fit of rates: FWHM = {rs['kappa_MHz']:.3f} +- {rs['kappa_err_MHz']:.3f} MHz")
    ax.set_xlabel("epsilon (MHz)")
    ax.set_ylabel("Gamma_eff (1/us)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_predictions(eps0=-3.0, g_MHz=0.06, kappa_MHz=0.5, T1_us=76.0, pulse: Optional[PulseShape] = None,
                     drive_lengths: Sequence[float] = (0.5, 1, 2, 5, 10, 20, 50)):
    """Model only (no data): rate spectrum, spectra vs drive length (saturation broadening),
    apparent width vs T, and rate model vs master equation on resonance."""
    Gamma1 = 1 / T1_us
    eps = np.linspace(eps0 - 3, eps0 + 3, 301)
    fig, axs = plt.subplots(2, 2, figsize=(14, 8.5))
    axs[0, 0].plot(eps, rate(eps, eps0, g_MHz, kappa_MHz), lw=2, label="exact (slow eigenvalue)")
    axs[0, 0].plot(eps, rate_lorentzian(eps, eps0, g_MHz, kappa_MHz), "--", label="Lorentzian, FWHM = kappa/2pi")
    axs[0, 0].set_xlabel("epsilon (MHz)"); axs[0, 0].set_ylabel("Gamma (1/us)"); axs[0, 0].set_title("Two-photon rate")
    P = pe_lindblad(eps, drive_lengths, eps0, g_MHz, kappa_MHz, Gamma1, "pump", pulse=pulse)
    fwhm = []
    for j, T in enumerate(drive_lengths):
        axs[0, 1].plot(eps, P[:, j], color=plt.cm.viridis(j / (len(drive_lengths) - 1)), label=f"T = {T} us")
        above = eps[P[:, j] > P[:, j].max() / 2]
        fwhm.append(np.ptp(above))
    axs[0, 1].set_xlabel("epsilon (MHz)"); axs[0, 1].set_ylabel("P_e"); axs[0, 1].set_title("Pump spectrum vs drive length")
    axs[1, 0].plot(drive_lengths, fwhm, "o-", label="apparent FWHM of P_e(eps)")
    axs[1, 0].axhline(kappa_MHz, color="r", ls="--", label="kappa/2pi (true rate width)")
    axs[1, 0].set_xscale("log"); axs[1, 0].set_xlabel("drive length (us)"); axs[1, 0].set_ylabel("FWHM (MHz)")
    axs[1, 0].set_title("Saturation broadening")
    Tf = np.linspace(0.05, 10, 300)
    for proc in ("pump", "diss"):
        L = pe_lindblad([eps0], Tf, eps0, g_MHz, kappa_MHz, Gamma1, proc, pulse=pulse)[0]
        A = pe_analytic(eps0, Tf, eps0, g_MHz, kappa_MHz, Gamma1, proc, pulse=pulse)
        axs[1, 1].plot(Tf, L, lw=2, label=f"{proc}: master equation")
        axs[1, 1].plot(Tf, A, "--", label=f"{proc}: rate model")
    axs[1, 1].set_xlabel("drive length (us)"); axs[1, 1].set_ylabel("P_e")
    axs[1, 1].set_title("On resonance: rate model vs master equation")
    for ax in axs.ravel():
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Model: eps0 = {eps0} MHz, g/2pi = {g_MHz * 1e3:.0f} kHz, kappa/2pi = {kappa_MHz} MHz, "
                 f"T1 = {T1_us} us, " + (pulse.label() if pulse else "square"))
    fig.tight_layout()
    return fig
