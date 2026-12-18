"""
Run the whole single-qubit calibration sequence in one go, without prompts.

    time of flight -> resonator spectroscopy -> two-tone -> rough chevron -> length Rabi -> amplitude Rabi -> single shot
    -> T1 -> Ramsey (T2*) -> Ramsey frequency tuning -> Hahn echo -> tomography of +x, +y, +z
    and the magic state (1, 1, 1)/sqrt(3)

Every step measures, analyses, saves its data and figures, and writes its result to the
qubit's latest_calibration.json (and history) automatically. Each step starts from the
calibration the previous steps left in the store.

If the single-shot fidelity is below ``fidelity_threshold``, the steps after it fit the
pseudo-population (IQ normalised between |g> and |e> references) instead of thresholded shots.

A step that fails (error or failed fit) is reported and the sequence continues.
"""
from __future__ import annotations

import traceback
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt

import experiments as ex
from calibration import CalibrationStore, diff

TOMOGRAPHY_STATES = {"+x": (1.0, 0.0, 0.0), "+y": (0.0, 1.0, 0.0), "+z": (0.0, 0.0, 1.0),
                     "magic": ex.MAGIC_STATE}

# step name -> (experiment class, default settings for calibrate_all)
STEPS = {
    "TimeOfFlight": (ex.TimeOfFlight, {}),
    "ResonatorSpectroscopy": (ex.ResonatorSpectroscopy, {}),
    "QubitSpectroscopy": (ex.QubitSpectroscopy, {}),
    "Chevron": (ex.Chevron, dict(span_MHz=3.0, freq_points=21, start_us=0.005, step_us=0.01,
                                 expts=60, reps=200)),
    "LengthRabi": (ex.LengthRabi, {}),
    "AmplitudeRabi": (ex.AmplitudeRabi, {}),
    "SingleShot": (ex.SingleShot, {}),
    "T1": (ex.T1, {}),
    "Ramsey": (ex.Ramsey, {}),
    "RamseyFrequency": (ex.RamseyFrequency, {}),
    "HahnEcho": (ex.HahnEcho, {}),
    "StateTomography": (ex.StateTomography, {}),
}
READOUT_MODE_STEPS = ("T1", "Ramsey", "RamseyFrequency", "HahnEcho", "StateTomography")


def calibrate_all(soc, soccfg, store: CalibrationStore, *, fidelity_threshold: float = 0.90,
                  settings: Optional[Dict[str, Dict[str, Any]]] = None, skip: Sequence[str] = (),
                  history: bool = True, show_plots: bool = True) -> List[Dict[str, Any]]:
    """Run every step, saving all results. Returns one summary row per step.

    settings   per-step experiment settings, e.g. {"Chevron": {"span_MHz": 5}, "T1": {"step_us": 20}};
               they override calibrate_all's defaults (including the fit_on it chooses).
    skip       step names to leave out, e.g. ("TimeOfFlight",)
    """
    settings = settings or {}
    unknown = set(settings) | set(skip)
    unknown -= set(STEPS)
    if unknown:
        raise ValueError(f"unknown step(s) {sorted(unknown)}; steps are {list(STEPS)}")
    rows: List[Dict[str, Any]] = []
    readout_mode = "threshold"

    def run_step(name: str, kwargs: Dict[str, Any], tag: str = ""):
        cls = STEPS[name][0]
        label = name + (f" {tag}" if tag else "")
        print(f"\n===== {label} " + "=" * max(0, 60 - len(label)))
        row: Dict[str, Any] = dict(step=label, status="", result="", data=None)
        rows.append(row)
        try:
            before = store.load()
            exp = cls(before, **kwargs)
            result = exp.run(soc, soccfg, tag=tag)
            row["data"] = result.path
            fit = exp.analyze(result)
            if show_plots:
                plt.show()
            plt.close("all")
            if fit is None:
                row["status"] = "fit failed"
                return None
            exp.update_calibration(store, result, confirm=False, history=history, note="calibrate_all")
            changes = diff(before, store.load())
            row["status"] = "ok"
            row["result"] = ", ".join(f"{k.split('.', 1)[1]} = {new}" for k, (_, new) in changes.items())
            return fit
        except Exception as err:                             # noqa: BLE001 - keep going
            traceback.print_exc()
            plt.close("all")
            row["status"] = f"error: {err!r}"
            return None

    for name, (_, defaults) in STEPS.items():
        if name in skip:
            continue
        kwargs = dict(defaults)
        if name in READOUT_MODE_STEPS:
            kwargs["fit_on"] = readout_mode
        kwargs.update(settings.get(name, {}))

        if name == "StateTomography":
            for state, vector in TOMOGRAPHY_STATES.items():
                fit = run_step(name, {**kwargs, "target_bloch": vector}, tag=state)
                if fit is not None:
                    rows[-1]["result"] = (f"bloch {fit['bloch'].round(3).tolist()}, "
                                          f"fidelity {fit['state_fidelity']:.3f}")
            continue

        fit = run_step(name, kwargs)
        if name == "SingleShot":
            fidelity = fit["fidelity"] if fit is not None else 0.0
            readout_mode = "threshold" if fidelity >= fidelity_threshold else "population"
            print(f"[calibrate_all] single-shot fidelity {fidelity * 100:.1f}% "
                  f"{'>=' if readout_mode == 'threshold' else '<'} {fidelity_threshold * 100:.0f}%: "
                  f"later steps use fit_on={readout_mode!r}")

    print_summary(rows)
    print("\n" + store.load().summary())
    return rows


def print_summary(rows: List[Dict[str, Any]]) -> None:
    print("\n===== calibrate_all summary " + "=" * 40)
    width = max(len(r["step"]) for r in rows) if rows else 10
    for r in rows:
        print(f"{r['step']:<{width}}  {r['status']:<12} {r['result']}")
