# QICK single-qubit calibration (RFSoC4x2)

```
experiments.py        QICK programs (AveragerProgram / RAveragerProgram) + Experiment classes
analysis.py           fits and plots (no qick needed: works on a laptop too)
save.py               data saving -> Lab_Data/<qubit>/<YY_MM_DD>/<Experiment>/
calibration.py        typed calibration (Hardware / Readout / Qubit) + latest/history store
calibrate_all.py      the whole calibration sequence in one call, no prompts
pulses.py             PulseShape: square or flat-top with Gaussian / sin^2 edges (+ envelope math)
dissipation_model.py  theory of two-photon pumping / dissipation (rate model, 4-level master equation, fits)
calibrations/<qubit>/
    latest_calibration.json     most recent value of every parameter
    calibration_history.jsonl   one line per saved calibration: what changed, data path, full snapshot
calibration_scripts/  notebooks, run in this order:
    resonator.ipynb  -> qubit_freq.ipynb -> rabi.ipynb -> IQ.ipynb -> T1_T2.ipynb -> tomography.ipynb
    calibrate_all.ipynb   everything at once
experiment_scripts/   experiments that are not calibrations:
    dissipation.ipynb     two-photon pumping and dissipator, theory fits
```

## Using an experiment

```python
import experiments as ex
from calibration import CalibrationStore

soc, soccfg = ex.connect()
store = CalibrationStore("Q1")                     # one calibration per qubit: "Q1", "Q2", ...
cal = store.load()

t1 = ex.T1(cal, step_us=10, expts=50, reps=1000)
t1_result = t1.run(soc, soccfg)                    # 1. measure + save raw data
t1.analyze(t1_result, fit_on="threshold")          # 2. fit + plot + save fit (re-run freely)
cal = t1.update_calibration(store, t1_result)      # 3. shows old -> new, asks, then writes
```

* `run()` only measures and saves the raw data and parameters.
* `analyze(result, **options)` can be repeated with different options without re-measuring.
  Each analysis overwrites the previous `_fit.json` and figures of that run.
* `update_calibration(store, result, history=True)` applies the fit on top of the latest stored
  calibration and asks before writing. With several fits it asks which one to save (`use="Q"`
  picks one directly).
* Saved runs can be re-analysed later: `exp.analyze(ex.Result.load("Lab_Data/Q1/.../104512_T1_Q1"))`.
* To change a setting for one experiment only, pass a modified copy: `ex.T1(cal.with_readout(gain=800))`.

### Analysis options (1-D sweeps)

| option | meaning |
|---|---|
| `fit_on="I"` / `fit_on=["I", "Q"]` | quantity to fit, or a list to fit each: `"I"`, `"Q"`, `"magnitude"`, `"phase"` |
| `show=[...]` | extra quantities to plot |
| `method="fit"` | fit the model; `p0={"f0": 4476.9}` overrides initial guesses by parameter name |
| `method="min"` / `"max"` | no fit: x of the minimum / maximum (spectroscopy, Rabi) |
| `method="manual", value=...` | no fit: your value, then update as usual |
| `fit_range=(lo, hi)` | only these x values (in the plot's x units, e.g. ns for length Rabi) |

T1 / Ramsey / Ramsey frequency / echo / CPMG also record every single shot and averaged |g>/|e>
references, which adds `fit_on="threshold"` (P_e from the single-shot threshold) and
`fit_on="population"` (IQ normalised between the references, for poor single-shot fidelity).
Tomography uses the same two.

### Experiments

| notebook | experiments | calibrates |
|---|---|---|
| resonator | `TimeOfFlight`, `ResonatorSpectroscopy`, `Punchout` | ADC trigger offset, `f_res` |
| qubit_freq | `QubitSpectroscopy`, `Chevron` | `f_ge` |
| rabi | `LengthRabi`, `AmplitudeRabi`, `PulseTrainCalibration` | pi / pi-2 pulses |
| IQ | `SingleShot`, `ReadoutGainLength`, `ReadoutFrequency` | angle, threshold, readout gain / length / frequency |
| T1_T2 | `T1`, `Ramsey`, `RamseyFrequency`, `HahnEcho`, `CPMG` | T1, T2*, `f_ge` (signed), T2 echo |
| tomography | `StateTomography` (`target_bloch=...`, `ex.MAGIC_STATE`) | - |

### Everything at once

```python
from calibrate_all import calibrate_all
calibrate_all(soc, soccfg, CalibrationStore("Q1"), fidelity_threshold=0.90,
              settings={"Chevron": dict(span_MHz=5)}, skip=())
```

Runs time of flight -> resonator -> two-tone -> rough chevron -> length Rabi -> amplitude Rabi -> single shot ->
T1 -> Ramsey -> Ramsey frequency -> Hahn echo -> tomography (+x, +y, +z, magic state), saving every
fit without asking. Below the fidelity threshold the later steps use `fit_on="population"`.

## Dissipation engineering (`experiment_scripts/dissipation.ipynb`)

| experiment | what |
|---|---|
| `TwoPhotonSpectroscopy` | P_e vs epsilon (swept in the tProc) at a fixed drive length -> eps0 |
| `TwoPhotonTimeDomain` | P_e vs drive length at a fixed epsilon -> Gamma_eff, Gamma_drive |
| `TwoPhotonMap` | epsilon x drive length, global master-equation fit (eps0, g, kappa) + rate spectrum |
| `TwoPhotonGainSweep` | spectra vs qubit-drive gain -> Stark shift ~ gain^2, g ~ gain |

All take `process="pump"` (|g,0> -> |e,0>) or `"diss"` (|e,0> -> |g,0>), the drive settings
(`delta_MHz`, `cav_gain`, `qubit_gain`, `f_cav_MHz`, `f_qubit_MHz`, ...) and `drive_pulse`, e.g.
`PulseShape.gaussian(ramp_us=0.1)` (default) or `PulseShape.square()`. Like T1 / Ramsey they record every
shot and |g>/|e> references, so `fit_on` can be `"threshold"`, `"population"` or raw I/Q.
`TimeOfFlight(pulse=...)` takes the same pulse option. None of them change the calibration.

## Calibration history

```python
store.history()                          # all saved calibrations
store.parameter_history("qubit.t1_us")   # [(timestamp, value), ...]
store.last_updated()                     # when each parameter last changed, and by what
store.restore(-2)                        # undo the last calibration
CalibrationStore.qubits()                # qubits with a calibration
```

Calibration files from before per-qubit folders (directly in `calibrations/`) are moved to
`calibrations/Q1/` the first time `CalibrationStore("Q1")` is created.

## Adding an experiment

1. Write a `*Program(SingleQubitProgram, AveragerProgram or RAveragerProgram)` that takes its
   sweep settings as constructor arguments and uses `setup_readout()`, `setup_qubit()`,
   `play_pi()`, `measure_and_relax()`, ...
2. Write a `@dataclass` experiment. For a 1-D sweep subclass `_Sweep1D` and implement `acquire()`,
   `fit_model()`, `model()` (and optionally `from_value()`, `describe()`, `markers()`) to get all the
   analysis options; otherwise subclass `Experiment` and implement `acquire()`, `fit()`, `plot()`.
   `updated_calibration(fit, cal)` says what a fit changes.

Use `RAveragerProgram` when the swept value is a tProc register (qubit frequency, gain, wait
time, phase). Use `AveragerProgram` in a Python loop for readout frequency or pulse length
(these are fixed when the program is compiled).
