# QICK single-qubit calibration (RFSoC4x2)

```
experiments.py        QICK programs (AveragerProgram / RAveragerProgram) + Experiment classes
analysis.py           fits and plots (no qick needed: works on a laptop too)
save.py               data saving -> Lab_Data/<YY_MM_DD>/<Experiment>/
calibration.py        typed calibration (Hardware / Readout / Qubit) + latest/history store
calibrations/
    latest_calibration.json     most recent value of every parameter (overwritten by each calibration)
    calibration_history.jsonl   one line per calibration run: what changed, data path, full snapshot
calibration_scripts/  notebooks, run in this order:
    resonator.ipynb  -> qubit_freq.ipynb -> rabi.ipynb -> IQ.ipynb -> T1_T2.ipynb -> tomography.ipynb
```

## Using an experiment

```python
import experiments as ex
from calibration import CalibrationStore

soc, soccfg = ex.connect()
store = CalibrationStore()
cal = store.load()

t1 = ex.T1(cal, step_us=10, expts=50, reps=1000)
t1_result = t1.run(soc, soccfg)                    # 1. measure + save raw data
t1.analyze(t1_result)                              # 2. fit + plot + save fit (re-run freely)
cal = t1.update_calibration(store, t1_result)      # 3. shows old -> new, asks y/N, then writes
```

* `run()` only measures and saves the raw data and parameters.
* `analyze(result, **options)` can be repeated with different fit options without re-measuring,
  e.g. `spec.analyze(result, fit_window_MHz=1.0)` or `arabi.analyze(result, method="peak")`.
  Each analysis overwrites the previous `_fit.json` and figures of that run.
* Every experiment records I and Q. In `analyze()`, `fit_on` picks the quantity to fit and `show`
  the quantities to plot, from `"I"`, `"Q"`, `"magnitude"`, `"phase"`. T1 / Ramsey / echo / CPMG also
  record every single shot and averaged |g>/|e> references, which adds `"threshold"` (P_e from the
  single-shot threshold) and `"population"` (IQ normalised between the references).
* `update_calibration(store, result, history=True)` applies the fit on top of the latest stored
  calibration and asks before writing; nothing is ever saved to the calibration automatically.
* Saved runs can be re-analysed later: `exp.analyze(ex.Result.load("Lab_Data/.../104512_T1_Q1"))`.

Parameters are dataclass fields, not dict keys:

* shared by every experiment (on `Experiment`): `cal`, `reps`, `rounds`
* each experiment declares its own fields (`T1.step_us`, `QubitSpectroscopy.drive_gain`, ...)
* calibrated values come from `cal.readout.*`, `cal.qubit.*`, `cal.hardware.*`

To try a setting without changing the file, measure with a modified copy and skip step 3:
`ex.SingleShot(cal.with_readout(gain=800)).run(soc, soccfg)`.

## Calibration history

```python
store.history()                          # all runs
store.parameter_history("qubit.t1_us")   # [(timestamp, value), ...]
store.last_updated()                     # when each parameter last changed, and by what
store.restore(-2)                        # undo the last calibration
```

## Adding an experiment

1. Write a `*Program(SingleQubitProgram, AveragerProgram or RAveragerProgram)` that takes its
   sweep settings as constructor arguments and uses `setup_readout()`, `setup_qubit()`,
   `play_pi()`, `measure_and_relax()`, ...
2. Write a `@dataclass class MyExperiment(Experiment)` with its own fields and
   `acquire()`; optionally `fit()`, `plot()` and `updated_calibration(fit, cal)`.

Use `RAveragerProgram` when the swept value is a tProc register (qubit frequency, gain, wait
time, phase). Use `AveragerProgram` in a Python loop for readout frequency or pulse length
(these are fixed when the program is compiled).
