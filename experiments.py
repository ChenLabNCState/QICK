"""
QICK programs and experiments for single-qubit calibration on the RFSoC4x2.

Two layers
----------
* **Programs** (``*Program``) subclass qick's ``AveragerProgram`` / ``RAveragerProgram`` and
  contain only the tProc pulse sequence. They take explicit, typed arguments and read the
  calibration from the experiment that built them: ``self.exp.cal.readout.f_res``, never
  ``cfg["f_res"]``. The only dict left is the one qick itself requires
  (``reps``, and ``start``/``step``/``expts`` for sweeps), built in one place.

* **Experiments** (dataclasses, subclasses of ``Experiment``) hold the parameters of one
  measurement. Settings shared by every experiment live on the base class (``cal``,
  ``reps``, ``rounds``); each subclass declares the extra fields it needs. Three separate steps:
      result = exp.run(soc, soccfg)                 measure + save the raw data
      exp.analyze(result, **fit_options)            fit + plot + save the fit (repeatable)
      cal = exp.update_calibration(store, result)   show the changes, ask y/N, write the file

Which averager?
---------------
RAveragerProgram (sweep in the tProc, one program load) when the swept quantity is a
register value that nothing else depends on at compile time:
    qubit drive frequency, qubit gain, wait times (+ the virtual-Z phase that goes with them).
AveragerProgram (+ a Python loop where needed) otherwise:
    * readout frequency: the ADC down-conversion frequency is fixed when the program is loaded
    * pulse length: sync_all() needs every pulse length at compile time, so a length
      register sweep would let the readout overlap a longer qubit pulse
    * no sweep at all (single shot, tomography).
"""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, replace
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from qick import AveragerProgram, RAveragerProgram
from tqdm.auto import tqdm

import analysis as an
from calibration import Calibration, CalibrationStore, diff
from save import load_run, save_analysis, save_data

MAX_GAIN = 32766        # full scale of the DAC gain register


def connect(**kwargs) -> Tuple[Any, Any]:
    """Open the board. Returns (soc, soccfg); on the board they are the same object."""
    from qick import QickSoc          # imported here: needs pynq, only available on the board
    soc = QickSoc(**kwargs)
    print(soc)
    return soc, soc


# ======================================================================================
# Program building blocks
# ======================================================================================
class SingleQubitProgram:
    """Mixin with the pieces every single-qubit program uses.

    Put it before the qick base class: ``class P(SingleQubitProgram, AveragerProgram)``.
    qick builds the program inside ``__init__``, so the experiment is stored first.
    """

    # tProc registers free for sweep variables (same choice as the qick demos)
    R_A, R_B, R_C = 3, 4, 5

    def __init__(self, soccfg, exp: "Experiment", sweep: Optional[Dict[str, float]] = None):
        self.exp = exp
        cfg: Dict[str, Any] = {"reps": int(exp.reps)}
        if exp.rounds > 1:
            cfg["rounds"] = int(exp.rounds)
        if sweep:
            cfg.update(sweep)          # start / step / expts for RAveragerProgram
        super().__init__(soccfg, cfg)

    # -- shortcuts -------------------------------------------------------------------------
    @property
    def hw(self):
        return self.exp.cal.hardware

    @property
    def readout_cal(self):
        return self.exp.cal.readout

    @property
    def qubit_cal(self):
        return self.exp.cal.qubit

    def nqz(self, gen_ch: int, freq_MHz: float) -> int:
        """Nyquist zone for a generator: 1 below fs/2, else 2."""
        return 1 if freq_MHz < self.soccfg["gens"][gen_ch]["fs"] / 2 else 2

    def qubit_cycles(self, us: float) -> int:
        return self.us2cycles(us, gen_ch=self.hw.qubit_ch)

    # -- setup (call from initialize) ------------------------------------------------------
    def setup_readout(self, freq_MHz: Optional[float] = None, gain: Optional[int] = None,
                      pulse_us: Optional[float] = None, window_us: Optional[float] = None):
        """Declare the readout DAC + ADC and load the readout pulse. Defaults: calibration."""
        hw, ro = self.hw, self.readout_cal
        freq = ro.f_res if freq_MHz is None else freq_MHz
        gain = ro.gain if gain is None else gain
        pulse_us = ro.length_us if pulse_us is None else pulse_us
        window_us = pulse_us if window_us is None else window_us
        self.declare_gen(ch=hw.res_ch, nqz=self.nqz(hw.res_ch, freq))
        self.declare_readout(ch=hw.ro_ch, length=self.us2cycles(window_us, ro_ch=hw.ro_ch),
                             freq=freq, gen_ch=hw.res_ch)
        self.set_pulse_registers(ch=hw.res_ch, style="const",
                                 freq=self.freq2reg(freq, gen_ch=hw.res_ch, ro_ch=hw.ro_ch),
                                 phase=self.deg2reg(ro.phase_deg % 360, gen_ch=hw.res_ch),
                                 gain=int(gain), length=self.us2cycles(pulse_us, gen_ch=hw.res_ch))

    def setup_qubit(self, f_ge: Optional[float] = None):
        """Declare the qubit DAC and remember the drive frequency register."""
        f = self.qubit_cal.f_ge if f_ge is None else f_ge
        self.declare_gen(ch=self.hw.qubit_ch, nqz=self.nqz(self.hw.qubit_ch, f))
        self.f_ge_reg = self.freq2reg(f, gen_ch=self.hw.qubit_ch)
        self.q_rp = self.ch_page(self.hw.qubit_ch)          # register page of the qubit channel

    # -- pulses (call from body) -----------------------------------------------------------
    def set_qubit_pulse(self, gain: int, length_cycles: int, phase_deg: float = 0.0):
        self.set_pulse_registers(ch=self.hw.qubit_ch, style="const", freq=self.f_ge_reg,
                                 phase=self.deg2reg(phase_deg % 360, gen_ch=self.hw.qubit_ch),
                                 gain=int(gain), length=int(length_cycles))

    def play_pi(self, phase_deg: float = 0.0):
        q = self.qubit_cal
        self.set_qubit_pulse(q.pi_gain, self.qubit_cycles(q.pi_length_us), phase_deg)
        self.pulse(ch=self.hw.qubit_ch)

    def play_pi2(self, phase_deg: float = 0.0):
        q = self.qubit_cal
        self.set_qubit_pulse(q.pi2_gain, self.qubit_cycles(q.pi2_length_us), phase_deg)
        self.pulse(ch=self.hw.qubit_ch)

    def project_x(self, phase_deg: float = 90.0):
        """pi/2 about Y (phase 90 deg): maps <sigma_x> onto <sigma_z>."""
        self.play_pi2(phase_deg)

    def project_y(self, phase_deg: float = 0.0):
        """pi/2 about X (phase 0 deg): maps <sigma_y> onto <sigma_z>."""
        self.play_pi2(phase_deg)

    def measure_and_relax(self, relax_us: Optional[float] = None,
                          adc_trig_offset_us: Optional[float] = None, gap_us: float = 0.05):
        """Wait for all pulses to end (+gap), read out, then wait relax_us before the next shot."""
        relax = self.qubit_cal.relax_delay_us if relax_us is None else relax_us
        offset = self.readout_cal.adc_trig_offset_us if adc_trig_offset_us is None else adc_trig_offset_us
        self.sync_all(self.us2cycles(gap_us))
        self.measure(pulse_ch=self.hw.res_ch, adcs=[self.hw.ro_ch],
                     adc_trig_offset=self.us2cycles(offset), wait=True,
                     syncdelay=self.us2cycles(relax))


# ======================================================================================
# Programs
# ======================================================================================
class ResonatorProgram(SingleQubitProgram, AveragerProgram):
    """Readout tone only, at one frequency and gain (software frequency loop)."""

    def __init__(self, soccfg, exp, freq_MHz: float, gain: int, pulse_us: float,
                 adc_trig_offset_us: float, relax_us: float):
        self.freq_MHz, self.gain = freq_MHz, gain
        self.pulse_us, self.adc_offset_us, self.relax_us = pulse_us, adc_trig_offset_us, relax_us
        super().__init__(soccfg, exp)

    def initialize(self):
        self.setup_readout(self.freq_MHz, self.gain, self.pulse_us,
                           window_us=self.pulse_us - self.adc_offset_us)
        self.synci(200)

    def body(self):
        self.measure_and_relax(relax_us=self.relax_us, adc_trig_offset_us=self.adc_offset_us)


class QubitSpectroscopyProgram(SingleQubitProgram, RAveragerProgram):
    """Saturation pulse on the qubit, then readout. Drive frequency swept in the tProc."""

    def __init__(self, soccfg, exp, start_MHz: float, step_MHz: float, expts: int,
                 drive_gain: int, drive_length_us: float, relax_us: float):
        self.start_MHz, self.step_MHz, self.expts = start_MHz, step_MHz, expts
        self.drive_gain, self.drive_length_us, self.relax_us = drive_gain, drive_length_us, relax_us
        super().__init__(soccfg, exp, sweep=dict(start=start_MHz, step=step_MHz, expts=expts))

    def initialize(self):
        ch = self.hw.qubit_ch
        self.setup_readout()
        self.setup_qubit(f_ge=self.start_MHz)
        self.r_freq = self.sreg(ch, "freq")
        self.step_reg = self.freq2reg(self.step_MHz, gen_ch=ch)
        self.set_qubit_pulse(self.drive_gain, self.qubit_cycles(self.drive_length_us))
        # frequencies actually played (the register step is rounded to the DDS resolution)
        self.freqs_MHz = self.reg2freq(self.f_ge_reg + self.step_reg * np.arange(self.expts), gen_ch=ch)
        self.synci(200)

    def body(self):
        self.pulse(ch=self.hw.qubit_ch)
        self.measure_and_relax(relax_us=self.relax_us)

    def update(self):
        self.mathi(self.q_rp, self.r_freq, self.r_freq, "+", self.step_reg)


class LengthRabiProgram(SingleQubitProgram, AveragerProgram):
    """One qubit pulse of fixed length (software loop over lengths)."""

    def __init__(self, soccfg, exp, length_cycles: int, gain: int, f_ge: Optional[float] = None):
        self.length_cycles, self.gain, self.f_ge = length_cycles, gain, f_ge
        super().__init__(soccfg, exp)

    def initialize(self):
        self.setup_readout()
        self.setup_qubit(self.f_ge)
        self.set_qubit_pulse(self.gain, self.length_cycles)
        self.synci(200)

    def body(self):
        self.pulse(ch=self.hw.qubit_ch)
        self.measure_and_relax()


class GainSweepProgram(SingleQubitProgram, RAveragerProgram):
    """n identical qubit pulses back to back; gain swept in the tProc.
    n_pulses=1 is an amplitude Rabi, n>1 is the pulse-train (error amplification) calibration."""

    def __init__(self, soccfg, exp, start_gain: int, step_gain: int, expts: int,
                 length_cycles: int, n_pulses: int = 1):
        stop = start_gain + step_gain * (expts - 1)
        if start_gain < 0 or stop > MAX_GAIN:
            raise ValueError(f"gain sweep {start_gain}..{stop} outside 0..{MAX_GAIN}")
        self.start_gain, self.step_gain, self.expts = int(start_gain), int(step_gain), int(expts)
        self.length_cycles, self.n_pulses = int(length_cycles), int(n_pulses)
        super().__init__(soccfg, exp, sweep=dict(start=start_gain, step=step_gain, expts=expts))

    def initialize(self):
        self.setup_readout()
        self.setup_qubit()
        self.r_gain = self.sreg(self.hw.qubit_ch, "gain")
        self.set_qubit_pulse(self.start_gain, self.length_cycles)
        self.gains = self.start_gain + self.step_gain * np.arange(self.expts)
        self.synci(200)

    def body(self):
        for _ in range(self.n_pulses):
            self.pulse(ch=self.hw.qubit_ch)
            self.sync_all()
        self.measure_and_relax()

    def update(self):
        self.mathi(self.q_rp, self.r_gain, self.r_gain, "+", self.step_gain)


class StateProgram(SingleQubitProgram, AveragerProgram):
    """Prepare |g> (nothing) or |e> (pi pulse) and read out. Used for single-shot shots."""

    def __init__(self, soccfg, exp, excited: bool):
        self.excited = excited
        super().__init__(soccfg, exp)

    def initialize(self):
        self.setup_readout()
        self.setup_qubit()
        self.synci(200)

    def body(self):
        if self.excited:
            self.play_pi()
        self.measure_and_relax()


class T1Program(SingleQubitProgram, RAveragerProgram):
    """pi pulse, wait (register-swept), read out."""

    def __init__(self, soccfg, exp, start_us: float, step_us: float, expts: int):
        self.start_us, self.step_us, self.expts = start_us, step_us, expts
        super().__init__(soccfg, exp, sweep=dict(start=start_us, step=step_us, expts=expts))

    def initialize(self):
        self.setup_readout()
        self.setup_qubit()
        self.r_wait = self.R_A
        start, self.step_cycles = self.us2cycles(self.start_us), self.us2cycles(self.step_us)
        self.regwi(self.q_rp, self.r_wait, start)
        self.wait_us = self.cycles2us(start + self.step_cycles * np.arange(self.expts))
        self.synci(200)

    def body(self):
        self.play_pi()
        self.sync_all()
        self.sync(self.q_rp, self.r_wait)
        self.measure_and_relax()

    def update(self):
        self.mathi(self.q_rp, self.r_wait, self.r_wait, "+", self.step_cycles)


class FreeEvolutionProgram(SingleQubitProgram, RAveragerProgram):
    """Ramsey (n_pi=0), Hahn echo (n_pi=1) and CPMG (n_pi=N) in one program.

        pi/2_x - tau/2N - [pi_phi - tau/N - pi_phi - ... - pi_phi] - tau/2N - pi/2_(virtual Z)

    tau is the total free-evolution time, swept in the tProc. The final pi/2 gets a phase
    360 * detuning * tau (virtual Z) so the signal shows fringes at the artificial detuning.
    """

    def __init__(self, soccfg, exp, n_pi: int, pi_phase_deg: float, detuning_MHz: float,
                 start_us: float, step_us: float, expts: int):
        self.n_pi, self.pi_phase_deg, self.detuning_MHz = int(n_pi), pi_phase_deg, detuning_MHz
        self.start_us, self.step_us, self.expts = start_us, step_us, int(expts)
        super().__init__(soccfg, exp, sweep=dict(start=start_us, step=step_us, expts=expts))

    def initialize(self):
        ch = self.hw.qubit_ch
        self.setup_readout()
        self.setup_qubit()
        self.r_half, self.r_full, self.r_phase_acc = self.R_A, self.R_B, self.R_C
        self.r_phase = self.sreg(ch, "phase")

        # gap registers in tProc cycles: "half" = tau/2N (tau for Ramsey), "full" = tau/N
        segments = max(2 * self.n_pi, 1)
        half0 = self.us2cycles(self.start_us / segments)
        self.half_step = max(1, self.us2cycles(self.step_us / segments))
        self.regwi(self.q_rp, self.r_half, half0)
        self.regwi(self.q_rp, self.r_full, 2 * half0)
        self.tau_us = self.cycles2us(segments * (half0 + self.half_step * np.arange(self.expts)))

        # virtual-Z phase of the last pulse, advanced by a fixed step each point
        phase0 = (360.0 * self.detuning_MHz * self.tau_us[0]) % 360
        dphase = (360.0 * self.detuning_MHz * self.cycles2us(segments * self.half_step)) % 360
        if 179.0 < dphase < 181.0:
            raise ValueError("detuning * tau-step is ~half a fringe per point (aliasing); "
                             "use a smaller step or detuning")
        self.phase_op, dphase = ("+", dphase) if dphase < 180 else ("-", 360 - dphase)
        self.dphase_reg = self.deg2reg(dphase, gen_ch=ch)
        self.safe_regwi(self.q_rp, self.r_phase_acc, self.deg2reg(phase0, gen_ch=ch))
        self.synci(200)

    def body(self):
        ch = self.hw.qubit_ch
        self.play_pi2(0.0)
        self.sync_all()
        self.sync(self.q_rp, self.r_half)
        for k in range(self.n_pi):
            self.play_pi(self.pi_phase_deg)
            self.sync_all()
            self.sync(self.q_rp, self.r_full if k < self.n_pi - 1 else self.r_half)
        # last pi/2: load the pulse, then overwrite its phase with the accumulated value
        q = self.qubit_cal
        self.set_qubit_pulse(q.pi2_gain, self.qubit_cycles(q.pi2_length_us), 0.0)
        self.mathi(self.q_rp, self.r_phase, self.r_phase_acc, "+", 0)
        self.pulse(ch=ch)
        self.measure_and_relax()

    def update(self):
        self.mathi(self.q_rp, self.r_half, self.r_half, "+", self.half_step)
        self.mathi(self.q_rp, self.r_full, self.r_full, "+", 2 * self.half_step)
        self.mathi(self.q_rp, self.r_phase_acc, self.r_phase_acc, self.phase_op, self.dphase_reg)


class TomographyProgram(SingleQubitProgram, AveragerProgram):
    """Prepare a state with one pulse, rotate the chosen axis onto z, read out."""

    def __init__(self, soccfg, exp: "StateTomography", basis: str):
        if basis not in ("x", "y", "z"):
            raise ValueError("basis must be 'x', 'y' or 'z'")
        self.basis = basis
        super().__init__(soccfg, exp)

    def initialize(self):
        self.setup_readout()
        self.setup_qubit()
        self.synci(200)

    def body(self):
        e, q = self.exp, self.qubit_cal
        gain = q.pi2_gain if e.prep_gain is None else e.prep_gain
        length = q.pi2_length_us if e.prep_length_us is None else e.prep_length_us
        if gain > 0:
            self.set_qubit_pulse(gain, self.qubit_cycles(length), e.prep_phase_deg)
            self.pulse(ch=self.hw.qubit_ch)
            self.sync_all()
        if self.basis == "x":
            self.project_x(e.x_phase_deg)
        elif self.basis == "y":
            self.project_y(e.y_phase_deg)
        self.measure_and_relax()


# ======================================================================================
# Helpers to run programs
# ======================================================================================
def _print_fit(name: str, fit: Dict[str, Any]) -> None:
    """Print the scalar fit results."""
    items = [(k, v) for k, v in fit.items() if np.isscalar(v)]
    print(f"[{name}] fit:")
    for k, v in items:
        print(f"    {k:<22} {v:.6g}" if isinstance(v, (float, np.floating)) else f"    {k:<22} {v}")


def _acquire_point(prog, soc) -> Tuple[float, float]:
    """Run an AveragerProgram, return the averaged (I, Q) of the readout."""
    i, q = prog.acquire(soc, load_pulses=True, progress=False)
    return float(i[0][0]), float(q[0][0])


def _acquire_sweep(prog, soc, progress: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Run an RAveragerProgram, return averaged I, Q arrays over the sweep."""
    _, i, q = prog.acquire(soc, load_pulses=True, progress=progress)
    return np.asarray(i[0][0], float), np.asarray(q[0][0], float)


def _raw_shots(prog) -> np.ndarray:
    """Every shot of the last acquisition, (..., 2) I/Q, in the same units as acquire()."""
    if hasattr(prog, "get_raw"):
        raw = np.asarray(prog.get_raw()[0], float)
    else:                                                     # older qick versions
        raw = np.stack([prog.di_buf[0], prog.dq_buf[0]], axis=-1).astype(float)
    ro_ch = next(iter(prog.ro_chs))
    iq = raw / prog.ro_chs[ro_ch]["length"]
    return iq - np.asarray(prog.soccfg["readouts"][ro_ch].get("iq_offset", 0.0))


def _acquire_shots(prog, soc) -> Tuple[np.ndarray, np.ndarray]:
    """Run an AveragerProgram and return every shot's (I, Q)."""
    prog.acquire(soc, load_pulses=True, progress=False)
    iq = _raw_shots(prog).reshape(-1, 2)
    return iq[:, 0], iq[:, 1]


def _acquire_sweep_shots(prog, soc, progress: bool):
    """Run an RAveragerProgram; return averaged I, Q per point and every shot as
    (expts, reps) arrays (with rounds > 1 only the last round's shots are kept)."""
    _, i, q = prog.acquire(soc, load_pulses=True, progress=progress)
    iq = _raw_shots(prog).reshape(prog.cfg["expts"], -1, 2)
    return np.asarray(i[0][0], float), np.asarray(q[0][0], float), iq[..., 0], iq[..., 1]


# ======================================================================================
# Experiments
# ======================================================================================
@dataclass
class Result:
    """One acquisition: the (already saved) data plus the latest analysis of it."""
    name: str
    data: Dict[str, Any]
    params: Dict[str, Any]
    path: Optional[str] = None                 # file stem of the saved data
    fit: Optional[Dict[str, Any]] = None       # set by Experiment.analyze()
    figures: List[Any] = field(default_factory=list)

    @classmethod
    def load(cls, stem) -> "Result":
        """Reload a saved measurement, e.g. to re-analyse it later:
        exp.analyze(Result.load('Lab_Data/26_12_18/T1/104512_T1_Q1'))"""
        saved = load_run(stem)
        params = saved["params"] or {}
        return cls(params.get("experiment", "?"), saved["data"], params, str(stem))


@dataclass
class Experiment(ABC):
    """Base class: what every experiment needs.

    cal     calibration to use (from CalibrationStore.load())
    reps    shots averaged in hardware per point
    rounds  software repetitions of the whole acquisition (qick "rounds")

    Workflow (one notebook cell each):
        result = exp.run(soc, soccfg)                # measure + save raw data (always I and Q)
        exp.analyze(result, fit_on="Q", show=[...])  # fit + plot + save; re-run freely
        cal = exp.update_calibration(store, result)  # show changes, ask, then write

    Analysis options of 1-D experiments (fields, settable per analyze() call):
        fit_on  which quantity to fit: "I", "Q", "magnitude", "phase"
                (T1 / Ramsey / echo / CPMG also: "population", "threshold")
        show    which quantities to plot (the fitted one is always plotted)
    """
    cal: Calibration
    reps: int = 1000
    rounds: int = 1

    NAME: ClassVar[str] = "Experiment"

    # -- to implement ----------------------------------------------------------------------
    @abstractmethod
    def acquire(self, soc, soccfg, progress: bool = True) -> Dict[str, Any]:
        """Take the data. Returns a dict of arrays (saved as-is)."""

    def fit(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Fit the data (raise on failure). Return None if there is nothing to fit."""
        return None

    def plot(self, data: Dict[str, Any], fit: Optional[Dict[str, Any]]) -> List[Any]:
        return []

    def updated_calibration(self, fit: Dict[str, Any], cal: Calibration) -> Calibration:
        """``cal`` with this experiment's result applied (default: unchanged)."""
        return cal

    # -- shared ----------------------------------------------------------------------------
    def quantity(self, data: Dict[str, Any], name: str, suffix: str = "") -> np.ndarray:
        """The trace called ``name`` ('I', 'Q', 'magnitude', 'phase') from data['I'+suffix],
        data['Q'+suffix]."""
        return an.iq_quantity(data["I" + suffix], data["Q" + suffix], name)

    def plot_sweep(self, x, data, fit, curve_x=None, curve_y=None, *, xlabel: str, title: str,
                   fit_label: str = "Fit", vlines: Sequence[float] = ()):
        """Stacked panels for every quantity in self.show (+ self.fit_on), fit drawn on fit_on."""
        names = list(dict.fromkeys([*self.show, self.fit_on]))
        panels = [(n, self.quantity(data, n), an.QUANTITY_LABELS[n]) for n in names]
        has_fit = fit is not None and curve_x is not None
        return an.plot_quantities(x, panels, self.fit_on if has_fit else None, curve_x, curve_y,
                                  xlabel=xlabel, title=title, fit_label=fit_label,
                                  vlines=vlines if has_fit else ())

    def params(self) -> Dict[str, Any]:
        return {"experiment": self.NAME, **asdict(self)}

    # -- step 1: measure ------------------------------------------------------------------
    def run(self, soc, soccfg, *, progress: bool = True, save: bool = True, tag: str = "") -> Result:
        """Acquire the data and save it (raw data + parameters). No fitting, no calibration."""
        print(f"[{self.NAME}] acquiring ...")
        data = self.acquire(soc, soccfg, progress=progress)
        params = self.params()
        path = save_data(self.NAME, self.cal.qubit_name, data=data, params=params, tag=tag) if save else None
        return Result(self.NAME, data, params, None if path is None else str(path))

    # -- step 2: analyse (repeatable) ------------------------------------------------------
    def analyze(self, result: Result, *, plot: bool = True, save: bool = True,
                **options) -> Optional[Dict[str, Any]]:
        """Fit and plot ``result``; stores the fit in ``result.fit``. Run it as often as you like.

        options: this experiment's analysis settings for this fit only, e.g.
                 ``qspec.analyze(result, fit_on="phase")``, ``rabi.analyze(result, show=["I", "Q"])``,
                 ``t1.analyze(result, fit_on="threshold")``, ``arabi.analyze(result, method="peak")``.
        """
        exp = replace(self, **options) if options else self
        try:
            fit = exp.fit(result.data)
        except Exception as err:                                 # noqa: BLE001 - keep going, show the data
            warnings.warn(f"[{self.NAME}] fit failed: {err!r}")
            fit = None
        if fit:
            _print_fit(self.NAME, fit)
        figures = exp.plot(result.data, fit) if plot else []
        result.fit, result.figures = fit, figures
        if save and result.path:
            save_analysis(result.path, fit, figures, options)
        return fit

    # -- step 3: write the calibration (asks first) ----------------------------------------
    def update_calibration(self, store: CalibrationStore, result: Result, *, history: bool = True,
                           confirm: bool = True, note: str = "") -> Calibration:
        """Show what the fit would change in the latest calibration and, after a y/N prompt,
        write it to latest_calibration.json (and calibration_history.jsonl if history=True).

        The changes are applied on top of the calibration currently in the store, so values
        calibrated since this experiment was created are kept. Returns the calibration to use
        from now on (unchanged if you answer no).
        """
        current = store.load()
        if result.fit is None:
            print(f"[{self.NAME}] no fit to save: run analyze() first (or the fit failed)")
            return current
        new = self.updated_calibration(result.fit, current)
        changes = diff(current, new)
        if not changes:
            print(f"[{self.NAME}] this experiment does not change the calibration")
            return current
        print(f"[{self.NAME}] proposed calibration changes:")
        for k, (old, val) in changes.items():
            print(f"    {k:<28} {old}  ->  {val}")
        if confirm:
            answer = input(f"Write to {store.latest_path.name}"
                           f"{' + history' if history else ''}? [y/N] ").strip().lower()
            if answer not in ("y", "yes"):
                print("Not saved.")
                return current
        store.save(new, source=self.NAME, data_path=result.path, history=history, note=note)
        return new


ALL_IQ = ("I", "Q", "magnitude", "phase")


# --------------------------------------------------------------------------------------
# Resonator
# --------------------------------------------------------------------------------------
@dataclass
class ResonatorSpectroscopy(Experiment):
    """One-tone transmission sweep -> readout.f_res. The Lorentzian is fitted to |S21|^2
    (so it is always drawn on the magnitude panel)."""
    NAME: ClassVar[str] = "ResonatorSpectroscopy"
    center_MHz: Optional[float] = None     # None: calibrated f_res
    span_MHz: float = 2.0
    points: int = 201
    gain: int = 600
    pulse_length_us: float = 100.0         # long probe for SNR
    adc_trig_offset_us: float = 0.2        # ADC window = pulse_length - offset
    relax_delay_us: float = 1.0
    reps: int = 10
    # analysis
    fit_window_MHz: float = 3.0
    show: Sequence[str] = ("magnitude",)
    fit_on: ClassVar[str] = "magnitude"

    def frequencies(self) -> np.ndarray:
        c = self.cal.readout.f_res if self.center_MHz is None else self.center_MHz
        return np.linspace(c - self.span_MHz / 2, c + self.span_MHz / 2, self.points)

    def acquire(self, soc, soccfg, progress=True):
        freqs = self.frequencies()
        I, Q = np.zeros(len(freqs)), np.zeros(len(freqs))
        for k, f in enumerate(tqdm(freqs, desc=self.NAME, disable=not progress)):
            prog = ResonatorProgram(soccfg, self, f, self.gain, self.pulse_length_us,
                                    self.adc_trig_offset_us, self.relax_delay_us)
            I[k], Q[k] = _acquire_point(prog, soc)
        return dict(freq_MHz=freqs, I=I, Q=Q)

    def fit(self, data):
        return an.fit_resonator_dip(data["freq_MHz"], data["I"], data["Q"], self.fit_window_MHz)

    def plot(self, data, fit):
        ff = fy = None
        title = f"Resonator spectroscopy, gain {self.gain}"
        if fit:
            ff = np.linspace(*fit["fit_range_MHz"], 1000)
            fy = np.sqrt(an.lorentzian_power_dip(ff, *fit["popt"]))
            title += f" | f0 = {fit['f0_MHz']:.4f} MHz, kappa = {fit['kappa_MHz']:.3f} MHz, Q_L = {fit['Q_L']:.0f}"
        return [self.plot_sweep(data["freq_MHz"], data, fit, ff, fy, xlabel="Readout frequency (MHz)",
                                title=title, vlines=[fit["f0_MHz"]] if fit else ())]

    def updated_calibration(self, fit, cal):
        return cal.with_readout(f_res=round(float(fit["f0_MHz"]), 4))


@dataclass
class Punchout(Experiment):
    """Resonator sweep vs readout gain: dispersive shift and where the readout starts to
    saturate. Diagnostic only, does not change the calibration."""
    NAME: ClassVar[str] = "Punchout"
    center_MHz: Optional[float] = None
    span_MHz: float = 5.0
    points: int = 201
    gains: List[int] = field(default_factory=lambda: [int(g) for g in np.unique(
        np.logspace(np.log10(200), np.log10(30000), 14).astype(int))])
    pulse_length_us: float = 100.0
    adc_trig_offset_us: float = 0.2
    relax_delay_us: float = 1.0
    reps: int = 800

    def frequencies(self) -> np.ndarray:
        c = self.cal.readout.f_res if self.center_MHz is None else self.center_MHz
        return np.linspace(c - self.span_MHz / 2, c + self.span_MHz / 2, self.points)

    def acquire(self, soc, soccfg, progress=True):
        freqs, gains = self.frequencies(), np.asarray(self.gains)
        I, Q = np.zeros((len(gains), len(freqs))), np.zeros((len(gains), len(freqs)))
        for gi, g in enumerate(tqdm(gains, desc=self.NAME, disable=not progress)):
            for fi, f in enumerate(freqs):
                prog = ResonatorProgram(soccfg, self, f, int(g), self.pulse_length_us,
                                        self.adc_trig_offset_us, self.relax_delay_us)
                I[gi, fi], Q[gi, fi] = _acquire_point(prog, soc)
        return dict(freq_MHz=freqs, gains=gains, I=I, Q=Q)

    def fit(self, data):
        return an.analyze_punchout(data["freq_MHz"], data["gains"], data["I"], data["Q"])

    def plot(self, data, fit):
        if fit is None:            # still show the map
            fit = an.analyze_punchout(data["freq_MHz"], data["gains"], data["I"], data["Q"])
        return [an.plot_punchout(data["freq_MHz"], data["gains"], fit)]


# --------------------------------------------------------------------------------------
# Qubit frequency
# --------------------------------------------------------------------------------------
@dataclass
class QubitSpectroscopy(Experiment):
    """Two-tone spectroscopy -> qubit.f_ge. Lorentzian (peak or dip) fitted to ``fit_on``."""
    NAME: ClassVar[str] = "QubitSpectroscopy"
    center_MHz: Optional[float] = None     # None: calibrated f_ge
    span_MHz: float = 10.0
    points: int = 101
    drive_gain: int = 500
    drive_length_us: float = 40.0          # long, saturating
    relax_delay_us: float = 0.0            # steady-state saturation: no need to wait for T1
    reps: int = 1000
    # analysis
    fit_on: str = "magnitude"
    show: Sequence[str] = ("magnitude", "phase")

    def acquire(self, soc, soccfg, progress=True):
        c = self.cal.qubit.f_ge if self.center_MHz is None else self.center_MHz
        step = self.span_MHz / (self.points - 1)
        prog = QubitSpectroscopyProgram(soccfg, self, c - self.span_MHz / 2, step, self.points,
                                        self.drive_gain, self.drive_length_us, self.relax_delay_us)
        I, Q = _acquire_sweep(prog, soc, progress)
        return dict(freq_MHz=prog.freqs_MHz, I=I, Q=Q)

    def fit(self, data):
        fit = an.fit_lorentzian(data["freq_MHz"], self.quantity(data, self.fit_on))
        fit["fit_on"] = self.fit_on
        return fit

    def plot(self, data, fit):
        f = data["freq_MHz"]
        ff = np.linspace(f[0], f[-1], 1000) if fit else None
        return [self.plot_sweep(
            f, data, fit, ff, an.lorentzian(ff, *fit["popt"]) if fit else None,
            xlabel="Qubit drive frequency (MHz)",
            title=f"Two-tone (RO {self.cal.readout.f_res} MHz, drive gain {self.drive_gain})",
            fit_label=f"f_ge = {fit['f0_MHz']:.3f} MHz, FWHM = {fit['fwhm_MHz'] * 1e3:.0f} kHz" if fit else "",
            vlines=[fit["f0_MHz"]] if fit else ())]

    def updated_calibration(self, fit, cal):
        return cal.with_qubit(f_ge=round(float(fit["f0_MHz"]), 4))


def _length_sweep_cycles(soccfg, gen_ch: int, start_us: float, step_us: float, expts: int):
    """Pulse lengths in generator cycles (>= 3, the shortest const pulse) and in us."""
    start = max(3, soccfg.us2cycles(start_us, gen_ch=gen_ch))
    step = max(1, soccfg.us2cycles(step_us, gen_ch=gen_ch))
    cycles = start + step * np.arange(expts)
    return cycles, np.asarray(soccfg.cycles2us(cycles, gen_ch=gen_ch), float)


@dataclass
class Chevron(Experiment):
    """Length Rabi vs drive frequency; the minimum Rabi frequency pinpoints qubit.f_ge.
    Slow (one program per point). The map and fit use ``fit_on``."""
    NAME: ClassVar[str] = "Chevron"
    center_MHz: Optional[float] = None
    span_MHz: float = 3.0
    freq_points: int = 61
    gain: int = 20000
    start_us: float = 0.005
    step_us: float = 0.005
    expts: int = 150
    reps: int = 400
    update_f_ge: bool = True
    # analysis
    fit_on: str = "I"

    def acquire(self, soc, soccfg, progress=True):
        c = self.cal.qubit.f_ge if self.center_MHz is None else self.center_MHz
        freqs = np.linspace(c - self.span_MHz / 2, c + self.span_MHz / 2, self.freq_points)
        cycles, t_us = _length_sweep_cycles(soccfg, self.cal.hardware.qubit_ch,
                                            self.start_us, self.step_us, self.expts)
        I, Q = np.zeros((len(freqs), len(cycles))), np.zeros((len(freqs), len(cycles)))
        for fi, f in enumerate(tqdm(freqs, desc=self.NAME, disable=not progress)):
            for li, n in enumerate(cycles):
                prog = LengthRabiProgram(soccfg, self, int(n), self.gain, f_ge=f)
                I[fi, li], Q[fi, li] = _acquire_point(prog, soc)
        return dict(freq_MHz=freqs, length_us=t_us, length_cycles=cycles, I=I, Q=Q)

    def fit(self, data):
        fit = an.fit_chevron(data["freq_MHz"], data["length_us"], self.quantity(data, self.fit_on))
        fit["fit_on"] = self.fit_on
        return fit

    def plot(self, data, fit):
        return [an.plot_chevron(data["freq_MHz"], data["length_us"], self.quantity(data, self.fit_on),
                                fit, title=f"Chevron, gain {self.gain}",
                                zlabel=an.QUANTITY_LABELS[self.fit_on])]

    def updated_calibration(self, fit, cal):
        if not self.update_f_ge:
            return cal
        return cal.with_qubit(f_ge=round(float(fit["f0_MHz"]), 4))


# --------------------------------------------------------------------------------------
# Rabi / pulse calibration
# --------------------------------------------------------------------------------------
@dataclass
class LengthRabi(Experiment):
    """Pulse length sweep at fixed gain -> pi / pi-2 pulse lengths at that gain."""
    NAME: ClassVar[str] = "LengthRabi"
    gain: int = 5000
    start_us: float = 0.005
    step_us: float = 0.0017                # ~1 generator cycle
    expts: int = 250
    reps: int = 800
    update_pi_pulse: bool = True           # pi = (gain, t_pi), pi/2 = (gain, t_pi / 2)
    # analysis
    fit_on: str = "I"
    show: Sequence[str] = ALL_IQ

    def acquire(self, soc, soccfg, progress=True):
        cycles, t_us = _length_sweep_cycles(soccfg, self.cal.hardware.qubit_ch,
                                            self.start_us, self.step_us, self.expts)
        I, Q = np.zeros(len(cycles)), np.zeros(len(cycles))
        for k, n in enumerate(tqdm(cycles, desc=self.NAME, disable=not progress)):
            I[k], Q[k] = _acquire_point(LengthRabiProgram(soccfg, self, int(n), self.gain), soc)
        return dict(length_us=t_us, length_cycles=cycles, I=I, Q=Q)

    def fit(self, data):
        fit = an.fit_rabi(data["length_us"], self.quantity(data, self.fit_on))
        fit["fit_on"] = self.fit_on
        return fit

    def plot(self, data, fit):
        t = data["length_us"]
        tt = np.linspace(t[0], t[-1], 1000)
        return [self.plot_sweep(
            t * 1e3, data, fit, tt * 1e3, an.damped_cosine(tt, *fit["popt"]) if fit else None,
            xlabel="Pulse length (ns)",
            title=f"Length Rabi, gain {self.gain}, f_ge {self.cal.qubit.f_ge} MHz",
            fit_label=f"pi = {fit['pi_length_us'] * 1e3:.1f} ns" if fit else "",
            vlines=[fit["pi_length_us"] * 1e3] if fit else ())]

    def updated_calibration(self, fit, cal):
        if not self.update_pi_pulse:
            return cal
        t_pi = round(float(fit["pi_length_us"]), 5)
        return cal.with_qubit(pi_gain=self.gain, pi_length_us=t_pi,
                              pi2_gain=self.gain, pi2_length_us=round(t_pi / 2, 5))


@dataclass
class AmplitudeRabi(Experiment):
    """Gain sweep at fixed pulse length -> pi and pi/2 gains (both at that length)."""
    NAME: ClassVar[str] = "AmplitudeRabi"
    start_gain: int = 0
    step_gain: int = 200
    expts: int = 160
    pulse_length_us: Optional[float] = None    # None: calibrated pi_length_us
    reps: int = 200
    update_pi_pulse: bool = True
    # analysis
    method: str = "cosine"                     # "cosine" or "peak" (see analysis.fit_power_rabi)
    fit_on: str = "I"
    show: Sequence[str] = ALL_IQ

    def length_us(self) -> float:
        return self.cal.qubit.pi_length_us if self.pulse_length_us is None else self.pulse_length_us

    def acquire(self, soc, soccfg, progress=True):
        cycles = soccfg.us2cycles(self.length_us(), gen_ch=self.cal.hardware.qubit_ch)
        prog = GainSweepProgram(soccfg, self, self.start_gain, self.step_gain, self.expts, cycles)
        I, Q = _acquire_sweep(prog, soc, progress)
        return dict(gain=prog.gains, I=I, Q=Q)

    def fit(self, data):
        fit = an.fit_power_rabi(data["gain"], self.quantity(data, self.fit_on), self.method)
        fit["fit_on"] = self.fit_on
        return fit

    def plot(self, data, fit):
        g = data["gain"]
        gx = gy = None
        if fit and fit["method"] == "cosine":
            gx = np.linspace(g[0], g[-1], 1000)
            gy = an.rabi_nonlinear(gx, *fit["popt"])
        elif fit:
            gx = np.linspace(*fit["window"], 100)
            gy = np.polyval(fit["parabola"], gx)
        return [self.plot_sweep(
            g, data, fit, gx, gy, xlabel="Qubit gain (DAC units)",
            title=f"Amplitude Rabi @ {self.length_us() * 1e3:.0f} ns",
            fit_label=f"pi = {fit['pi_gain']:.0f}, pi/2 = {fit['pi2_gain']:.0f} ({fit['method']})" if fit else "",
            vlines=[fit["pi2_gain"], fit["pi_gain"]] if fit else ())]

    def updated_calibration(self, fit, cal):
        if not self.update_pi_pulse:
            return cal
        L = self.length_us()
        return cal.with_qubit(pi_gain=int(round(fit["pi_gain"])), pi_length_us=L,
                              pi2_gain=int(round(fit["pi2_gain"])), pi2_length_us=L)


@dataclass
class PulseTrainCalibration(Experiment):
    """Fine-tune the pi (or pi/2) gain by repeating the pulse n times (error amplification),
    sweeping the gain around the current value for several n, and combining the fits."""
    NAME: ClassVar[str] = "PulseTrain"
    target: str = "pi"                      # "pi" or "pi2"
    n_list: Optional[List[int]] = None      # default: [1,3,7,11] for pi, [2,6,10,14] for pi/2
    span_frac: float = 0.15                 # sweep center*(1 +- span_frac)
    points: int = 31
    reps: int = 500
    # analysis
    fit_on: str = "I"

    def _setup(self):
        q = self.cal.qubit
        if self.target == "pi":
            return np.pi, q.pi_gain, q.pi_length_us, self.n_list or [1, 3, 7, 11]
        if self.target == "pi2":
            return np.pi / 2, q.pi2_gain, q.pi2_length_us, self.n_list or [2, 6, 10, 14]
        raise ValueError("target must be 'pi' or 'pi2'")

    def acquire(self, soc, soccfg, progress=True):
        _, center, length_us, ns = self._setup()
        cycles = soccfg.us2cycles(length_us, gen_ch=self.cal.hardware.qubit_ch)
        start = int(round(center * (1 - self.span_frac)))
        step = max(1, int(round(2 * self.span_frac * center / (self.points - 1))))
        data: Dict[str, Any] = {}
        for n in tqdm(ns, desc=f"{self.NAME} {self.target}", disable=not progress):
            prog = GainSweepProgram(soccfg, self, start, step, self.points, cycles, n_pulses=n)
            I, Q = _acquire_sweep(prog, soc, progress=False)
            data["gain"] = prog.gains
            data[f"I_n{n}"], data[f"Q_n{n}"] = I, Q
        return data

    def fit(self, data):
        theta0, center, _, ns = self._setup()
        fits = {}
        for n in ns:
            try:
                fits[n] = an.fit_pulse_train(data["gain"], self.quantity(data, self.fit_on, f"_n{n}"),
                                             n, theta0, center)
            except (RuntimeError, ValueError) as err:
                print(f"  n={n}: fit failed ({err})")
        if not fits:
            raise RuntimeError("all pulse-train fits failed")
        best = an.combine_weighted([f["gain"] for f in fits.values()], [f["gain_err"] for f in fits.values()])
        return dict(target=self.target, gain=best, fit_on=self.fit_on,
                    per_n={n: f["gain"] for n, f in fits.items()},
                    per_n_err={n: f["gain_err"] for n, f in fits.items()},
                    popts={n: f["popt"] for n, f in fits.items()})

    def plot(self, data, fit):
        theta0, _, _, ns = self._setup()
        fig, axs = plt.subplots(1, len(ns), figsize=(4.2 * len(ns), 4), squeeze=False)
        g = data["gain"]
        for ax, n in zip(axs[0], ns):
            ax.plot(g, self.quantity(data, self.fit_on, f"_n{n}"), "o", ms=3)
            if fit and n in fit["popts"]:
                A, g0, C = fit["popts"][n]
                gg = np.linspace(g[0], g[-1], 300)
                ax.plot(gg, C + A * np.cos(n * theta0 * gg / g0), "r-")
                ax.axvline(g0, ls="--", c="k", lw=0.8)
                ax.set_title(f"{self.target} x{n}: {g0:.0f}")
            ax.set_xlabel("Gain")
            ax.grid(alpha=0.4)
        axs[0][0].set_ylabel(an.QUANTITY_LABELS[self.fit_on])
        fig.suptitle(f"Pulse train {self.target}" + (f" | best gain {fit['gain']:.0f}" if fit else ""))
        fig.tight_layout()
        return [fig]

    def updated_calibration(self, fit, cal):
        g = int(round(fit["gain"]))
        return cal.with_qubit(pi_gain=g) if self.target == "pi" else cal.with_qubit(pi2_gain=g)


# --------------------------------------------------------------------------------------
# Readout discrimination
# --------------------------------------------------------------------------------------
@dataclass
class SingleShot(Experiment):
    """Shots in |g> and |e> -> readout angle, threshold, fidelity and assignment errors."""
    NAME: ClassVar[str] = "SingleShot"
    reps: int = 5000                        # shots per state
    # analysis
    bins: int = 100

    def acquire(self, soc, soccfg, progress=True):
        Ig, Qg = _acquire_shots(StateProgram(soccfg, self, excited=False), soc)
        Ie, Qe = _acquire_shots(StateProgram(soccfg, self, excited=True), soc)
        return dict(Ig=Ig, Qg=Qg, Ie=Ie, Qe=Qe)

    def fit(self, data):
        return an.single_shot(data["Ig"], data["Qg"], data["Ie"], data["Qe"], bins=self.bins)

    def plot(self, data, fit):
        return [an.plot_single_shot(data["Ig"], data["Qg"], data["Ie"], data["Qe"], fit)] if fit else []

    def updated_calibration(self, fit, cal):
        return cal.with_readout(angle_rad=round(fit["angle_rad"], 6), threshold=round(fit["threshold"], 6),
                                fidelity=round(fit["fidelity"], 5),
                                p_e_given_g=round(fit["p_e_given_g"], 5),
                                p_g_given_e=round(fit["p_g_given_e"], 5))


# --------------------------------------------------------------------------------------
# Coherence (after single shot): three ways to read the qubit state
# --------------------------------------------------------------------------------------
@dataclass
class _StateReadoutSweep(Experiment):
    """Base for experiments run after the single-shot calibration (T1, Ramsey, echo, CPMG).

    Besides the averaged I and Q, the acquisition records (by default)
      * averaged |g> and |e> reference points (two short extra measurements), and
      * every single shot,
    so all of these can be chosen afterwards with ``fit_on`` / ``show``:
      "I", "Q", "magnitude", "phase"  raw averaged IQ data
      "population"  pseudo-population: averaged IQ normalised between the |g> and |e>
                    references (useful when the single-shot fidelity is poor)
      "threshold"   excited-state probability from the single-shot threshold
    """
    measure_references: bool = True        # needed for "population"
    save_shots: bool = True                # needed for "threshold"
    # analysis
    fit_on: str = "I"
    show: Sequence[str] = ()               # extra panels; the fit_on quantity is always shown
    mitigate_readout: bool = False         # "threshold": undo readout errors (p_e_given_g, p_g_given_e)

    def _acquire_state_sweep(self, prog, soc, soccfg, progress) -> Dict[str, Any]:
        if self.save_shots:
            I, Q, sI, sQ = _acquire_sweep_shots(prog, soc, progress)
            data: Dict[str, Any] = dict(I=I, Q=Q, shots_I=sI, shots_Q=sQ)
        else:
            I, Q = _acquire_sweep(prog, soc, progress)
            data = dict(I=I, Q=Q)
        if self.measure_references:
            data["ref_g"] = np.array(_acquire_point(StateProgram(soccfg, self, excited=False), soc))
            data["ref_e"] = np.array(_acquire_point(StateProgram(soccfg, self, excited=True), soc))
        return data

    def quantity(self, data, name, suffix=""):
        if name == "population":
            if "ref_g" not in data:
                raise ValueError("'population' needs the |g>/|e> references: measure with measure_references=True")
            return an.normalized_population(data["I"], data["Q"], data["ref_g"], data["ref_e"])
        if name == "threshold":
            ro = self.cal.readout
            if "shots_I" not in data:
                raise ValueError("'threshold' needs the single shots: measure with save_shots=True")
            if ro.threshold is None:
                raise ValueError("'threshold' needs a single-shot calibration (readout.threshold is None)")
            p = an.excited_population(data["shots_I"], data["shots_Q"], ro.angle_rad, ro.threshold).mean(axis=-1)
            return an.mitigate_population(p, ro.p_e_given_g, ro.p_g_given_e) if self.mitigate_readout else p
        return super().quantity(data, name, suffix)


@dataclass
class T1(_StateReadoutSweep):
    NAME: ClassVar[str] = "T1"
    start_us: float = 0.0
    step_us: float = 10.0
    expts: int = 50
    reps: int = 1000

    def acquire(self, soc, soccfg, progress=True):
        prog = T1Program(soccfg, self, self.start_us, self.step_us, self.expts)
        return dict(wait_us=prog.wait_us, **self._acquire_state_sweep(prog, soc, soccfg, progress))

    def fit(self, data):
        fit = an.fit_exp_decay(data["wait_us"], self.quantity(data, self.fit_on))
        fit["fit_on"] = self.fit_on
        return fit

    def plot(self, data, fit):
        t = data["wait_us"]
        tt = np.linspace(t[0], t[-1], 500)
        return [self.plot_sweep(t, data, fit, tt, an.exp_decay(tt, *fit["popt"]) if fit else None,
                                xlabel="Delay (us)", title="T1",
                                fit_label=f"T1 = {fit['T_us']:.1f} +- {fit['T_err_us']:.1f} us" if fit else "")]

    def updated_calibration(self, fit, cal):
        return cal.with_qubit(t1_us=round(float(fit["T_us"]), 3))


@dataclass
class _FreeEvolution(_StateReadoutSweep):
    """Shared by Ramsey / HahnEcho / CPMG (see FreeEvolutionProgram). tau = total free evolution."""
    start_us: float = 0.0
    step_us: float = 0.4
    expts: int = 101
    detuning_MHz: float = 0.2              # artificial detuning (virtual Z on the last pi/2)
    pi_phase_deg: float = 90.0             # refocusing pulses about Y
    reps: int = 1000
    # analysis
    stretch: bool = False                  # fit the envelope exponent too

    def n_pi(self) -> int:
        raise NotImplementedError

    def acquire(self, soc, soccfg, progress=True):
        prog = FreeEvolutionProgram(soccfg, self, self.n_pi(), self.pi_phase_deg, self.detuning_MHz,
                                    self.start_us, self.step_us, self.expts)
        return dict(tau_us=prog.tau_us, **self._acquire_state_sweep(prog, soc, soccfg, progress))

    def fit(self, data):
        t, y = data["tau_us"], self.quantity(data, self.fit_on)
        if self.detuning_MHz == 0:
            fit = an.fit_exp_decay(t, y)
            return dict(T2_us=fit["T_us"], T2_err_us=fit["T_err_us"], fringe_MHz=0.0, popt=fit["popt"],
                        model="exp", fit_on=self.fit_on)
        fit = an.fit_decaying_cosine(t, y, self.detuning_MHz, stretch=self.stretch)
        fit["model"] = "cos"
        fit["fit_on"] = self.fit_on
        fit["qubit_offset_MHz"] = abs(fit["fringe_MHz"] - self.detuning_MHz)   # sign is ambiguous
        return fit

    def plot(self, data, fit):
        t = data["tau_us"]
        tt = np.linspace(t[0], t[-1], 2000)
        curve, label = None, ""
        if fit:
            curve = an.exp_decay(tt, *fit["popt"]) if fit["model"] == "exp" else an.decaying_cosine_curve(tt, fit)
            label = f"T2 = {fit['T2_us']:.2f} +- {fit['T2_err_us']:.2f} us"
            if fit["model"] == "cos":
                label += f", fringe {fit['fringe_MHz'] * 1e3:.0f} kHz"
        return [self.plot_sweep(t, data, fit, tt, curve, xlabel="Total free evolution tau (us)",
                                title=f"{self.NAME} (N = {self.n_pi()}, detuning {self.detuning_MHz * 1e3:.0f} kHz)",
                                fit_label=label)]


@dataclass
class Ramsey(_FreeEvolution):
    """pi/2 - tau - pi/2 -> qubit.t2_star_us. The fringe offset from the set detuning is the
    qubit frequency error (printed, not applied: its sign is ambiguous)."""
    NAME: ClassVar[str] = "Ramsey"
    reps: int = 2000

    def n_pi(self) -> int:
        return 0

    def fit(self, data):
        fit = super().fit(data)
        if "qubit_offset_MHz" in fit:
            print(f"[Ramsey] fringe {fit['fringe_MHz'] * 1e3:.1f} kHz vs set {self.detuning_MHz * 1e3:.0f} kHz:"
                  f" qubit is {fit['qubit_offset_MHz'] * 1e3:.1f} kHz from f_ge (sign: rerun with -detuning)")
        return fit

    def updated_calibration(self, fit, cal):
        return cal.with_qubit(t2_star_us=round(float(fit["T2_us"]), 3))


@dataclass
class HahnEcho(_FreeEvolution):
    """pi/2 - tau/2 - pi_y - tau/2 - pi/2 -> qubit.t2_echo_us."""
    NAME: ClassVar[str] = "HahnEcho"
    step_us: float = 0.5
    detuning_MHz: float = 0.25
    reps: int = 800

    def n_pi(self) -> int:
        return 1

    def updated_calibration(self, fit, cal):
        return cal.with_qubit(t2_echo_us=round(float(fit["T2_us"]), 3))


@dataclass
class CPMG(_FreeEvolution):
    """N refocusing pulses. Diagnostic (noise spectroscopy), does not change the calibration."""
    NAME: ClassVar[str] = "CPMG"
    n: int = 4
    step_us: float = 0.2
    detuning_MHz: float = 0.125
    expts: int = 201

    def n_pi(self) -> int:
        return self.n


# --------------------------------------------------------------------------------------
# Tomography
# --------------------------------------------------------------------------------------
@dataclass
class StateTomography(Experiment):
    """Single-qubit state tomography with thresholded single shots (records every shot's I, Q).

    The state is prepared with one pulse (default: the calibrated pi/2 about X, which should
    give the Bloch vector (0, -1, 0)), then measured along z, x (pi/2 about Y first) and
    y (pi/2 about X first). Requires a SingleShot calibration (threshold).
        <z> = 1 - 2 P_e(z),  <x> = 2 P_e(x) - 1,  <y> = 1 - 2 P_e(y)
    """
    NAME: ClassVar[str] = "StateTomography"
    prep_gain: Optional[int] = None         # None: calibrated pi/2 gain; 0: no pulse (|g>)
    prep_length_us: Optional[float] = None  # None: calibrated pi/2 length
    prep_phase_deg: float = 0.0             # rotation axis of the preparation pulse
    x_phase_deg: float = 90.0               # phase of the pi/2 that maps x -> z
    y_phase_deg: float = 0.0                # phase of the pi/2 that maps y -> z
    reps: int = 2000                        # shots per basis
    # analysis
    mitigate_readout: bool = True           # correct with p_e_given_g / p_g_given_e

    SIGNS: ClassVar[Dict[str, int]] = {"z": -1, "x": +1, "y": -1}   # <s> = SIGNS[s] * (2 P_e - 1)

    def acquire(self, soc, soccfg, progress=True):
        if self.cal.readout.threshold is None:
            raise RuntimeError("StateTomography needs a readout threshold: run SingleShot first")
        data = {}
        for basis in tqdm("zxy", desc=self.NAME, disable=not progress):
            data[f"I_{basis}"], data[f"Q_{basis}"] = _acquire_shots(TomographyProgram(soccfg, self, basis), soc)
        return data

    def fit(self, data):
        ro = self.cal.readout
        out: Dict[str, Any] = {}
        for basis in "zxy":
            p = an.excited_population(data[f"I_{basis}"], data[f"Q_{basis}"], ro.angle_rad, ro.threshold).mean()
            if self.mitigate_readout:
                p = float(np.clip(an.mitigate_population(p, ro.p_e_given_g, ro.p_g_given_e), 0, 1))
            out[f"P_e_{basis}"] = float(p)
            out[basis] = self.SIGNS[basis] * (2 * p - 1)
        r = np.array([out["x"], out["y"], out["z"]])
        out["bloch"] = r
        out["length"] = float(np.linalg.norm(r))
        out["purity"] = float((1 + r @ r) / 2)
        return out

    def plot(self, data, fit):
        if not fit:
            return []
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
        axs[0].bar(["<x>", "<y>", "<z>"], fit["bloch"], color=["tab:blue", "tab:orange", "tab:green"])
        axs[0].set_ylim(-1.05, 1.05)
        axs[0].axhline(0, c="k", lw=0.8)
        axs[0].set_title(f"|r| = {fit['length']:.3f}, purity = {fit['purity']:.3f}")
        axs[0].grid(axis="y", alpha=0.4)
        circle = np.linspace(0, 2 * np.pi, 200)
        axs[1].plot(np.cos(circle), np.sin(circle), "k-", lw=0.8)
        axs[1].plot([0, fit["x"]], [0, fit["y"]], "r-o", label="xy projection")
        axs[1].set_xlabel("<x>")
        axs[1].set_ylabel("<y>")
        axs[1].axis("equal")
        axs[1].grid(alpha=0.4)
        axs[1].legend()
        fig.suptitle("State tomography")
        fig.tight_layout()
        return [fig]
