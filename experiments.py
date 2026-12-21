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
      exp.analyze(result, **fit_options)            fit + plot + save the fit (repeatable;
                                                    fit_on / show / method / fit_range / p0 / value)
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
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from qick import AveragerProgram, RAveragerProgram
from tqdm.auto import tqdm

import analysis as an
from calibration import Calibration, CalibrationStore, diff
from pulses import MIN_FLAT_CYCLES, PulseShape
from save import load_run, save_analysis, save_data

MAX_GAIN = 32766        # full scale of the DAC gain register
_GAIN_WARNED = set()    # (channel, gain) pairs already warned about (shaped pulses)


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
        self.ro_freq_reg = self.freq2reg(freq, gen_ch=hw.res_ch, ro_ch=hw.ro_ch)
        self._ro_pulse = dict(ch=hw.res_ch, style="const", freq=self.ro_freq_reg,
                              phase=self.deg2reg(ro.phase_deg % 360, gen_ch=hw.res_ch),
                              gain=int(gain), length=self.us2cycles(pulse_us, gen_ch=hw.res_ch))
        self.set_readout_registers()

    def set_readout_registers(self):
        """(Re)load the readout pulse: needed before measuring if the readout DAC also played
        another pulse (e.g. a cavity drive) in the same shot."""
        self.set_pulse_registers(**self._ro_pulse)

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

    # -- shaped pulses (flat top with Gaussian / sin^2 edges, see pulses.PulseShape) --------
    def add_edge_envelope(self, ch: int, pulse: PulseShape, name: str = "edge"):
        """Register the edge waveform on generator ch (once per channel, in initialize())."""
        if not pulse.shaped:
            return
        ramp = max(1, self.us2cycles(pulse.ramp_us, gen_ch=ch))
        if pulse.edge == "gauss":
            sigma = ramp / pulse.nsigma
            if getattr(self, "GAUSS_BUG", False):
                sigma *= np.sqrt(2)          # tProc v1 add_gauss makes sigma sqrt(2) too narrow
            self.add_gauss(ch=ch, name=name, sigma=sigma, length=2 * ramp)
        else:
            self.add_cosine(ch=ch, name=name, length=2 * ramp)

    def set_shaped_pulse(self, ch: int, freq_reg: int, phase_reg: int, gain: int, length_us: float,
                         pulse: PulseShape, name: str = "edge"):
        """Load a pulse of total length length_us (edges included): square for pulse.shape="const",
        otherwise flat top with the edge from add_edge_envelope(). The flat part plays at the same
        amplitude as a square pulse of the same gain (qick plays the flat segment at gain // 2,
        so the register gets 2 * gain; above MAX_GAIN // 2 the amplitude is capped)."""
        if not pulse.shaped:
            self.set_pulse_registers(ch=ch, style="const", freq=freq_reg, phase=phase_reg, gain=int(gain),
                                     length=self.us2cycles(length_us, gen_ch=ch))
            return
        ramp = max(1, self.us2cycles(pulse.ramp_us, gen_ch=ch))
        flat = max(self.us2cycles(length_us, gen_ch=ch) - 2 * ramp, MIN_FLAT_CYCLES)
        gain_ft = 2 * int(gain)
        if gain_ft > MAX_GAIN:
            if (ch, gain) not in _GAIN_WARNED:
                warnings.warn(f"ch {ch}: gain {gain} is above {MAX_GAIN // 2}, the most a shaped pulse can match; "
                              f"playing {MAX_GAIN // 2} ({MAX_GAIN // 2 / gain:.2f} of the requested amplitude)")
                _GAIN_WARNED.add((ch, gain))
            gain_ft = MAX_GAIN
        self.set_pulse_registers(ch=ch, style="flat_top", freq=freq_reg, phase=phase_reg, gain=gain_ft,
                                 waveform=name, length=flat)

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
                 adc_trig_offset_us: float, relax_us: float, window_us: Optional[float] = None,
                 pulse: Optional[PulseShape] = None):
        self.freq_MHz, self.gain = freq_MHz, gain
        self.pulse_us, self.adc_offset_us, self.relax_us = pulse_us, adc_trig_offset_us, relax_us
        self.window_us = pulse_us - adc_trig_offset_us if window_us is None else window_us
        self.shape = pulse or PulseShape.square()
        super().__init__(soccfg, exp)

    def initialize(self):
        self.setup_readout(self.freq_MHz, self.gain, self.pulse_us, window_us=self.window_us)
        if self.shape.shaped:                # replace the square readout pulse by the shaped one
            ch = self.hw.res_ch
            self.add_edge_envelope(ch, self.shape)
            self.set_shaped_pulse(ch, self.ro_freq_reg, self._ro_pulse["phase"], self.gain, self.pulse_us, self.shape)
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
        e = self.exp
        prep = e.prep_pulse()                  # (gain, length_us, phase_deg) or None for |0>
        if prep is not None:
            gain, length, phase = prep
            self.set_qubit_pulse(gain, self.qubit_cycles(length), phase)
            self.pulse(ch=self.hw.qubit_ch)
            self.sync_all()
        if self.basis == "x":
            self.project_x(e.x_phase_deg)
        elif self.basis == "y":
            self.project_y(e.y_phase_deg)
        self.measure_and_relax()


class TwoPhotonProgram(SingleQubitProgram, RAveragerProgram):
    """Two-photon drive (cavity + qubit tones played together), then readout.

        pump:  |g,0> -> |e,1> -> (kappa) |e,0>          drives at f_cav - delta and f_q + delta + eps
        diss:  pi pulse to |e,0>, then |e,0> -> |g,1> -> (kappa) |g,0>

    The qubit-drive frequency (epsilon) is swept in the tProc; the drive length is fixed per program.
    Both drives use exp.drive_pulse (square or shaped edges). The cavity drive and the readout share
    the readout DAC, so the readout pulse is reloaded before measuring.
    """

    def __init__(self, soccfg, exp: "_TwoPhoton", eps_start_MHz: float, eps_step_MHz: float, expts: int,
                 drive_length_us: float):
        self.eps_start, self.eps_step, self.expts = eps_start_MHz, eps_step_MHz, int(expts)
        self.drive_length_us = drive_length_us
        super().__init__(soccfg, exp, sweep=dict(start=eps_start_MHz, step=eps_step_MHz, expts=expts))

    def initialize(self):
        e, hw = self.exp, self.hw
        self.setup_readout()
        f0 = e.qubit_base_MHz() + e.delta_MHz + self.eps_start
        self.setup_qubit()                                     # calibrated f_ge: pi pulse (dissipator)
        self.f_cav_reg = self.freq2reg(e.cavity_base_MHz() - e.delta_MHz, gen_ch=hw.res_ch)
        start_reg = self.freq2reg(f0, gen_ch=hw.qubit_ch)
        self.step_reg = self.freq2reg(self.eps_step, gen_ch=hw.qubit_ch)
        self.r_qfreq = self.sreg(hw.qubit_ch, "freq")
        self.r_drive = self.R_A                                # qubit-drive frequency, stepped in update()
        self.safe_regwi(self.q_rp, self.r_drive, start_reg)
        self.qubit_phase_reg = self.deg2reg(e.qubit_drive_phase() % 360, gen_ch=hw.qubit_ch)
        self.add_edge_envelope(hw.res_ch, e.drive_pulse)
        self.add_edge_envelope(hw.qubit_ch, e.drive_pulse)
        # epsilon actually played (register rounding)
        played = self.reg2freq(start_reg + self.step_reg * np.arange(self.expts), gen_ch=hw.qubit_ch)
        self.eps_MHz = played - e.qubit_base_MHz() - e.delta_MHz
        self.synci(200)

    def body(self):
        e, hw = self.exp, self.hw
        if e.process == "diss":
            self.play_pi()
            self.sync_all(self.us2cycles(0.05))
        self.set_shaped_pulse(hw.res_ch, self.f_cav_reg, 0, e.cav_gain, self.drive_length_us, e.drive_pulse)
        self.pulse(ch=hw.res_ch)
        self.set_shaped_pulse(hw.qubit_ch, 0, self.qubit_phase_reg, e.qubit_gain, self.drive_length_us, e.drive_pulse)
        self.mathi(self.q_rp, self.r_qfreq, self.r_drive, "+", 0)     # swept drive frequency
        self.pulse(ch=hw.qubit_ch)
        self.sync_all(self.us2cycles(0.05 + e.wait_decay_us))
        self.set_readout_registers()
        self.measure_and_relax(relax_us=e.relax_delay_us)

    def update(self):
        self.mathi(self.q_rp, self.r_drive, self.r_drive, "+", self.step_reg)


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


def _acquire_shots(prog, soc, progress: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Run an AveragerProgram and return every shot's (I, Q)."""
    prog.acquire(soc, load_pulses=True, progress=progress)
    iq = _raw_shots(prog).reshape(-1, 2)
    return iq[:, 0], iq[:, 1]


def _acquire_sweep_shots(prog, soc, progress: bool):
    """Run an RAveragerProgram; return averaged I, Q per point and every shot as
    (expts, reps) arrays (with rounds > 1 only the last round's shots are kept)."""
    _, i, q = prog.acquire(soc, load_pulses=True, progress=progress)
    iq = _raw_shots(prog).reshape(prog.cfg["expts"], -1, 2)
    return np.asarray(i[0][0], float), np.asarray(q[0][0], float), iq[..., 0], iq[..., 1]


def _acquire_trace(prog, soc, progress: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decimated (time-resolved) readout, averaged over rounds: (t_us, I, Q)."""
    arr = np.asarray(prog.acquire_decimated(soc, load_pulses=True, progress=progress)[0], float)
    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:    # (2, length)
        I, Q = arr
    else:                                                           # (length, 2)
        arr = arr.reshape(-1, 2)
        I, Q = arr[:, 0], arr[:, 1]
    return np.asarray(prog.get_time_axis(0), float), I, Q


# ======================================================================================
# Experiments
# ======================================================================================
@dataclass
class Result:
    """One acquisition: the (already saved) data plus the latest analysis of it."""
    name: str
    data: Dict[str, Any]
    params: Dict[str, Any]
    path: Optional[str] = None                      # file stem of the saved data
    fit: Optional[Dict[str, Any]] = None            # first fit (set by Experiment.analyze())
    fits: Dict[str, Dict[str, Any]] = field(default_factory=dict)   # every fit, by quantity
    figures: List[Any] = field(default_factory=list)

    @classmethod
    def load(cls, stem) -> "Result":
        """Reload a saved measurement, e.g. to re-analyse it later:
        exp.analyze(Result.load('Lab_Data/Q1/26_12_18/T1/104512_T1_Q1'))"""
        saved = load_run(stem)
        params = saved["params"] or {}
        return cls(params.get("experiment", "?"), saved["data"], params, str(stem))


@dataclass
class Experiment(ABC):
    """Base class: what every experiment needs.

    cal     calibration to use (from CalibrationStore(qubit).load(); use cal.with_readout(...)
            / cal.with_qubit(...) to change a value for one experiment only)
    reps    shots averaged in hardware per point
    rounds  software repetitions of the whole acquisition (qick "rounds")

    Workflow (one notebook cell each):
        result = exp.run(soc, soccfg)                # measure + save raw data (always I and Q)
        exp.analyze(result, fit_on="Q", ...)         # fit + plot + save; re-run freely
        cal = exp.update_calibration(store, result)  # show changes, ask, then write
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

    # -- hooks that experiments with several fits (one per quantity) override ---------------
    def fit_quantities(self, data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """{name: fit}. Default: the single fit() result under the name ''."""
        try:
            fit = self.fit(data)
        except Exception as err:                                 # noqa: BLE001 - keep going, show the data
            warnings.warn(f"[{self.NAME}] fit failed: {err!r}")
            return {}
        return {} if fit is None else {"": fit}

    def plot_all(self, data: Dict[str, Any], fits: Dict[str, Dict[str, Any]]) -> List[Any]:
        return self.plot(data, next(iter(fits.values()), None))

    # -- shared ----------------------------------------------------------------------------
    def quantity(self, data: Dict[str, Any], name: str, suffix: str = "") -> np.ndarray:
        """The trace called ``name`` ('I', 'Q', 'magnitude', 'phase') from data['I'+suffix],
        data['Q'+suffix]."""
        return an.iq_quantity(data["I" + suffix], data["Q" + suffix], name)

    def params(self) -> Dict[str, Any]:
        return {"experiment": self.NAME, **asdict(self)}

    def sub(self, cal: Calibration, **changes) -> "Experiment":
        """A copy of this experiment with another calibration (and other field changes)."""
        return replace(self, cal=cal, **changes)

    # -- step 1: measure ------------------------------------------------------------------
    def run(self, soc, soccfg, *, progress: bool = True, save: bool = True, tag: str = "") -> Result:
        """Acquire the data and save it (raw data + parameters). No fitting, no calibration."""
        print(f"[{self.NAME}] acquiring ({self.cal.qubit_name}) ...")
        data = self.acquire(soc, soccfg, progress=progress)
        params = self.params()
        path = save_data(self.NAME, self.cal.qubit_name, data=data, params=params, tag=tag) if save else None
        return Result(self.NAME, data, params, None if path is None else str(path))

    # -- step 2: analyse (repeatable) ------------------------------------------------------
    def analyze(self, result: Result, *, plot: bool = True, save: bool = True,
                **options) -> Optional[Dict[str, Any]]:
        """Fit and plot ``result``; run it as often as you like. Returns the first fit
        (all fits, one per quantity, are in ``result.fits``).

        options: this experiment's analysis settings for this analysis only, e.g.
                 ``fit_on=["I", "Q"]``, ``show=[...]``, ``method="min"``, ``fit_range=(lo, hi)``,
                 ``p0={"f0": 4476.9}``, ``method="manual", value=...``.
        """
        exp = replace(self, **options) if options else self
        fits = exp.fit_quantities(result.data)
        for name, fit in fits.items():
            _print_fit(self.NAME + (f" [{name}]" if name else ""), fit)
        figures = exp.plot_all(result.data, fits) if plot else []
        result.fits, result.fit, result.figures = fits, next(iter(fits.values()), None), figures
        if save and result.path:
            save_analysis(result.path, fits, figures, options)
        return result.fit

    # -- step 3: write the calibration (asks first) ----------------------------------------
    def update_calibration(self, store: CalibrationStore, result: Result, *, use: Optional[str] = None,
                           history: bool = True, confirm: bool = True, note: str = "") -> Calibration:
        """Show what the fit would change in the latest calibration and, after a prompt,
        write it to latest_calibration.json (and calibration_history.jsonl if history=True).

        With several fits (fit_on=[...]) you are asked which one to save; ``use="Q"`` picks
        one without asking. With confirm=False nothing is asked (the first fit is used).
        The changes are applied on top of the calibration currently in the store, so values
        calibrated since this experiment was created are kept. Returns the calibration to use
        from now on (unchanged if nothing is saved).
        """
        current = store.load()
        fits = result.fits or ({"": result.fit} if result.fit else {})
        if not fits:
            print(f"[{self.NAME}] no fit to save: run analyze() first (or the fit failed)")
            return current
        proposals = {name: diff(current, self.updated_calibration(fit, current)) for name, fit in fits.items()}
        if not any(proposals.values()):
            print(f"[{self.NAME}] this experiment does not change the calibration")
            return current

        if use is not None:
            if use not in fits:
                raise ValueError(f"no fit on {use!r}; available: {list(fits)}")
            name = use
        elif len(fits) > 1 and confirm:
            print(f"[{self.NAME}] proposed calibration changes, per fit:")
            for n, changes in proposals.items():
                print(f"  fit on {n}:")
                for k, (old, val) in changes.items():
                    print(f"    {k:<28} {old}  ->  {val}")
            answer = input(f"Which fit to save to {store.latest_path.name}{' + history' if history else ''}? "
                           f"{list(fits)} (n = none) ").strip()
            if answer not in fits:
                print("Not saved.")
                return current
            name, confirm = answer, False                   # already confirmed
        else:
            name = next(iter(fits))

        changes = proposals[name]
        if not changes:
            print(f"[{self.NAME}] the fit on {name!r} does not change the calibration")
            return current
        if confirm:
            print(f"[{self.NAME}] proposed calibration changes:")
            for k, (old, val) in changes.items():
                print(f"    {k:<28} {old}  ->  {val}")
            answer = input(f"Write to {store.latest_path.name}{' + history' if history else ''}? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                print("Not saved.")
                return current
        new = self.updated_calibration(fits[name], current)
        store.save(new, source=self.NAME + (f" ({name})" if name else ""), data_path=result.path,
                   history=history, note=note)
        return new


ALL_IQ = ("I", "Q", "magnitude", "phase")
QuantityList = Union[str, Sequence[str]]


@dataclass
class _Sweep1D(Experiment):
    """Base for experiments with one swept variable (spectroscopy, Rabi, T1, Ramsey, ...).

    Analysis options (fields; pass any of them to analyze() to change them for one analysis):
      fit_on     quantity to fit, or a list to fit each: "I", "Q", "magnitude", "phase"
      show       extra quantities to plot (each fitted quantity is always plotted)
      method     "fit"    - fit the model (initial guesses automatic, or from p0)
                 "min"    - no fit: take the x of the minimum within fit_range
                 "max"    - no fit: take the x of the maximum within fit_range
                 "manual" - no fit: use value=... as the result (then update as usual)
      fit_range  (lo, hi) in plot units (the x axis of the figure): only these points are used
      p0         initial guesses by parameter name, e.g. {"f0": 4476.9, "fwhm": 0.3}
      value      the result for method="manual", in plot units
    """
    fit_on: QuantityList = "I"
    show: Sequence[str] = ()
    method: str = "fit"
    fit_range: Optional[Tuple[float, float]] = None
    p0: Optional[Dict[str, float]] = None
    value: Optional[float] = None

    X_KEY: ClassVar[str] = ""
    X_LABEL: ClassVar[str] = ""
    X_SCALE: ClassVar[float] = 1.0          # data units -> plot units (e.g. us -> ns)
    EXTREMUM_OK: ClassVar[bool] = False     # do "min" / "max" make sense?
    FIT_METHODS: ClassVar[Tuple[str, ...]] = ("fit",)

    # -- per experiment --------------------------------------------------------------------
    def fit_model(self, x, y, quantity: str) -> Dict[str, Any]:
        raise NotImplementedError

    def model(self, fit: Dict[str, Any], x) -> np.ndarray:
        raise NotImplementedError

    def from_value(self, x0: float) -> Dict[str, Any]:
        """Fit-like result from a single x value (min / max / manual)."""
        raise NotImplementedError(f"{self.NAME} does not support method='min'/'max'/'manual'")

    def describe(self, fit: Dict[str, Any]) -> str:
        return "Fit"

    def markers(self, fit: Dict[str, Any]) -> List[float]:
        """x positions (data units) to mark with a dashed line."""
        return []

    def plot_title(self) -> str:
        return self.NAME

    def curve(self, fit: Dict[str, Any], lo: float, hi: float):
        xx = np.linspace(lo, hi, 1000)
        return xx, self.model(fit, xx)

    # -- machinery -------------------------------------------------------------------------
    def quantities(self) -> List[str]:
        return [self.fit_on] if isinstance(self.fit_on, str) else list(self.fit_on)

    def _mask(self, x) -> np.ndarray:
        if self.fit_range is None:
            return np.ones(len(x), bool)
        lo, hi = sorted(self.fit_range)
        xs = np.asarray(x) * self.X_SCALE
        return (xs >= lo) & (xs <= hi)

    def fit_quantities(self, data):
        methods = self.FIT_METHODS + ("min", "max", "manual")
        if self.method not in methods:
            raise ValueError(f"method must be one of {methods}")
        x = np.asarray(data[self.X_KEY], float)
        mask = self._mask(x)
        if mask.sum() < 3 and self.method != "manual":
            raise ValueError(f"fit_range {self.fit_range} keeps only {mask.sum()} points")
        names = self.quantities()
        if self.method == "manual":
            if self.value is None:
                raise ValueError("method='manual' needs value=...")
            fit = self.from_value(self.value / self.X_SCALE)
            fit.update(how="manual", fit_on=names[0])
            return {names[0]: fit}
        fits = {}
        for q in names:
            try:
                y = self.quantity(data, q)[mask]
                if self.method in self.FIT_METHODS:
                    fit = self.fit_model(x[mask], y, q)
                else:
                    if not self.EXTREMUM_OK:
                        raise ValueError(f"method={self.method!r} is not meaningful for {self.NAME}")
                    k = int(np.argmin(y) if self.method == "min" else np.argmax(y))
                    fit = self.from_value(x[mask][k])
            except Exception as err:                         # noqa: BLE001 - other quantities may work
                warnings.warn(f"[{self.NAME}] fit on {q} failed: {err!r}")
                continue
            fit.update(how=self.method, fit_on=q, x_range=[float(x[mask].min()), float(x[mask].max())])
            fits[q] = fit
        return fits

    def plot_all(self, data, fits):
        panels = []
        for n in dict.fromkeys([*self.show, *self.quantities()]):
            try:
                panels.append((n, self.quantity(data, n), an.QUANTITY_LABELS[n]))
            except (ValueError, KeyError) as err:
                warnings.warn(f"[{self.NAME}] cannot plot {n}: {err}")
        if not panels:
            return []
        x = np.asarray(data[self.X_KEY], float)
        overlays = {}
        for q, fit in fits.items():
            ov: Dict[str, Any] = {"label": self.describe(fit),
                                  "vlines": [m * self.X_SCALE for m in self.markers(fit)]}
            if fit.get("how") in self.FIT_METHODS:
                c = self.curve(fit, *fit["x_range"])
                if c is not None:
                    ov["x"], ov["y"] = c[0] * self.X_SCALE, c[1]
            overlays[q] = ov
        return [an.plot_quantities(x * self.X_SCALE, panels, overlays, xlabel=self.X_LABEL,
                                   title=self.plot_title(), span=self.fit_range)]


# --------------------------------------------------------------------------------------
# Readout timing and resonator
# --------------------------------------------------------------------------------------
@dataclass
class TimeOfFlight(Experiment):
    """Raw ADC trace of a readout pulse, captured from the ADC trigger (offset 0): the time the
    pulse needs to reach the ADC -> readout.adc_trig_offset_us."""
    NAME: ClassVar[str] = "TimeOfFlight"
    freq_MHz: Optional[float] = None        # None: calibrated f_res
    gain: Optional[int] = None              # None: calibrated readout gain
    pulse_length_us: float = 1.0
    window_us: float = 3.0                  # clipped to the decimated buffer
    pulse: PulseShape = field(default_factory=PulseShape.square)   # e.g. PulseShape.gaussian(0.1)
    relax_delay_us: float = 1.0
    reps: int = 1                           # the decimated buffer holds one shot
    rounds: int = 1000                      # software averages
    # analysis
    edge_fraction: float = 0.5              # arrival = first sample above this fraction of the step
    margin_us: float = 0.0                  # added to the arrival time for the new offset
    value: Optional[float] = None           # set the arrival time (us) by hand instead

    def acquire(self, soc, soccfg, progress=True):
        ro = self.cal.readout
        ro_ch = self.cal.hardware.ro_ch
        max_us = 0.99 * soccfg.cycles2us(soccfg["readouts"][ro_ch]["buf_maxlen"], ro_ch=ro_ch)
        window = min(self.window_us, max_us)
        prog = ResonatorProgram(soccfg, self, ro.f_res if self.freq_MHz is None else self.freq_MHz,
                                ro.gain if self.gain is None else self.gain, self.pulse_length_us,
                                adc_trig_offset_us=0.0, relax_us=self.relax_delay_us, window_us=window,
                                pulse=self.pulse)
        t, I, Q = _acquire_trace(prog, soc, progress)
        return dict(time_us=t, I=I, Q=Q)

    def fit(self, data):
        if self.value is not None:
            return dict(arrival_us=float(self.value), how="manual",
                        level=float(np.median(np.hypot(data["I"], data["Q"]))))
        fit = an.find_arrival(data["time_us"], data["I"], data["Q"], self.edge_fraction)
        fit["how"] = "edge"
        if self.pulse.shaped:
            # a ramped edge reaches edge_fraction later than the pulse starts: remove that delay
            from pulses import envelope
            t = np.linspace(0, self.pulse.ramp_us, 2001)
            delay = float(t[np.argmax(envelope(t, self.pulse_length_us, self.pulse) >= self.edge_fraction)])
            fit["edge_crossing_us"], fit["edge_delay_us"] = fit["arrival_us"], delay
            fit["arrival_us"] -= delay
        return fit

    def plot(self, data, fit):
        return [an.plot_time_of_flight(data["time_us"], data["I"], data["Q"], fit,
                                       title=f"Time of flight ({self.pulse.label()} pulse)")]

    def updated_calibration(self, fit, cal):
        return cal.with_readout(adc_trig_offset_us=round(float(fit["arrival_us"]) + self.margin_us, 4))


@dataclass
class ResonatorSpectroscopy(_Sweep1D):
    """One-tone transmission sweep -> readout.f_res. The Lorentzian is fitted to |S21|^2
    (fit_on="magnitude"); method="min" works on any quantity."""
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
    fit_on: QuantityList = "magnitude"
    show: Sequence[str] = ("magnitude",)
    fit_window_MHz: float = 3.0            # Lorentzian fitted within this width around the dip

    X_KEY: ClassVar[str] = "freq_MHz"
    X_LABEL: ClassVar[str] = "Readout frequency (MHz)"
    EXTREMUM_OK: ClassVar[bool] = True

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

    def fit_model(self, x, y, quantity):
        if quantity != "magnitude":
            raise ValueError("the resonator Lorentzian is fitted to the magnitude; "
                             "use method='min'/'max' for other quantities")
        return an.fit_resonator_dip(x, y, self.fit_window_MHz, self.p0)

    def model(self, fit, x):
        return np.sqrt(np.clip(an.lorentzian_power_dip(x, *fit["popt"]), 0, None))

    def curve(self, fit, lo, hi):
        return super().curve(fit, *fit["fit_range_MHz"])

    def from_value(self, x0):
        return dict(f0_MHz=float(x0))

    def describe(self, fit):
        if "kappa_MHz" in fit:
            return f"f0 = {fit['f0_MHz']:.4f} MHz, kappa = {fit['kappa_MHz']:.3f} MHz, Q_L = {fit['Q_L']:.0f}"
        return f"f0 = {fit['f0_MHz']:.4f} MHz ({fit['how']})"

    def markers(self, fit):
        return [fit["f0_MHz"]]

    def plot_title(self):
        return f"Resonator spectroscopy, gain {self.gain}"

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
class QubitSpectroscopy(_Sweep1D):
    """Two-tone spectroscopy -> qubit.f_ge. Lorentzian (peak or dip) fitted to ``fit_on``.
    Fit parameters (p0): f0, fwhm, A, offset."""
    NAME: ClassVar[str] = "QubitSpectroscopy"
    center_MHz: Optional[float] = None     # None: calibrated f_ge
    span_MHz: float = 10.0
    points: int = 101
    drive_gain: int = 500
    drive_length_us: float = 40.0          # long, saturating
    relax_delay_us: float = 0.0            # steady-state saturation: no need to wait for T1
    reps: int = 1000
    # analysis
    fit_on: QuantityList = "magnitude"
    show: Sequence[str] = ("magnitude", "phase")

    X_KEY: ClassVar[str] = "freq_MHz"
    X_LABEL: ClassVar[str] = "Qubit drive frequency (MHz)"
    EXTREMUM_OK: ClassVar[bool] = True

    def acquire(self, soc, soccfg, progress=True):
        c = self.cal.qubit.f_ge if self.center_MHz is None else self.center_MHz
        step = self.span_MHz / (self.points - 1)
        prog = QubitSpectroscopyProgram(soccfg, self, c - self.span_MHz / 2, step, self.points,
                                        self.drive_gain, self.drive_length_us, self.relax_delay_us)
        I, Q = _acquire_sweep(prog, soc, progress)
        return dict(freq_MHz=prog.freqs_MHz, I=I, Q=Q)

    def fit_model(self, x, y, quantity):
        return an.fit_lorentzian(x, y, self.p0)

    def model(self, fit, x):
        return an.lorentzian_curve(x, fit)

    def from_value(self, x0):
        return dict(f0_MHz=float(x0))

    def describe(self, fit):
        if "fwhm_MHz" in fit:
            return f"f_ge = {fit['f0_MHz']:.3f} MHz, FWHM = {fit['fwhm_MHz'] * 1e3:.0f} kHz"
        return f"f_ge = {fit['f0_MHz']:.3f} MHz ({fit['how']})"

    def markers(self, fit):
        return [fit["f0_MHz"]]

    def plot_title(self):
        return f"Two-tone (RO {self.cal.readout.f_res} MHz, drive gain {self.drive_gain})"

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
class LengthRabi(_Sweep1D):
    """Pulse length sweep at fixed gain -> pi / pi-2 pulse lengths at that gain.
    Fit parameters (p0): A, f (MHz), phi, tau (us), C. fit_range / value are in ns."""
    NAME: ClassVar[str] = "LengthRabi"
    gain: int = 5000
    start_us: float = 0.005
    step_us: float = 0.0017                # ~1 generator cycle
    expts: int = 250
    reps: int = 800
    update_pi_pulse: bool = True           # pi = (gain, t_pi), pi/2 = (gain, t_pi / 2)
    # analysis
    show: Sequence[str] = ALL_IQ

    X_KEY: ClassVar[str] = "length_us"
    X_LABEL: ClassVar[str] = "Pulse length (ns)"
    X_SCALE: ClassVar[float] = 1e3
    EXTREMUM_OK: ClassVar[bool] = True     # min / max of the first oscillation = pi length

    def acquire(self, soc, soccfg, progress=True):
        cycles, t_us = _length_sweep_cycles(soccfg, self.cal.hardware.qubit_ch,
                                            self.start_us, self.step_us, self.expts)
        I, Q = np.zeros(len(cycles)), np.zeros(len(cycles))
        for k, n in enumerate(tqdm(cycles, desc=self.NAME, disable=not progress)):
            I[k], Q[k] = _acquire_point(LengthRabiProgram(soccfg, self, int(n), self.gain), soc)
        return dict(length_us=t_us, length_cycles=cycles, I=I, Q=Q)

    def fit_model(self, x, y, quantity):
        return an.fit_rabi(x, y, self.p0)

    def model(self, fit, x):
        return an.damped_cosine(x, *fit["popt"])

    def from_value(self, x0):
        return dict(pi_length_us=float(x0), pi2_length_us=float(x0) / 2)

    def describe(self, fit):
        return f"pi = {fit['pi_length_us'] * 1e3:.1f} ns ({fit['how']})"

    def markers(self, fit):
        return [fit["pi_length_us"]]

    def plot_title(self):
        return f"Length Rabi, gain {self.gain}, f_ge {self.cal.qubit.f_ge} MHz"

    def updated_calibration(self, fit, cal):
        if not self.update_pi_pulse:
            return cal
        t_pi = round(float(fit["pi_length_us"]), 5)
        return cal.with_qubit(pi_gain=self.gain, pi_length_us=t_pi,
                              pi2_gain=self.gain, pi2_length_us=round(t_pi / 2, 5))


@dataclass
class AmplitudeRabi(_Sweep1D):
    """Gain sweep at fixed pulse length -> pi and pi/2 gains (both at that length).
    method="fit" (= "cosine"): C + A cos(a g + b g^2), parameters (p0) A, a, b, C;
    method="peak": parabola around the first extremum; "min"/"max"/"manual": pi gain directly
    (pi/2 = half of it)."""
    NAME: ClassVar[str] = "AmplitudeRabi"
    start_gain: int = 0
    step_gain: int = 200
    expts: int = 160
    pulse_length_us: Optional[float] = None    # None: calibrated pi_length_us
    reps: int = 200
    update_pi_pulse: bool = True
    # analysis
    show: Sequence[str] = ALL_IQ

    X_KEY: ClassVar[str] = "gain"
    X_LABEL: ClassVar[str] = "Qubit gain (DAC units)"
    EXTREMUM_OK: ClassVar[bool] = True
    FIT_METHODS: ClassVar[Tuple[str, ...]] = ("fit", "cosine", "peak")

    def length_us(self) -> float:
        return self.cal.qubit.pi_length_us if self.pulse_length_us is None else self.pulse_length_us

    def acquire(self, soc, soccfg, progress=True):
        cycles = soccfg.us2cycles(self.length_us(), gen_ch=self.cal.hardware.qubit_ch)
        prog = GainSweepProgram(soccfg, self, self.start_gain, self.step_gain, self.expts, cycles)
        I, Q = _acquire_sweep(prog, soc, progress)
        return dict(gain=prog.gains, I=I, Q=Q)

    def fit_model(self, x, y, quantity):
        return an.fit_power_rabi(x, y, "peak" if self.method == "peak" else "cosine", self.p0)

    def curve(self, fit, lo, hi):
        if fit.get("method") == "peak":
            gx = np.linspace(*fit["window"], 100)
            return gx, np.polyval(fit["parabola"], gx)
        gx = np.linspace(lo, hi, 1000)
        return gx, an.rabi_nonlinear(gx, *fit["popt"])

    def from_value(self, x0):
        return dict(pi_gain=float(x0), pi2_gain=float(x0) / 2)

    def describe(self, fit):
        return f"pi = {fit['pi_gain']:.0f}, pi/2 = {fit['pi2_gain']:.0f} ({fit.get('method', fit['how'])})"

    def markers(self, fit):
        return [fit["pi2_gain"], fit["pi_gain"]]

    def plot_title(self):
        return f"Amplitude Rabi @ {self.length_us() * 1e3:.0f} ns"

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
def _single_shot_update(cal: Calibration, fit: Dict[str, Any], **readout_changes) -> Calibration:
    return cal.with_readout(angle_rad=round(fit["angle_rad"], 6), threshold=round(fit["threshold"], 6),
                            fidelity=round(fit["fidelity"], 5), p_e_given_g=round(fit["p_e_given_g"], 5),
                            p_g_given_e=round(fit["p_g_given_e"], 5), **readout_changes)


def _ge_shots(exp: Experiment, soccfg, soc, progress: bool = False):
    Ig, Qg = _acquire_shots(StateProgram(soccfg, exp, excited=False), soc, progress)
    Ie, Qe = _acquire_shots(StateProgram(soccfg, exp, excited=True), soc, progress)
    return Ig, Qg, Ie, Qe


@dataclass
class SingleShot(Experiment):
    """Shots in |g> and |e> -> readout angle, threshold, fidelity and assignment errors."""
    NAME: ClassVar[str] = "SingleShot"
    reps: int = 5000                        # shots per state
    # analysis
    bins: int = 100

    def acquire(self, soc, soccfg, progress=True):
        Ig, Qg, Ie, Qe = _ge_shots(self, soccfg, soc, progress)
        return dict(Ig=Ig, Qg=Qg, Ie=Ie, Qe=Qe)

    def fit(self, data):
        return an.single_shot(data["Ig"], data["Qg"], data["Ie"], data["Qe"], bins=self.bins)

    def plot(self, data, fit):
        return [an.plot_single_shot(data["Ig"], data["Qg"], data["Ie"], data["Qe"], fit)] if fit else []

    def updated_calibration(self, fit, cal):
        return _single_shot_update(cal, fit)


@dataclass
class ReadoutGainLength(Experiment):
    """Single-shot fidelity on a grid of readout gain x readout length. The update writes the
    best gain and length together with that point's angle / threshold / fidelity."""
    NAME: ClassVar[str] = "ReadoutGainLength"
    gains: List[int] = field(default_factory=lambda: [200, 400, 600, 800, 1000, 1500, 2000, 3000])
    lengths_us: List[float] = field(default_factory=lambda: [1.0, 2.0, 3.0, 4.0, 6.0, 8.0])
    reps: int = 2000                        # shots per state per point
    # analysis
    bins: int = 100

    def acquire(self, soc, soccfg, progress=True):
        shape = (len(self.gains), len(self.lengths_us), self.reps)
        Ig, Qg, Ie, Qe = (np.zeros(shape) for _ in range(4))
        grid = [(i, j) for i in range(len(self.gains)) for j in range(len(self.lengths_us))]
        for i, j in tqdm(grid, desc=self.NAME, disable=not progress):
            point = self.sub(self.cal.with_readout(gain=int(self.gains[i]), length_us=float(self.lengths_us[j])))
            Ig[i, j], Qg[i, j], Ie[i, j], Qe[i, j] = _ge_shots(point, soccfg, soc)
        return dict(gains=np.asarray(self.gains), lengths_us=np.asarray(self.lengths_us),
                    Ig=Ig, Qg=Qg, Ie=Ie, Qe=Qe)

    def fit(self, data):
        ng, nl = data["Ig"].shape[:2]
        F = np.zeros((ng, nl))
        for i in range(ng):
            for j in range(nl):
                F[i, j] = an.single_shot(data["Ig"][i, j], data["Qg"][i, j], data["Ie"][i, j],
                                         data["Qe"][i, j], bins=self.bins)["fidelity"]
        i, j = np.unravel_index(int(np.argmax(F)), F.shape)
        best = an.single_shot(data["Ig"][i, j], data["Qg"][i, j], data["Ie"][i, j], data["Qe"][i, j],
                              bins=self.bins)
        best.pop("rotated")
        return dict(best_gain=int(data["gains"][i]), best_length_us=float(data["lengths_us"][j]),
                    best_fidelity=float(F[i, j]), fidelity=F, best=best)

    def plot(self, data, fit):
        if fit is None:
            return []
        return [an.plot_fidelity_map(data["gains"], data["lengths_us"], fit["fidelity"],
                                     (fit["best_gain"], fit["best_length_us"]),
                                     title=f"Readout fidelity, f_res {self.cal.readout.f_res} MHz | "
                                           f"best {fit['best_fidelity'] * 100:.1f}%")]

    def updated_calibration(self, fit, cal):
        return _single_shot_update(cal, fit["best"], gain=fit["best_gain"], length_us=fit["best_length_us"])


@dataclass
class ReadoutFrequency(Experiment):
    """Single-shot fidelity vs readout frequency. The update writes the best frequency together
    with that point's angle / threshold / fidelity."""
    NAME: ClassVar[str] = "ReadoutFrequency"
    center_MHz: Optional[float] = None      # None: calibrated f_res
    span_MHz: float = 1.0
    points: int = 21
    reps: int = 2000                        # shots per state per point
    # analysis
    bins: int = 100

    def acquire(self, soc, soccfg, progress=True):
        c = self.cal.readout.f_res if self.center_MHz is None else self.center_MHz
        freqs = np.linspace(c - self.span_MHz / 2, c + self.span_MHz / 2, self.points)
        Ig, Qg, Ie, Qe = (np.zeros((len(freqs), self.reps)) for _ in range(4))
        for k, f in enumerate(tqdm(freqs, desc=self.NAME, disable=not progress)):
            Ig[k], Qg[k], Ie[k], Qe[k] = _ge_shots(self.sub(self.cal.with_readout(f_res=float(f))), soccfg, soc)
        return dict(freq_MHz=freqs, Ig=Ig, Qg=Qg, Ie=Ie, Qe=Qe)

    def fit(self, data):
        fits = [an.single_shot(data["Ig"][k], data["Qg"][k], data["Ie"][k], data["Qe"][k], bins=self.bins)
                for k in range(len(data["freq_MHz"]))]
        F = np.array([f["fidelity"] for f in fits])
        k = int(np.argmax(F))
        best = fits[k]
        best.pop("rotated")
        return dict(best_freq_MHz=float(data["freq_MHz"][k]), best_fidelity=float(F[k]), fidelity=F, best=best)

    def plot(self, data, fit):
        if fit is None:
            return []
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(data["freq_MHz"], fit["fidelity"] * 100, "o-")
        ax.axvline(fit["best_freq_MHz"], ls="--", c="r",
                   label=f"best {fit['best_freq_MHz']:.4f} MHz ({fit['best_fidelity'] * 100:.1f}%)")
        ax.set_xlabel("Readout frequency (MHz)")
        ax.set_ylabel("Fidelity (%)")
        ax.set_title(f"Readout fidelity vs frequency (gain {self.cal.readout.gain}, "
                     f"{self.cal.readout.length_us} us)")
        ax.grid(alpha=0.4)
        ax.legend()
        fig.tight_layout()
        return [fig]

    def updated_calibration(self, fit, cal):
        return _single_shot_update(cal, fit["best"], f_res=round(fit["best_freq_MHz"], 4))


# --------------------------------------------------------------------------------------
# Coherence (after single shot): three ways to read the qubit state
# --------------------------------------------------------------------------------------
@dataclass
class _StateReadoutSweep(_Sweep1D):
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
    mitigate_readout: bool = False         # "threshold": undo readout errors (p_e_given_g, p_g_given_e)

    def _acquire_state_sweep(self, prog, soc, soccfg, progress, suffix: str = "",
                             references: Optional[bool] = None) -> Dict[str, Any]:
        if self.save_shots:
            I, Q, sI, sQ = _acquire_sweep_shots(prog, soc, progress)
            data: Dict[str, Any] = {"I" + suffix: I, "Q" + suffix: Q, "shots_I" + suffix: sI, "shots_Q" + suffix: sQ}
        else:
            I, Q = _acquire_sweep(prog, soc, progress)
            data = {"I" + suffix: I, "Q" + suffix: Q}
        if self.measure_references if references is None else references:
            data["ref_g"] = np.array(_acquire_point(StateProgram(soccfg, self, excited=False), soc))
            data["ref_e"] = np.array(_acquire_point(StateProgram(soccfg, self, excited=True), soc))
        return data

    def quantity(self, data, name, suffix=""):
        if name == "population":
            if "ref_g" not in data:
                raise ValueError("'population' needs the |g>/|e> references: measure with measure_references=True")
            return an.normalized_population(data["I" + suffix], data["Q" + suffix], data["ref_g"], data["ref_e"])
        if name == "threshold":
            ro = self.cal.readout
            if "shots_I" + suffix not in data:
                raise ValueError("'threshold' needs the single shots: measure with save_shots=True")
            if ro.threshold is None:
                raise ValueError("'threshold' needs a single-shot calibration (readout.threshold is None)")
            p = an.excited_population(data["shots_I" + suffix], data["shots_Q" + suffix],
                                      ro.angle_rad, ro.threshold).mean(axis=-1)
            return an.mitigate_population(p, ro.p_e_given_g, ro.p_g_given_e) if self.mitigate_readout else p
        return super().quantity(data, name, suffix)


@dataclass
class T1(_StateReadoutSweep):
    """pi pulse, wait, read out -> qubit.t1_us. Fit parameters (p0): A, T (us), C."""
    NAME: ClassVar[str] = "T1"
    start_us: float = 0.0
    step_us: float = 10.0
    expts: int = 50
    reps: int = 1000

    X_KEY: ClassVar[str] = "wait_us"
    X_LABEL: ClassVar[str] = "Delay (us)"

    def acquire(self, soc, soccfg, progress=True):
        prog = T1Program(soccfg, self, self.start_us, self.step_us, self.expts)
        return dict(wait_us=prog.wait_us, **self._acquire_state_sweep(prog, soc, soccfg, progress))

    def fit_model(self, x, y, quantity):
        return an.fit_exp_decay(x, y, self.p0)

    def model(self, fit, x):
        return an.exp_decay(x, *fit["popt"])

    def from_value(self, x0):
        return dict(T_us=float(x0))

    def describe(self, fit):
        err = f" +- {fit['T_err_us']:.1f}" if "T_err_us" in fit else ""
        return f"T1 = {fit['T_us']:.1f}{err} us ({fit['how']})"

    def plot_title(self):
        return "T1"

    def updated_calibration(self, fit, cal):
        return cal.with_qubit(t1_us=round(float(fit["T_us"]), 3))


@dataclass
class _FreeEvolution(_StateReadoutSweep):
    """Shared by Ramsey / HahnEcho / CPMG (see FreeEvolutionProgram). tau = total free evolution.
    Fit parameters (p0): A, T2 (us), f (MHz), phi, C, n (stretch=True)."""
    start_us: float = 0.0
    step_us: float = 0.4
    expts: int = 101
    detuning_MHz: float = 0.2              # artificial detuning (virtual Z on the last pi/2)
    pi_phase_deg: float = 90.0             # refocusing pulses about Y
    reps: int = 1000
    # analysis
    stretch: bool = False                  # fit the envelope exponent too

    X_KEY: ClassVar[str] = "tau_us"
    X_LABEL: ClassVar[str] = "Total free evolution tau (us)"

    def n_pi(self) -> int:
        raise NotImplementedError

    def acquire(self, soc, soccfg, progress=True):
        prog = FreeEvolutionProgram(soccfg, self, self.n_pi(), self.pi_phase_deg, self.detuning_MHz,
                                    self.start_us, self.step_us, self.expts)
        return dict(tau_us=prog.tau_us, **self._acquire_state_sweep(prog, soc, soccfg, progress))

    def fit_model(self, x, y, quantity):
        if self.detuning_MHz == 0:
            fit = an.fit_exp_decay(x, y, self.p0)
            return dict(T2_us=fit["T_us"], T2_err_us=fit["T_err_us"], fringe_MHz=0.0, popt=fit["popt"], model="exp")
        fit = an.fit_decaying_cosine(x, y, self.detuning_MHz, stretch=self.stretch, p0=self.p0)
        fit["model"] = "cos"
        fit["qubit_offset_MHz"] = abs(fit["fringe_MHz"] - self.detuning_MHz)   # sign is ambiguous
        return fit

    def model(self, fit, x):
        return an.exp_decay(x, *fit["popt"]) if fit["model"] == "exp" else an.decaying_cosine_curve(x, fit)

    def from_value(self, x0):
        return dict(T2_us=float(x0))

    def describe(self, fit):
        label = f"T2 = {fit['T2_us']:.2f}" + (f" +- {fit['T2_err_us']:.2f}" if "T2_err_us" in fit else "") + " us"
        if fit.get("model") == "cos":
            label += f", fringe {fit['fringe_MHz'] * 1e3:.0f} kHz"
        return label + f" ({fit['how']})"

    def plot_title(self):
        return f"{self.NAME} (N = {self.n_pi()}, detuning {self.detuning_MHz * 1e3:.0f} kHz)"


@dataclass
class Ramsey(_FreeEvolution):
    """pi/2 - tau - pi/2 -> qubit.t2_star_us. The fringe offset from the set detuning is the
    qubit frequency error, printed but not applied (its sign is ambiguous; RamseyFrequency
    measures it with a known sign)."""
    NAME: ClassVar[str] = "Ramsey"
    reps: int = 2000

    def n_pi(self) -> int:
        return 0

    def fit_model(self, x, y, quantity):
        fit = super().fit_model(x, y, quantity)
        if "qubit_offset_MHz" in fit:
            print(f"[Ramsey] fringe {fit['fringe_MHz'] * 1e3:.1f} kHz vs set {self.detuning_MHz * 1e3:.0f} kHz:"
                  f" qubit is {fit['qubit_offset_MHz'] * 1e3:.1f} kHz from f_ge (use RamseyFrequency for the sign)")
        return fit

    def updated_calibration(self, fit, cal):
        return cal.with_qubit(t2_star_us=round(float(fit["T2_us"]), 3))


@dataclass
class RamseyFrequency(_StateReadoutSweep):
    """Fine qubit frequency from two Ramsey measurements with the drive really detuned by
    +detuning and -detuning (no virtual Z). With the qubit at f_ge + delta the fringes are at
        f_plus = |detuning - delta|,   f_minus = |detuning + delta|
    so delta = (f_minus - f_plus) / 2, with a definite sign (valid while |delta| < detuning).
    -> qubit.f_ge. Fit parameters (p0): A, T2, f, phi, C."""
    NAME: ClassVar[str] = "RamseyFrequency"
    start_us: float = 0.0
    step_us: float = 0.2
    expts: int = 101
    detuning_MHz: float = 0.5              # drive detuning (keep > the expected frequency error)
    reps: int = 1000

    X_KEY: ClassVar[str] = "tau_us"
    X_LABEL: ClassVar[str] = "Ramsey delay tau (us)"
    SIDES: ClassVar[Dict[str, int]] = {"_plus": +1, "_minus": -1}

    def acquire(self, soc, soccfg, progress=True):
        data: Dict[str, Any] = {}
        f0 = self.cal.qubit.f_ge
        for suffix, sign in self.SIDES.items():
            detuned = self.sub(self.cal.with_qubit(f_ge=f0 + sign * self.detuning_MHz))
            prog = FreeEvolutionProgram(soccfg, detuned, 0, 0.0, 0.0, self.start_us, self.step_us, self.expts)
            data["tau_us"] = prog.tau_us
            data.update(self._acquire_state_sweep(prog, soc, soccfg, progress, suffix,
                                                  references=self.measure_references and sign < 0))
        return data

    def fit_quantities(self, data):
        if self.method != "fit":
            raise ValueError("RamseyFrequency only supports method='fit'")
        x = np.asarray(data["tau_us"], float)
        mask = self._mask(x)
        fits = {}
        for q in self.quantities():
            try:
                side = {s: an.fit_decaying_cosine(x[mask], self.quantity(data, q, s)[mask], self.detuning_MHz,
                                                  p0=self.p0) for s in self.SIDES}
            except Exception as err:                         # noqa: BLE001
                warnings.warn(f"[{self.NAME}] fit on {q} failed: {err!r}")
                continue
            f_plus, f_minus = side["_plus"]["fringe_MHz"], side["_minus"]["fringe_MHz"]
            delta = (f_minus - f_plus) / 2
            fit = dict(delta_MHz=float(delta), f_ge_MHz=float(self.cal.qubit.f_ge + delta),
                       f_plus_MHz=float(f_plus), f_minus_MHz=float(f_minus),
                       consistency_MHz=float(f_plus + f_minus - 2 * self.detuning_MHz),
                       T2_star_us=float(np.mean([side[s]["T2_us"] for s in side])),
                       popt_plus=side["_plus"]["popt"], popt_minus=side["_minus"]["popt"],
                       how="fit", fit_on=q, x_range=[float(x[mask].min()), float(x[mask].max())])
            if abs(fit["consistency_MHz"]) > 0.2 * self.detuning_MHz:
                warnings.warn(f"[{self.NAME}] f_plus + f_minus differs from 2*detuning by "
                              f"{fit['consistency_MHz'] * 1e3:.0f} kHz: |error| may exceed the detuning, "
                              f"rerun with a larger detuning_MHz")
            fits[q] = fit
        return fits

    def plot_all(self, data, fits):
        names = list(dict.fromkeys([*self.show, *self.quantities()]))
        fig, axs = plt.subplots(len(names), 1, figsize=(10, 1.2 + 2.8 * len(names)), sharex=True, squeeze=False)
        t = np.asarray(data["tau_us"], float)
        for ax, q in zip(axs[:, 0], names):
            for (suffix, sign), color in zip(self.SIDES.items(), ("tab:blue", "tab:green")):
                ax.plot(t, self.quantity(data, q, suffix), "o-", ms=3, lw=0.8, color=color,
                        label=f"drive {'+' if sign > 0 else '-'}{self.detuning_MHz * 1e3:.0f} kHz")
                fit = fits.get(q)
                if fit:
                    tt = np.linspace(*fit["x_range"], 1500)
                    ax.plot(tt, an.decaying_cosine_curve(tt, {"popt": fit["popt" + suffix]}), "-", color="r", lw=1.2)
            if fits.get(q):
                f = fits[q]
                ax.set_title(f"{q}: delta = {f['delta_MHz'] * 1e3:+.1f} kHz -> f_ge = {f['f_ge_MHz']:.4f} MHz", fontsize=10)
            if self.fit_range is not None:
                ax.axvspan(*self.fit_range, color="tab:orange", alpha=0.12)
            ax.set_ylabel(an.QUANTITY_LABELS[q])
            ax.grid(alpha=0.4)
            ax.legend(fontsize=9)
        axs[-1, 0].set_xlabel(self.X_LABEL)
        fig.suptitle(f"Ramsey frequency calibration (f_ge {self.cal.qubit.f_ge} MHz)")
        fig.tight_layout()
        return [fig]

    def updated_calibration(self, fit, cal):
        return cal.with_qubit(f_ge=round(float(fit["f_ge_MHz"]), 4))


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
MAGIC_STATE = tuple(np.ones(3) / np.sqrt(3))          # Bloch vector (1, 1, 1)/sqrt(3)


@dataclass
class StateTomography(Experiment):
    """Single-qubit state tomography (records every shot's I, Q and |g>/|e> references).

    The state is prepared with one rotation of |0>: give ``target_bloch`` (e.g. (1, 0, 0) for
    +x, MAGIC_STATE) or the rotation directly (prep_angle_deg about the equatorial axis at
    prep_phase_deg: 0 = X, 90 = Y). 90 and 180 deg use the calibrated pi/2 and pi pulses,
    other angles scale the pi gain linearly. Then each of z, x (pi/2 about Y first) and
    y (pi/2 about X first) is read out:
        <z> = 1 - 2 P_e(z),  <x> = 2 P_e(x) - 1,  <y> = 1 - 2 P_e(y)

    fit_on: "threshold" (single-shot threshold) and/or "population" (averaged IQ normalised
    between the |g> and |e> references, no threshold needed).
    """
    NAME: ClassVar[str] = "StateTomography"
    target_bloch: Optional[Sequence[float]] = None   # sets the preparation (overrides prep_*)
    prep_angle_deg: float = 90.0
    prep_phase_deg: float = 0.0
    x_phase_deg: float = 90.0               # phase of the pi/2 that maps x -> z
    y_phase_deg: float = 0.0                # phase of the pi/2 that maps y -> z
    measure_references: bool = True
    reps: int = 2000                        # shots per basis
    # analysis
    fit_on: QuantityList = "threshold"
    mitigate_readout: bool = True           # "threshold": correct with p_e_given_g / p_g_given_e

    SIGNS: ClassVar[Dict[str, int]] = {"z": -1, "x": +1, "y": -1}   # <s> = SIGNS[s] * (2 P_e - 1)

    def rotation(self) -> Tuple[float, float]:
        if self.target_bloch is not None:
            return an.rotation_for_bloch(self.target_bloch)
        return float(self.prep_angle_deg), float(self.prep_phase_deg)

    def expected_bloch(self) -> np.ndarray:
        return an.bloch_from_rotation(*self.rotation())

    def prep_pulse(self) -> Optional[Tuple[int, float, float]]:
        """(gain, length_us, phase_deg) of the preparation pulse, None for |0>."""
        angle, phase = self.rotation()
        q = self.cal.qubit
        if angle < 1e-6:
            return None
        if abs(angle - 90) < 1e-6:
            return q.pi2_gain, q.pi2_length_us, phase
        if abs(angle - 180) < 1e-6:
            return q.pi_gain, q.pi_length_us, phase
        gain = int(round(q.pi_gain * angle / 180))
        if gain > MAX_GAIN:
            raise ValueError(f"rotation of {angle:.1f} deg needs gain {gain} > {MAX_GAIN}")
        return gain, q.pi_length_us, phase

    def acquire(self, soc, soccfg, progress=True):
        data: Dict[str, Any] = {}
        for basis in tqdm("zxy", desc=self.NAME, disable=not progress):
            data[f"I_{basis}"], data[f"Q_{basis}"] = _acquire_shots(TomographyProgram(soccfg, self, basis), soc)
        if self.measure_references:
            data["ref_g"] = np.array(_acquire_point(StateProgram(soccfg, self, excited=False), soc))
            data["ref_e"] = np.array(_acquire_point(StateProgram(soccfg, self, excited=True), soc))
        return data

    def _p_excited(self, data, basis: str, mode: str) -> float:
        ro = self.cal.readout
        I, Q = data[f"I_{basis}"], data[f"Q_{basis}"]
        if mode == "threshold":
            if ro.threshold is None:
                raise ValueError("'threshold' needs a single-shot calibration (readout.threshold is None)")
            p = an.excited_population(I, Q, ro.angle_rad, ro.threshold).mean()
            return float(an.mitigate_population(p, ro.p_e_given_g, ro.p_g_given_e)) if self.mitigate_readout else float(p)
        if mode == "population":
            if "ref_g" not in data:
                raise ValueError("'population' needs the |g>/|e> references: measure with measure_references=True")
            return float(an.normalized_population(np.mean(I), np.mean(Q), data["ref_g"], data["ref_e"]))
        raise ValueError("fit_on must be 'threshold' and/or 'population'")

    def fit_quantities(self, data):
        names = [self.fit_on] if isinstance(self.fit_on, str) else list(self.fit_on)
        target = self.expected_bloch()
        fits = {}
        for mode in names:
            try:
                out: Dict[str, Any] = {"fit_on": mode}
                for basis in "zxy":
                    p = self._p_excited(data, basis, mode)
                    out[f"P_e_{basis}"] = p
                    out[basis] = self.SIGNS[basis] * (2 * p - 1)
            except Exception as err:                         # noqa: BLE001
                warnings.warn(f"[{self.NAME}] {mode} failed: {err!r}")
                continue
            r = np.array([out["x"], out["y"], out["z"]])
            length = float(np.linalg.norm(r))
            r_phys = r / max(length, 1.0)          # noise can push |r| past 1: scale back onto the sphere
            out.update(bloch=r, length=length, bloch_physical=r_phys, target=target,
                       purity=float((1 + r_phys @ r_phys) / 2),
                       state_fidelity=float((1 + r_phys @ target) / 2))
            fits[mode] = out
        return fits

    def plot_all(self, data, fits):
        if not fits:
            return []
        angle, phase = self.rotation()
        summary = ", ".join(f"{m}: F = {f['state_fidelity']:.3f}" for m, f in fits.items())
        return [an.plot_bloch({m: f["bloch"] for m, f in fits.items()}, self.expected_bloch(),
                              title=f"Tomography, prep {angle:.1f} deg about {phase:.0f} deg | {summary}")]


# ======================================================================================
# Dissipation engineering: two-photon pumping |g,0> -> |e,0> and dissipator |e,0> -> |g,0>
# (theory and fits: dissipation_model.py)
# ======================================================================================
@dataclass
class _TwoPhoton(_StateReadoutSweep):
    """Shared settings of the two-photon experiments (see TwoPhotonProgram).

    process      "pump" (|g,0> -> |e,1> -> |e,0>) or "diss" (pi pulse, |e,0> -> |g,1> -> |g,0>)
    delta_MHz    detuning of the two drives: cavity at f_cav - delta, qubit at f_qubit + delta + eps
    f_cav_MHz    dressed cavity frequency (pump: qubit in g, diss: qubit in e); None = readout f_res
    f_qubit_MHz  qubit frequency used for the drive (diss: with one photon); None = calibrated f_ge
    qubit_phase_deg  None = 0 (pump) / 180 (diss)
    drive_pulse  envelope of both drives (default: flat top with Gaussian edges; PulseShape.square() for square)
    t1_us        T1 for the models; None = calibrated qubit.t1_us
    Every run records the averaged I/Q, every shot and |g>/|e> references, so fit_on can be
    "I", "Q", "magnitude", "phase", "population" or "threshold" (as for T1 / Ramsey).
    """
    process: str = "pump"
    delta_MHz: float = 10.0
    f_cav_MHz: Optional[float] = None
    cav_gain: int = 3000
    f_qubit_MHz: Optional[float] = None
    qubit_gain: int = 10000
    qubit_phase_deg: Optional[float] = None
    drive_pulse: PulseShape = field(default_factory=PulseShape.gaussian)
    wait_decay_us: float = 0.0
    relax_delay_us: Optional[float] = None       # None = calibrated relax delay
    reps: int = 500
    # analysis
    t1_us: Optional[float] = None

    def __post_init__(self):
        if self.process not in ("pump", "diss"):
            raise ValueError("process must be 'pump' or 'diss'")

    def cavity_base_MHz(self) -> float:
        return self.cal.readout.f_res if self.f_cav_MHz is None else self.f_cav_MHz

    def qubit_base_MHz(self) -> float:
        return self.cal.qubit.f_ge if self.f_qubit_MHz is None else self.f_qubit_MHz

    def qubit_drive_phase(self) -> float:
        if self.qubit_phase_deg is not None:
            return self.qubit_phase_deg
        return 0.0 if self.process == "pump" else 180.0

    def expected_eps0(self) -> float:
        """Resonance without Stark shifts: 0 (pump) or -2 delta (diss)."""
        return 0.0 if self.process == "pump" else -2 * self.delta_MHz

    def gamma1(self) -> float:
        t1 = self.t1_us if self.t1_us is not None else self.cal.qubit.t1_us
        if t1 is None:
            raise ValueError("no T1: run T1 (qubit.t1_us) or pass t1_us=...")
        return 1.0 / t1

    def describe_drives(self) -> str:
        return (f"{self.process}, delta {self.delta_MHz} MHz, cav {self.cavity_base_MHz() - self.delta_MHz:.3f} MHz "
                f"@ {self.cav_gain}, qubit gain {self.qubit_gain}, {self.drive_pulse.label()}")

    def _program(self, soccfg, eps_values, drive_length_us, exp=None):
        eps_values = np.atleast_1d(np.asarray(eps_values, float))
        step = float(eps_values[1] - eps_values[0]) if eps_values.size > 1 else 0.0
        return TwoPhotonProgram(soccfg, exp or self, float(eps_values[0]), step, eps_values.size, drive_length_us)

    def _references(self, soc, soccfg) -> Dict[str, Any]:
        if not self.measure_references:
            return {}
        return dict(ref_g=np.array(_acquire_point(StateProgram(soccfg, self, excited=False), soc)),
                    ref_e=np.array(_acquire_point(StateProgram(soccfg, self, excited=True), soc)))

    def _run(self, prog, soc, progress) -> Dict[str, np.ndarray]:
        if self.save_shots:
            I, Q, sI, sQ = _acquire_sweep_shots(prog, soc, progress)
            return dict(I=I, Q=Q, shots_I=sI, shots_Q=sQ)
        I, Q = _acquire_sweep(prog, soc, progress)
        return dict(I=I, Q=Q)

    def _scale_for(self, quantity: str) -> Dict[str, float]:
        """Readout scale for the model: P_e directly for population / threshold."""
        return {"I_off": 0.0, "I_scale": 1.0} if quantity in ("population", "threshold") else {}


@dataclass
class TwoPhotonSpectroscopy(_TwoPhoton):
    """P_e vs epsilon at a fixed drive length (epsilon swept in the tProc). Lorentzian fit
    (sloped background by default) -> eps0. With long drives the width is saturation-broadened,
    not kappa (see TwoPhotonMap). Does not change the calibration."""
    NAME: ClassVar[str] = "TwoPhotonSpectroscopy"
    eps_start_MHz: float = -10.0
    eps_stop_MHz: float = 0.0
    points: int = 101
    drive_length_us: float = 20.0
    # analysis
    sloped_background: bool = True

    X_KEY: ClassVar[str] = "eps_MHz"
    X_LABEL: ClassVar[str] = "epsilon (MHz)"
    EXTREMUM_OK: ClassVar[bool] = True

    def acquire(self, soc, soccfg, progress=True):
        prog = self._program(soccfg, np.linspace(self.eps_start_MHz, self.eps_stop_MHz, self.points),
                             self.drive_length_us)
        return dict(eps_MHz=prog.eps_MHz, **self._run(prog, soc, progress), **self._references(soc, soccfg))

    def fit_model(self, x, y, quantity):
        return an.fit_lorentzian(x, y, self.p0, sloped=self.sloped_background)

    def model(self, fit, x):
        return an.lorentzian_curve(x, fit)

    def from_value(self, x0):
        return dict(f0_MHz=float(x0))

    def describe(self, fit):
        if "fwhm_MHz" in fit:
            return f"eps0 = {fit['f0_MHz']:.3f} MHz, FWHM = {fit['fwhm_MHz']:.3f} MHz"
        return f"eps0 = {fit['f0_MHz']:.3f} MHz ({fit['how']})"

    def markers(self, fit):
        return [fit["f0_MHz"]]

    def plot_title(self):
        return f"Two-photon spectroscopy ({self.describe_drives()}, T = {self.drive_length_us} us)"


@dataclass
class TwoPhotonTimeDomain(_TwoPhoton):
    """P_e vs drive length at a fixed epsilon (one program per length). Exponential fit ->
    Gamma_eff, and Gamma_drive = Gamma_eff - 1/T1 if T1 is known. Does not change the calibration."""
    NAME: ClassVar[str] = "TwoPhotonTimeDomain"
    eps_MHz: float = -3.0
    length_start_us: float = 0.1
    length_stop_us: float = 50.0
    points: int = 101

    X_KEY: ClassVar[str] = "drive_us"
    X_LABEL: ClassVar[str] = "drive length (us)"

    def acquire(self, soc, soccfg, progress=True):
        lengths = np.linspace(self.length_start_us, self.length_stop_us, self.points)
        rows = [self._run(self._program(soccfg, [self.eps_MHz], L), soc, progress=False)
                for L in tqdm(lengths, desc=self.NAME, disable=not progress)]
        data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        return dict(drive_us=lengths, eps_MHz=np.array([self.eps_MHz]), **data, **self._references(soc, soccfg))

    def fit_model(self, x, y, quantity):
        fit = an.fit_exp_decay(x, y, self.p0)
        fit["Gamma_eff"] = 1.0 / fit["T_us"]
        fit["Gamma_eff_err"] = fit["T_err_us"] / fit["T_us"] ** 2
        try:
            fit["Gamma_drive"] = fit["Gamma_eff"] - self.gamma1()
        except ValueError:
            pass
        return fit

    def model(self, fit, x):
        return an.exp_decay(x, *fit["popt"])

    def describe(self, fit):
        extra = f", Gamma_drive = {fit['Gamma_drive']:.4f}/us" if "Gamma_drive" in fit else ""
        return f"T_eff = {fit['T_us']:.2f} +- {fit['T_err_us']:.2f} us (Gamma_eff = {fit['Gamma_eff']:.4f}/us{extra})"

    def plot_title(self):
        return f"Two-photon time domain ({self.describe_drives()}, eps = {self.eps_MHz} MHz)"


@dataclass
class TwoPhotonMap(_TwoPhoton):
    """P_e on an epsilon x drive-length grid, fitted globally with one (eps0, g, kappa) by the
    master-equation model, plus the rate spectrum Gamma_eff(eps) from the trace at each epsilon
    (a Lorentzian of FWHM kappa/2pi). The main test of the model. Does not change the calibration.

    fit_on  one quantity ("population" / "threshold" fix the readout scale to P_e)
    model   "lindblad" (master equation) or "analytic" (rate model)
    fixed   parameters to hold, e.g. {"kappa_MHz": 0.5}
    """
    NAME: ClassVar[str] = "TwoPhotonMap"
    eps_center_MHz: Optional[float] = None       # None: 0 (pump) or -2 delta (diss)
    eps_half_span_MHz: float = 2.5
    eps_points: int = 41
    drive_lengths_us: List[float] = field(default_factory=lambda: [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24])
    # analysis
    model: str = "lindblad"
    fixed: Optional[Dict[str, float]] = None
    rate_spectrum: bool = True

    def eps_values(self) -> np.ndarray:
        c = self.expected_eps0() if self.eps_center_MHz is None else self.eps_center_MHz
        return np.linspace(c - self.eps_half_span_MHz, c + self.eps_half_span_MHz, self.eps_points)

    def acquire(self, soc, soccfg, progress=True):
        eps = self.eps_values()
        cols, played = [], None
        for L in tqdm(self.drive_lengths_us, desc=self.NAME, disable=not progress):
            prog = self._program(soccfg, eps, L)
            played = prog.eps_MHz
            cols.append(self._run(prog, soc, progress=False))
        data = {k: np.stack([c[k] for c in cols], axis=1) for k in cols[0]}     # [n_eps, n_T, ...]
        return dict(eps_MHz=played, drive_us=np.asarray(self.drive_lengths_us, float), **data,
                    **self._references(soc, soccfg))

    def _fit_one(self, data, quantity):
        import dissipation_model as dm
        y = self.quantity(data, quantity)
        ds = dm.make_dataset(data["eps_MHz"], data["drive_us"], y, self.process)
        fixed = {**self._scale_for(quantity), **(self.fixed or {})}
        res = dm.fit_eps_model_auto([ds], self.gamma1(), pulse=self.drive_pulse, fixed=fixed, method=self.model)
        dm.print_fit(res, f"{self.NAME} [{quantity}]")
        fit: Dict[str, Any] = {**dm.fit_summary(res), "fit_on": quantity, "model_map": res["surface"](0), "_res": res}
        if self.process == "diss":
            fit["stark_offset_MHz"] = fit["eps0"] + 2 * self.delta_MHz          # s_q - s_c
        if self.rate_spectrum:
            v = res["values"]
            P = (y - v["I_off"]) / v["I_scale"]
            rs = dm.rate_spectrum(data["eps_MHz"], data["drive_us"], P, self.gamma1(), v["kappa_MHz"],
                                  self.process, self.drive_pulse)
            fit["Gamma_eff"], fit["Gamma_eff_err"], fit["_rates"] = rs["Gamma_eff"], rs["Gamma_err"], rs
            if "kappa_MHz" in rs:
                fit["kappa_from_rates_MHz"], fit["kappa_from_rates_err_MHz"] = rs["kappa_MHz"], rs["kappa_err_MHz"]
        return fit

    def fit_quantities(self, data):
        fits = {}
        for q in self.quantities():
            try:
                fits[q] = self._fit_one(data, q)
            except Exception as err:                         # noqa: BLE001
                warnings.warn(f"[{self.NAME}] fit on {q} failed: {err!r}")
        return fits

    def plot_all(self, data, fits):
        import dissipation_model as dm
        figs = []
        for q in self.quantities():
            y = self.quantity(data, q)
            fit = fits.get(q)
            if fit is None:
                fig, ax = plt.subplots(figsize=(8, 5))
                pcm = ax.pcolormesh(np.arange(len(data["drive_us"])), data["eps_MHz"], y, shading="nearest")
                fig.colorbar(pcm, ax=ax, label=an.QUANTITY_LABELS[q])
                ax.set_xticks(np.arange(len(data["drive_us"])), [f"{t:g}" for t in data["drive_us"]], rotation=60)
                ax.set_xlabel("drive length (us)"); ax.set_ylabel("epsilon (MHz)")
                ax.set_title(f"{self.NAME} ({self.process}) - fit failed")
                figs.append(fig)
                continue
            res = fit["_res"]
            figs.append(dm.plot_map(data["eps_MHz"], data["drive_us"], y, fit["model_map"], zlabel=an.QUANTITY_LABELS[q],
                                    title=f"{self.process} map [{q}] | eps0 = {fit['eps0']:.3f} MHz, g/2pi = "
                                          f"{fit['g_MHz'] * 1e3:.1f} kHz, kappa/2pi = {fit['kappa_MHz']:.3f} MHz"))
            figs.append(dm.plot_fit(res, f"{self.process}: spectra at every drive length, one parameter set",
                                    ylabel=an.QUANTITY_LABELS[q]))
            if "_rates" in fit:
                figs.append(dm.plot_rate_spectrum(fit["_rates"], res, f"Rate spectrum ({self.process}, {q})"))
        return figs


@dataclass
class TwoPhotonGainSweep(_TwoPhoton):
    """Pump/dissipator spectra at several qubit-drive gains (fixed drive length). The model predicts
    g ~ gain, Gamma_peak ~ gain^2 and eps0 = eps_b + c gain^2 (Stark shift), kappa independent of gain.
    One drive length cannot separate g and kappa: fix kappa (``kappa_MHz``, e.g. from TwoPhotonMap)
    and the readout scale (fit_on "population"/"threshold", or I_off / I_scale for raw quantities).
    Does not change the calibration."""
    NAME: ClassVar[str] = "TwoPhotonGainSweep"
    qubit_gains: List[int] = field(default_factory=lambda: [4000, 8000, 12000, 16000])
    eps_center_MHz: Optional[float] = None       # None: 0 (pump) or -2 delta (diss)
    eps_half_span_MHz: float = 4.0
    eps_points: int = 61
    drive_length_us: float = 4.0
    # analysis
    model: str = "lindblad"
    kappa_MHz: Optional[float] = None
    I_off: Optional[float] = None
    I_scale: Optional[float] = None

    def eps_values(self) -> np.ndarray:
        c = self.expected_eps0() if self.eps_center_MHz is None else self.eps_center_MHz
        return np.linspace(c - self.eps_half_span_MHz, c + self.eps_half_span_MHz, self.eps_points)

    def acquire(self, soc, soccfg, progress=True):
        eps = self.eps_values()
        rows, played = [], None
        for g in tqdm(self.qubit_gains, desc=self.NAME, disable=not progress):
            prog = self._program(soccfg, eps, self.drive_length_us, exp=replace(self, qubit_gain=int(g)))
            played = prog.eps_MHz
            rows.append(self._run(prog, soc, progress=False))
        data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}               # [n_gain, n_eps, ...]
        return dict(qubit_gain=np.asarray(self.qubit_gains), eps_MHz=played, **data,
                    **self._references(soc, soccfg))

    def _fit_one(self, data, quantity):
        import dissipation_model as dm
        y = self.quantity(data, quantity)
        fixed = self._scale_for(quantity)
        if self.I_off is not None and self.I_scale is not None:
            fixed = {"I_off": self.I_off, "I_scale": self.I_scale}
        if self.kappa_MHz is not None:
            fixed["kappa_MHz"] = self.kappa_MHz
        if "I_scale" not in fixed or "kappa_MHz" not in fixed:
            warnings.warn(f"[{self.NAME}] kappa and/or the readout scale are free: g and kappa are not well "
                          f"separated by one drive length")
        gains = np.asarray(data["qubit_gain"], float)
        rows, fits_k = [], []
        for k, gq in enumerate(gains):
            ds = dm.make_dataset(data["eps_MHz"], [self.drive_length_us], y[k], self.process)
            try:
                r = dm.fit_eps_model_auto([ds], self.gamma1(), pulse=self.drive_pulse, fixed=fixed, method=self.model)
            except Exception as err:                         # noqa: BLE001
                print(f"  gain {gq:.0f}: fit failed ({err})")
                fits_k.append(None)
                continue
            v, e = r["values"], r["errors"]
            rows.append((gq, v["eps0"], e["eps0"], v["g_MHz"], e["g_MHz"], v["kappa_MHz"], e["kappa_MHz"], v["Gamma_peak"]))
            fits_k.append(r)
        if len(rows) < 2:
            raise RuntimeError("fewer than two gains could be fitted")
        gq, e0, e0e, gg, gge, kk, kke, Gp = (np.array(c) for c in zip(*rows))
        c, b = np.polyfit(gq ** 2, e0, 1, w=1 / np.maximum(e0e, 1e-6))
        w = 1 / np.maximum(gge, 1e-9) ** 2
        m_g = float(np.sum(w * gg * gq) / np.sum(w * gq ** 2))
        return dict(fit_on=quantity, qubit_gain=gq, eps0=e0, eps0_err=e0e, g_MHz=gg, g_err=gge, kappa_MHz=kk,
                    kappa_err=kke, Gamma_peak=Gp, eps_b_MHz=float(b), stark_coeff_per_gain2=float(c),
                    g_per_gain_MHz=m_g, _fits=fits_k, _y=y)

    def fit_quantities(self, data):
        fits = {}
        for q in self.quantities():
            try:
                fits[q] = self._fit_one(data, q)
            except Exception as err:                         # noqa: BLE001
                warnings.warn(f"[{self.NAME}] fit on {q} failed: {err!r}")
        return fits

    def plot_all(self, data, fits):
        figs = []
        eps = data["eps_MHz"]
        for q in self.quantities():
            y, fit = self.quantity(data, q), fits.get(q)
            fig, axs = plt.subplots(1, 4 if fit else 1, figsize=(22 if fit else 8, 4.6), squeeze=False)
            axs = axs[0]
            fine_eps = np.linspace(eps.min(), eps.max(), 400)
            for k, gq in enumerate(data["qubit_gain"]):
                col = plt.cm.plasma(k / max(1, len(data["qubit_gain"])))
                axs[0].plot(eps, y[k], "o", ms=3, color=col, label=f"gain {gq}")
                r = fit["_fits"][k] if fit else None
                if r is not None:
                    d = dict(r["datasets"][0], eps=fine_eps)
                    axs[0].plot(fine_eps, r["surface"](0, d)[:, 0], "-", color=col)
            axs[0].set_xlabel("epsilon (MHz)"); axs[0].set_ylabel(an.QUANTITY_LABELS[q])
            axs[0].set_title(f"{self.process} spectra vs qubit gain (T = {self.drive_length_us} us)")
            axs[0].legend(fontsize=8)
            if fit:
                gq = fit["qubit_gain"]
                xs = np.linspace(0, gq.max() ** 2, 100)
                axs[1].errorbar(gq ** 2 / 1e8, fit["eps0"], fit["eps0_err"], fmt="o")
                axs[1].plot(xs / 1e8, fit["eps_b_MHz"] + fit["stark_coeff_per_gain2"] * xs, "r-",
                            label=f"eps0 = {fit['eps_b_MHz']:.3f} + {fit['stark_coeff_per_gain2'] * 1e8:.4f} (gain/1e4)^2")
                axs[1].set_xlabel("(qubit gain)^2 / 1e8"); axs[1].set_ylabel("eps0 (MHz)"); axs[1].set_title("Stark shift")
                axs[2].errorbar(gq, fit["g_MHz"] * 1e3, fit["g_err"] * 1e3, fmt="o")
                axs[2].plot([0, gq.max()], [0, fit["g_per_gain_MHz"] * gq.max() * 1e3], "r-", label="g ~ gain")
                axs[2].set_xlabel("qubit gain"); axs[2].set_ylabel("g/2pi (kHz)"); axs[2].set_title("Effective coupling")
                axs[3].errorbar(gq, fit["kappa_MHz"], fit["kappa_err"], fmt="o")
                axs[3].set_xlabel("qubit gain"); axs[3].set_ylabel("kappa/2pi (MHz)")
                axs[3].set_title("kappa (fixed)" if self.kappa_MHz is not None else "kappa should not depend on gain")
                for ax in axs[1:]:
                    ax.legend(fontsize=8) if ax.get_legend_handles_labels()[0] else None
            for ax in axs:
                ax.grid(alpha=0.3)
            fig.tight_layout()
            figs.append(fig)
        return figs
