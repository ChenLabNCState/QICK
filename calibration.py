"""
Device calibration: typed parameter groups + the on-disk store.

Every calibrated number lives in one of three dataclasses:

    Hardware  - channel wiring (rarely changes)
    Readout   - resonator / measurement parameters
    Qubit     - drive frequency, pi / pi-2 pulses, coherence times

bundled together in a ``Calibration``.  Experiments receive a ``Calibration`` and read
attributes (``cal.readout.f_res``), never string keys.

On disk, one folder per qubit (``calibrations/Q1/``, ``calibrations/Q2/``, ...):

    latest_calibration.json     always the most recent value of every parameter.
                                Overwritten each time a calibration experiment finishes.
    calibration_history.jsonl   optional append-only log, one JSON object per line:
                                timestamp, source experiment, what changed (old -> new),
                                path to the raw data, and a full snapshot of the calibration.

This module only uses the standard library so it can be imported on a laptop
(e.g. to look through the history) without qick / numpy installed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
CAL_DIR = ROOT / "calibrations"


# --------------------------------------------------------------------------------------
# Parameter groups
# --------------------------------------------------------------------------------------
@dataclass
class Hardware:
    """RFSoC4x2 wiring. Generator channel 0 = DAC_B, 1 = DAC_A."""
    res_ch: int = 1        # DAC driving the readout resonator (DAC_A)
    qubit_ch: int = 0      # DAC driving the qubit (DAC_B)
    ro_ch: int = 1         # ADC readout channel (ADC_C; ADC_D = ch 0 is broken)


@dataclass
class Readout:
    f_res: float = 6642.35            # MHz, readout tone frequency
    gain: int = 600                   # DAC units
    length_us: float = 3.5            # readout pulse length = ADC window
    adc_trig_offset_us: float = 0.5   # delay from pulse start to ADC trigger (was 200 tProc ticks)
    phase_deg: float = 0.0            # DAC phase of the readout pulse (normally left at 0)
    # Single-shot discrimination (set by the SingleShot experiment). The angle uses qick's
    # convention: rotated_I = I*cos(angle) + Q*sin(angle), so it can be passed directly to
    # prog.acquire(soc, angle=..., threshold=...). The excited state reads ABOVE the threshold.
    angle_rad: float = 0.0
    threshold: Optional[float] = None
    fidelity: Optional[float] = None
    p_e_given_g: Optional[float] = None   # prob. a prepared |g> is read as e
    p_g_given_e: Optional[float] = None   # prob. a prepared |e> is read as g


@dataclass
class Qubit:
    f_ge: float = 4476.6              # MHz
    pi_gain: int = 20000
    pi_length_us: float = 0.115
    pi2_gain: int = 10000
    pi2_length_us: float = 0.115
    relax_delay_us: float = 1000.0    # wait between shots, should be >= 5*T1
    t1_us: Optional[float] = None
    t2_star_us: Optional[float] = None
    t2_echo_us: Optional[float] = None


@dataclass
class Calibration:
    qubit_name: str = "Q1"
    hardware: Hardware = field(default_factory=Hardware)
    readout: Readout = field(default_factory=Readout)
    qubit: Qubit = field(default_factory=Qubit)

    # ---- convenience copies with one group changed --------------------------------------
    def with_readout(self, **changes) -> "Calibration":
        """Copy with some readout fields changed, e.g. cal.with_readout(gain=800)."""
        return replace(self, readout=replace(self.readout, **changes))

    def with_qubit(self, **changes) -> "Calibration":
        return replace(self, qubit=replace(self.qubit, **changes))

    def with_hardware(self, **changes) -> "Calibration":
        return replace(self, hardware=replace(self.hardware, **changes))

    # ---- (de)serialisation ---------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Calibration":
        """Build from a dict. Unknown keys are ignored and missing keys take the defaults,
        so old files keep loading after fields are added or removed."""
        def build(group_cls, values):
            known = {f.name for f in fields(group_cls)}
            return group_cls(**{k: v for k, v in (values or {}).items() if k in known})
        return cls(qubit_name=d.get("qubit_name", "Q1"),
                   hardware=build(Hardware, d.get("hardware")),
                   readout=build(Readout, d.get("readout")),
                   qubit=build(Qubit, d.get("qubit")))

    def flat(self) -> Dict[str, Any]:
        """{'readout.f_res': 6642.35, ...}: used to log what changed."""
        out = {"qubit_name": self.qubit_name}
        for group in ("hardware", "readout", "qubit"):
            for k, v in asdict(getattr(self, group)).items():
                out[f"{group}.{k}"] = v
        return out

    def summary(self) -> str:
        lines = [f"Calibration for {self.qubit_name}"]
        for group in ("hardware", "readout", "qubit"):
            lines.append(f"  [{group}]")
            for k, v in asdict(getattr(self, group)).items():
                lines.append(f"    {k:<20} {v}")
        return "\n".join(lines)


def diff(old: Optional[Calibration], new: Calibration) -> Dict[str, List[Any]]:
    """{'qubit.f_ge': [old, new], ...} for every parameter that changed."""
    new_flat = new.flat()
    if old is None:
        return {k: [None, v] for k, v in new_flat.items()}
    old_flat = old.flat()
    return {k: [old_flat.get(k), v] for k, v in new_flat.items() if old_flat.get(k) != v}


# --------------------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------------------
class CalibrationStore:
    """Reads and writes one qubit's ``latest_calibration.json`` and ``calibration_history.jsonl``
    in ``calibrations/<qubit>/``.

    Typical use::

        store = CalibrationStore("Q1")         # or "Q2", ...
        cal = store.load()                     # latest values for that qubit
        ...
        store.save(new_cal, source="T1")       # overwrite latest (+ append to history)
    """

    LATEST = "latest_calibration.json"
    HISTORY = "calibration_history.jsonl"

    def __init__(self, qubit: str = "Q1", root: Path | str = CAL_DIR):
        self.qubit = qubit
        self.root = Path(root)
        self.directory = self.root / qubit
        self.latest_path = self.directory / self.LATEST
        self.history_path = self.directory / self.HISTORY
        self._migrate_flat_layout()

    @classmethod
    def qubits(cls, root: Path | str = CAL_DIR) -> List[str]:
        """Qubits that have a calibration folder."""
        root = Path(root)
        return sorted(d.name for d in root.iterdir() if (d / cls.LATEST).exists()) if root.exists() else []

    def _migrate_flat_layout(self):
        """Files written before per-qubit folders sat directly in calibrations/: they belong to Q1."""
        if self.qubit != "Q1":
            return
        for name in (self.LATEST, self.HISTORY):
            old, new = self.root / name, self.directory / name
            if old.exists() and not new.exists():
                self.directory.mkdir(parents=True, exist_ok=True)
                old.replace(new)
                print(f"[calibration] moved {old} -> {new}")

    # ---- reading -------------------------------------------------------------------------
    def _read_latest(self) -> Optional[Dict[str, Any]]:
        if not self.latest_path.exists():
            return None
        with open(self.latest_path) as f:
            return json.load(f)

    def load(self) -> Calibration:
        """Latest calibration. If no file exists yet, one is created from the defaults."""
        doc = self._read_latest()
        if doc is None:
            cal = Calibration(qubit_name=self.qubit)
            print(f"[calibration] {self.latest_path} not found: starting {self.qubit} from the defaults "
                  f"in calibration.py")
            self.save(cal, source="defaults", history=False)
            return cal
        cal = Calibration.from_dict(doc["calibration"])
        return cal if cal.qubit_name == self.qubit else replace(cal, qubit_name=self.qubit)

    def last_updated(self) -> Dict[str, str]:
        """{'qubit.f_ge': '2026-12-18T10:41:07 (QubitSpectroscopy)', ...}"""
        doc = self._read_latest()
        return {} if doc is None else doc.get("last_updated", {})

    def history(self) -> List[Dict[str, Any]]:
        """Every logged calibration run, oldest first."""
        if not self.history_path.exists():
            return []
        with open(self.history_path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def parameter_history(self, name: str) -> List[tuple]:
        """[(timestamp, value), ...] for one parameter, e.g. 'qubit.t1_us'."""
        return [(h["timestamp"], h["changes"][name][1]) for h in self.history() if name in h["changes"]]

    # ---- writing -------------------------------------------------------------------------
    def save(self, cal: Calibration, source: str = "manual", data_path: Optional[str] = None,
             history: bool = True, note: str = "") -> Dict[str, List[Any]]:
        """Overwrite the latest calibration with ``cal``; optionally append to the history.
        Returns the changes as {'group.param': [old, new]}."""
        if cal.qubit_name != self.qubit:
            raise ValueError(f"this store is for {self.qubit} but the calibration is for {cal.qubit_name}")
        self.directory.mkdir(parents=True, exist_ok=True)
        doc = self._read_latest()
        old = Calibration.from_dict(doc["calibration"]) if doc else None
        changes = diff(old, cal)
        now = datetime.now().isoformat(timespec="seconds")

        last_updated = dict(doc.get("last_updated", {})) if doc else {}
        for k in changes:
            last_updated[k] = f"{now} ({source})"

        latest = {"updated": now, "source": source, "calibration": cal.to_dict(),
                  "last_updated": last_updated}
        tmp = self.latest_path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(latest, f, indent=4)
        tmp.replace(self.latest_path)          # atomic: never leaves a half-written file

        if history:
            entry = {"timestamp": now, "source": source, "note": note,
                     "data_path": None if data_path is None else str(data_path),
                     "changes": changes, "calibration": cal.to_dict()}
            with open(self.history_path, "a") as f:
                f.write(json.dumps(entry) + "\n")

        if changes and old is not None:
            print(f"[calibration] updated by {source}:")
            for k, (a, b) in changes.items():
                print(f"    {k:<28} {a}  ->  {b}")
        return changes

    def restore(self, index: int = -2, history: bool = True) -> Calibration:
        """Make a past history snapshot the latest calibration again.
        index=-1 is the most recent entry (normally equal to latest), -2 undoes the last change."""
        entries = self.history()
        if not entries:
            raise RuntimeError("Calibration history is empty")
        entry = entries[index]
        cal = Calibration.from_dict(entry["calibration"])
        self.save(cal, source=f"restore of {entry['timestamp']} ({entry['source']})", history=history)
        return cal
