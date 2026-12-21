"""
Saving measurement data.

Everything goes under ``Lab_Data/<Qubit>/<YY_MM_DD>/<Experiment>/`` with the file stem
``<HHMMSS>_<Experiment>_<Qubit>[_tag]``:

    <stem>.npz            every array
    <stem>.csv            the 1-D arrays (if they all have the same length)
    <stem>_<name>.csv     one file per 2-D array (maps)
    <stem>_params.json    the experiment parameters, including the calibration used
    <stem>_fit.json       fit results (+ the fit options used)       } written by save_analysis,
    <stem>_figN_<title>.png  figures                                  } overwritten on re-analysis
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "Lab_Data"


def to_jsonable(x: Any) -> Any:
    """json.dump default= hook for numpy types and dataclasses."""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if is_dataclass(x) and not isinstance(x, type):
        return asdict(x)
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path | str, obj: Any) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=4, default=to_jsonable)


def experiment_dir(experiment: str, qubit: str = "Q1", root: Path = DATA_ROOT,
                   day: Optional[datetime] = None) -> Path:
    """Lab_Data/<qubit>/<YY_MM_DD>/<experiment>/ (created if needed)."""
    day = day or datetime.now()
    d = Path(root) / qubit / day.strftime("%y_%m_%d") / experiment
    d.mkdir(parents=True, exist_ok=True)
    return d


def _new_stem(directory: Path, experiment: str, qubit: str, tag: str) -> Path:
    stamp = datetime.now().strftime("%H%M%S")
    tag = re.sub(r"[^A-Za-z0-9.+-]+", "_", tag).strip("_")      # safe in a file name
    name = f"{stamp}_{experiment}_{qubit}" + (f"_{tag}" if tag else "")
    stem, n = directory / name, 1
    while any(directory.glob(stem.name + ".*")) or any(directory.glob(stem.name + "_*")):
        n += 1                                    # two runs in the same second
        stem = directory / f"{name}_{n}"
    return stem


def save_figure(fig, stem: Path | str, index: int = 1) -> Path:
    title = fig._suptitle.get_text() if getattr(fig, "_suptitle", None) else \
        (fig.axes[0].get_title() if fig.axes else "")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:40]
    path = Path(f"{stem}_fig{index}" + (f"_{slug}" if slug else "") + ".png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def save_data(experiment: str, qubit: str = "Q1", data: Optional[Dict[str, Any]] = None,
              params: Any = None, tag: str = "", root: Path = DATA_ROOT) -> Path:
    """Save the raw data and parameters of one measurement (right after acquiring it).
    Returns the file stem (without extension); save_analysis() writes next to it."""
    stem = _new_stem(experiment_dir(experiment, qubit, root), experiment, qubit, tag)

    arrays = {k: np.asarray(v) for k, v in (data or {}).items() if v is not None}
    if arrays:
        np.savez(f"{stem}.npz", **arrays)
        one_d = {k: v for k, v in arrays.items() if v.ndim == 1}
        if one_d:
            # main table: the 1-D arrays with the sweep length (the most common, then the longest)
            lengths = [len(v) for v in one_d.values()]
            n = max(set(lengths), key=lambda L: (lengths.count(L), L))
            _write_csv(f"{stem}.csv", {k: v for k, v in one_d.items() if len(v) == n})
        for k, v in arrays.items():
            if v.ndim == 2:
                np.savetxt(f"{stem}_{k}.csv", v, delimiter=",")
    if params is not None:
        write_json(f"{stem}_params.json", params)
    print(f"[save] data -> {stem}.*")
    return stem


def save_analysis(stem: Path | str, fits: Optional[Dict[str, Dict[str, Any]]] = None, figures: Iterable = (),
                  options: Optional[Dict[str, Any]] = None) -> None:
    """Save the fit results (one per fitted quantity) and figures next to the data.
    Re-analysing the same data overwrites the previous fit and figures."""
    stem, figures = Path(stem), list(figures)
    for old in stem.parent.glob(f"{stem.name}_fig*.png"):
        old.unlink()
    clean = {name or "fit": {k: v for k, v in fit.items() if not callable(v) and not k.startswith("_")}
             for name, fit in (fits or {}).items()}
    write_json(f"{stem}_fit.json", {"options": options or {}, "fits": clean})
    for i, fig in enumerate(figures, start=1):
        save_figure(fig, stem, i)
    print(f"[save] analysis -> {stem}_fit.json" + (f" + {len(figures)} figure(s)" if figures else ""))


def _write_csv(path: str, columns: Dict[str, np.ndarray]) -> None:
    names = list(columns)
    table = np.column_stack([columns[n] for n in names])
    np.savetxt(path, table, delimiter=",", header=",".join(names), comments="")


def load_run(stem: Path | str) -> Dict[str, Any]:
    """Load what save_data / save_analysis wrote: {'data': {...arrays}, 'params': {...}, 'fit': {...}}."""
    stem = str(stem)
    out: Dict[str, Any] = {"data": {}, "params": None, "fit": None}
    if Path(stem + ".npz").exists():
        with np.load(stem + ".npz") as z:
            out["data"] = {k: z[k] for k in z.files}
    for key in ("params", "fit"):
        p = Path(f"{stem}_{key}.json")
        if p.exists():
            with open(p) as f:
                out[key] = json.load(f)
    return out
