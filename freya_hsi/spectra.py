"""
Source spectra for the Freya HSI simulator: emission line catalogue, grey-body
continuum and the point-source description handed to the renderer.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

H_PLANCK = 6.62607015e-34   # J s (exact SI)
C_LIGHT = 299792458.0       # m/s (exact SI)
K_BOLTZMANN = 1.380649e-23  # J/K (exact SI)

DEFAULT_CATALOGUE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "line_catalogue.yml")

_EMISSION_LIKE = re.compile(r"emission", re.IGNORECASE)


def photon_energy_J(wavelength_nm) -> np.ndarray:
    return H_PLANCK * C_LIGHT / (np.asarray(wavelength_nm, dtype=float) * 1e-9)


# ----------------------------------------------------------------------
# Line catalogue
# ----------------------------------------------------------------------
@dataclass
class LineGroup:
    """One emission column: total intensity split over its line components."""
    column: str
    label: str
    wavelengths_nm: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        self.wavelengths_nm = np.atleast_1d(np.asarray(self.wavelengths_nm, dtype=float))
        w = np.ones_like(self.wavelengths_nm) if self.weights is None else np.atleast_1d(
            np.asarray(self.weights, dtype=float))
        if w.shape != self.wavelengths_nm.shape:
            raise ValueError(f"{self.column}: weights and wavelengths differ in length")
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError(f"{self.column}: weights must be non-negative and not all zero")
        self.weights = w / w.sum()

    @property
    def mean_wavelength_nm(self) -> float:
        return float(np.sum(self.wavelengths_nm * self.weights))


@dataclass
class ContinuumColumns:
    temperature_K: str = "Temperature_K"
    area_m2: str = "Emitting_area_m2"
    emissivity: str = "Emissivity"


class LineCatalogue:
    def __init__(self, groups: List[LineGroup], continuum_columns: Optional[ContinuumColumns] = None,
                 source_file: Optional[str] = None):
        self.groups: Dict[str, LineGroup] = {g.column: g for g in groups}
        self.continuum_columns = continuum_columns or ContinuumColumns()
        self.source_file = source_file

    @classmethod
    def from_dict(cls, d: dict, source_file: Optional[str] = None) -> "LineCatalogue":
        groups = []
        for column, spec in (d.get("lines") or {}).items():
            spec = spec or {}
            groups.append(LineGroup(column=str(column), label=str(spec.get("label", column)),
                                    wavelengths_nm=spec["wavelengths_nm"], weights=spec.get("weights")))
        cc = d.get("continuum_columns") or {}
        cont = ContinuumColumns(temperature_K=cc.get("temperature_K", "Temperature_K"),
                                area_m2=cc.get("area_m2", "Emitting_area_m2"),
                                emissivity=cc.get("emissivity", "Emissivity"))
        return cls(groups, cont, source_file)

    @classmethod
    def from_yaml(cls, path: str = DEFAULT_CATALOGUE_PATH) -> "LineCatalogue":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {}, source_file=os.path.abspath(path))

    @classmethod
    def default(cls) -> "LineCatalogue":
        return cls.from_yaml(DEFAULT_CATALOGUE_PATH)

    def columns(self) -> List[str]:
        return list(self.groups.keys())

    def label(self, column: str) -> str:
        g = self.groups.get(column)
        return g.label if g else column

    def all_wavelengths_nm(self) -> np.ndarray:
        if not self.groups:
            return np.zeros(0)
        return np.concatenate([g.wavelengths_nm for g in self.groups.values()])

    def classify_columns(self, columns) -> Tuple[List[str], List[str]]:
        """Return (known emission columns, emission-like columns that are not in the catalogue)."""
        known = [c for c in columns if c in self.groups]
        unknown = [c for c in columns if c not in self.groups and _EMISSION_LIKE.search(str(c))]
        return known, unknown

    def continuum_columns_present(self, columns) -> bool:
        cols = set(columns)
        return self.continuum_columns.temperature_K in cols and self.continuum_columns.area_m2 in cols


# ----------------------------------------------------------------------
# Continuum
# ----------------------------------------------------------------------
def planck_radiance(wavelength_nm, temperature_K) -> np.ndarray:
    """Black-body spectral radiance B_lambda in W m^-2 sr^-1 nm^-1."""
    lam = np.asarray(wavelength_nm, dtype=float) * 1e-9
    T = float(temperature_K)
    if T <= 0:
        return np.zeros_like(lam)
    x = H_PLANCK * C_LIGHT / (lam * K_BOLTZMANN * T)
    with np.errstate(over="ignore"):
        b_per_m = 2.0 * H_PLANCK * C_LIGHT ** 2 / lam ** 5 / np.expm1(x)
    return np.nan_to_num(b_per_m, nan=0.0, posinf=0.0) * 1e-9


def greybody_intensity(wavelength_nm, temperature_K, area_m2, emissivity=1.0) -> np.ndarray:
    """Spectral radiant intensity of a grey body, W sr^-1 nm^-1 (projected area seen by the camera)."""
    return float(emissivity) * float(area_m2) * planck_radiance(wavelength_nm, temperature_K)


# ----------------------------------------------------------------------
# Point source
# ----------------------------------------------------------------------
@dataclass
class PointSource:
    """
    One fragment as seen by the camera.

    u_px, v_px : undeviated (zeroth-order) image position, pixel centres at integer
                 coordinates (same convention as convert_ecef_to_pixel).
    lines      : emission column -> radiant intensity [W/sr]
    geometric_factor : wavelength-independent factor applied to all light from the
                 source (DebriSim's cos(elevation) correction).
    """
    source_id: int
    u_px: float
    v_px: float
    range_m: float
    lines: Dict[str, float] = field(default_factory=dict)
    continuum_T_K: Optional[float] = None
    continuum_area_m2: float = 0.0
    continuum_emissivity: float = 1.0
    geometric_factor: float = 1.0
    label: str = ""

    @property
    def has_continuum(self) -> bool:
        return (self.continuum_T_K is not None and np.isfinite(self.continuum_T_K)
                and self.continuum_T_K > 0 and self.continuum_area_m2 > 0)


def source_from_row(row, catalogue: LineCatalogue, source_id: int, u_px: float, v_px: float,
                    range_m: float, geometric_factor: float = 1.0) -> PointSource:
    """Build a PointSource from a pandas row (or dict) of an emissions/debris table."""
    get = row.get if hasattr(row, "get") else (lambda k, d=None: row[k] if k in row else d)
    lines = {}
    for column in catalogue.columns():
        val = get(column, None)
        try:
            val = float(val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(val) and val > 0:
            lines[column] = val

    cc = catalogue.continuum_columns
    T = area = None
    emis = 1.0
    try:
        T = float(get(cc.temperature_K, np.nan))
        area = float(get(cc.area_m2, np.nan))
        e = get(cc.emissivity, None)
        if e is not None and np.isfinite(float(e)):
            emis = float(e)
    except (TypeError, ValueError):
        T = area = None
    has_cont = T is not None and area is not None and np.isfinite(T) and np.isfinite(area) and T > 0 and area > 0
    return PointSource(source_id=int(source_id), u_px=float(u_px), v_px=float(v_px), range_m=float(range_m),
                       lines=lines,
                       continuum_T_K=T if has_cont else None,
                       continuum_area_m2=area if has_cont else 0.0,
                       continuum_emissivity=emis,
                       geometric_factor=float(geometric_factor))


# ----------------------------------------------------------------------
# Display helper
# ----------------------------------------------------------------------
def wavelength_to_rgb(wavelength_nm) -> np.ndarray:
    """Approximate display colour (0..1 RGB) for wavelengths; UV shown violet, NIR dark red."""
    wl = np.clip(np.asarray(wavelength_nm, dtype=float), 380.0, 780.0)
    r = np.zeros_like(wl); g = np.zeros_like(wl); b = np.zeros_like(wl)

    m = wl < 440; r[m] = -(wl[m] - 440) / 60; b[m] = 1
    m = (wl >= 440) & (wl < 490); g[m] = (wl[m] - 440) / 50; b[m] = 1
    m = (wl >= 490) & (wl < 510); g[m] = 1; b[m] = -(wl[m] - 510) / 20
    m = (wl >= 510) & (wl < 580); r[m] = (wl[m] - 510) / 70; g[m] = 1
    m = (wl >= 580) & (wl < 645); r[m] = 1; g[m] = -(wl[m] - 645) / 65
    m = wl >= 645; r[m] = 1

    fade = np.ones_like(wl)
    m = wl < 420; fade[m] = 0.3 + 0.7 * (wl[m] - 380) / 40
    m = wl > 700; fade[m] = 0.3 + 0.7 * (780 - wl[m]) / 80
    raw = np.asarray(wavelength_nm, dtype=float)
    fade = np.where((raw < 380) | (raw > 780), 0.3, fade)  # outside the visible: dim but not black
    return np.stack([r * fade, g * fade, b * fade], axis=-1)
