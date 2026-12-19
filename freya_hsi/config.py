"""
Configuration for the Freya slitless hyperspectral camera model.

All parameters live in one YAML file (see ``freya_placeholder.yml``).  Values
that have not yet been supplied by the instrument partners are flagged with
``status: placeholder`` at the top level of the file; the GUIs show a warning
while that flag is set.

Wavelength-dependent quantities (lens transmission, detector QE, grating order
efficiencies) are piecewise-linear curves.  In YAML a curve can be written as

    quantum_efficiency: 0.8                       # constant
    quantum_efficiency:                           # inline table
      wavelength_nm: [400, 700, 1000]
      value:         [0.6, 0.8, 0.2]
    quantum_efficiency: {file: qe_curve.csv}      # 2-column CSV, path relative to the YAML

Outside the tabulated range a curve is held at its edge value, unless
``extrapolate: zero`` is given.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import yaml

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "freya_placeholder.yml")

PLACEMENTS = ("collimated", "converging")
EFFICIENCY_MODELS = ("blaze", "constant", "table")
PSF_MODELS = ("diffraction", "none")


# ----------------------------------------------------------------------
# Wavelength curves
# ----------------------------------------------------------------------
@dataclass
class Curve:
    """Piecewise-linear function of wavelength [nm]."""
    wavelength_nm: List[float]
    value: List[float]
    extrapolate: str = "clamp"  # "clamp" (hold edge values) or "zero"
    source: str = "inline"      # where the curve came from (for reports)

    def __post_init__(self):
        wl = np.atleast_1d(np.asarray(self.wavelength_nm, dtype=float))
        val = np.atleast_1d(np.asarray(self.value, dtype=float))
        if wl.shape != val.shape:
            raise ValueError(f"Curve wavelength and value lengths differ ({wl.size} vs {val.size})")
        if wl.size == 0:
            raise ValueError("Curve needs at least one point")
        order = np.argsort(wl)
        self.wavelength_nm = wl[order].tolist()
        self.value = val[order].tolist()
        if self.extrapolate not in ("clamp", "zero"):
            raise ValueError(f"Curve extrapolate must be 'clamp' or 'zero', got {self.extrapolate!r}")

    @classmethod
    def constant(cls, value: float, source: str = "constant") -> "Curve":
        return cls([550.0], [float(value)], source=source)

    def __call__(self, wavelength_nm) -> np.ndarray:
        wl = np.asarray(wavelength_nm, dtype=float)
        if self.extrapolate == "zero":
            return np.interp(wl, self.wavelength_nm, self.value, left=0.0, right=0.0)
        return np.interp(wl, self.wavelength_nm, self.value)

    def is_constant(self) -> bool:
        return len(set(self.value)) == 1

    def to_dict(self):
        if self.is_constant() and self.extrapolate == "clamp":
            return float(self.value[0])
        d = {"wavelength_nm": list(self.wavelength_nm), "value": list(self.value)}
        if self.extrapolate != "clamp":
            d["extrapolate"] = self.extrapolate
        return d

    def describe(self) -> str:
        if self.is_constant():
            return f"{self.value[0]:.3g} (constant)"
        return (f"{len(self.value)} pts, {self.wavelength_nm[0]:.0f}-{self.wavelength_nm[-1]:.0f} nm, "
                f"{min(self.value):.3g}-{max(self.value):.3g} [{self.source}]")


def _curve_from_yaml(spec, base_dir: Optional[str], name: str) -> Curve:
    if spec is None:
        return Curve.constant(1.0, source="default")
    if isinstance(spec, (int, float)):
        return Curve.constant(float(spec))
    if isinstance(spec, dict):
        extrap = spec.get("extrapolate", "clamp")
        if "file" in spec:
            path = spec["file"]
            if base_dir and not os.path.isabs(path):
                path = os.path.join(base_dir, path)
            data = np.genfromtxt(path, delimiter=",", comments="#", dtype=float)
            if data.ndim != 2 or data.shape[1] < 2:
                raise ValueError(f"{name}: curve file {path} must have two columns (wavelength_nm, value)")
            data = data[np.all(np.isfinite(data[:, :2]), axis=1)]  # drops a text header row
            return Curve(data[:, 0].tolist(), data[:, 1].tolist(), extrapolate=extrap,
                         source=os.path.basename(path))
        if "wavelength_nm" in spec and "value" in spec:
            return Curve(spec["wavelength_nm"], spec["value"], extrapolate=extrap,
                         source=spec.get("source", "inline"))
    raise ValueError(f"{name}: cannot read curve specification {spec!r}")


# ----------------------------------------------------------------------
# Configuration blocks
# ----------------------------------------------------------------------
@dataclass
class OpticsConfig:
    aperture_diameter_m: float = 0.04
    focal_length_m: float = 0.05
    transmission: Curve = field(default_factory=lambda: Curve.constant(1.0))
    psf_model: str = "diffraction"       # diffraction-limited (ideal optics) or "none"
    extra_blur_sigma_px: float = 0.0     # extra Gaussian blur (defocus, jitter...), pixels

    @property
    def f_number(self) -> float:
        return self.focal_length_m / self.aperture_diameter_m

    @property
    def aperture_area_m2(self) -> float:
        return np.pi * (self.aperture_diameter_m / 2.0) ** 2


@dataclass
class GratingConfig:
    groove_density_lpmm: float = 300.0
    placement: str = "collimated"        # "collimated" (in front of the lens) or "converging"
    grating_to_sensor_m: float = 0.0     # used only for "converging"
    dispersion_angle_deg: float = 90.0   # direction of +1 order on the sensor, from +u (columns) towards +v (rows)
    orders: List[int] = field(default_factory=lambda: [-1, 0, 1, 2])
    efficiency_model: str = "blaze"      # "blaze" | "constant" | "table"
    blaze_wavelength_nm: float = 550.0
    blaze_order: int = 1
    peak_efficiency: float = 1.0         # scales the scalar blaze model
    constant_efficiency: Dict[int, float] = field(default_factory=lambda: {0: 0.1, 1: 0.6, -1: 0.05, 2: 0.05})
    efficiency_table: Optional[Dict[int, Curve]] = None   # order -> curve

    @property
    def groove_spacing_m(self) -> float:
        return 1e-3 / self.groove_density_lpmm


@dataclass
class SensorConfig:
    pixel_pitch_um: float = 15.04
    width_px: int = 1596                  # number of columns (u axis)
    height_px: int = 2392                 # number of rows (v axis)
    quantum_efficiency: Curve = field(default_factory=lambda: Curve.constant(1.0))
    shutter: str = "unknown"              # "global" | "rolling" | "unknown" (not simulated yet)

    @property
    def pixel_pitch_m(self) -> float:
        return self.pixel_pitch_um * 1e-6


@dataclass
class SimulationConfig:
    wavelength_min_nm: float = 350.0
    wavelength_max_nm: float = 1000.0
    continuum_samples_per_px: float = 2.0     # spectral sampling of continua along the trace
    pointing_offset_px: float = 0.0           # shift of the boresight target along the dispersion axis


@dataclass
class FreyaConfig:
    optics: OpticsConfig = field(default_factory=OpticsConfig)
    grating: GratingConfig = field(default_factory=GratingConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    status: str = "placeholder"               # "placeholder" until partner values are in
    name: str = "Freya slitless HSI"
    notes: str = ""
    source_file: Optional[str] = None

    # ------------------------------------------------------------------
    def copy(self) -> "FreyaConfig":
        return copy.deepcopy(self)

    @property
    def is_placeholder(self) -> bool:
        return str(self.status).strip().lower() != "final"

    def validate(self) -> "FreyaConfig":
        o, g, s, sim = self.optics, self.grating, self.sensor, self.simulation
        problems = []
        if o.aperture_diameter_m <= 0: problems.append("optics.aperture_diameter_m must be > 0")
        if o.focal_length_m <= 0: problems.append("optics.focal_length_m must be > 0")
        if o.psf_model not in PSF_MODELS: problems.append(f"optics.psf_model must be one of {PSF_MODELS}")
        if o.extra_blur_sigma_px < 0: problems.append("optics.extra_blur_sigma_px must be >= 0")
        if g.groove_density_lpmm <= 0: problems.append("grating.groove_density_lpmm must be > 0")
        if g.placement not in PLACEMENTS: problems.append(f"grating.placement must be one of {PLACEMENTS}")
        if g.placement == "converging" and g.grating_to_sensor_m <= 0:
            problems.append("grating.grating_to_sensor_m must be > 0 for a converging-beam grating")
        if g.efficiency_model not in EFFICIENCY_MODELS:
            problems.append(f"grating.efficiency_model must be one of {EFFICIENCY_MODELS}")
        if g.efficiency_model == "table" and not g.efficiency_table:
            problems.append("grating.efficiency_table is required when efficiency_model is 'table'")
        if not g.orders: problems.append("grating.orders must list at least one order")
        if s.pixel_pitch_um <= 0: problems.append("sensor.pixel_pitch_um must be > 0")
        if s.width_px < 1 or s.height_px < 1: problems.append("sensor size must be at least 1x1 px")
        if not (0 < sim.wavelength_min_nm < sim.wavelength_max_nm):
            problems.append("simulation wavelength range is invalid")
        if sim.continuum_samples_per_px <= 0: problems.append("simulation.continuum_samples_per_px must be > 0")
        if problems:
            raise ValueError("Invalid Freya configuration:\n  - " + "\n  - ".join(problems))
        return self

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict, base_dir: Optional[str] = None) -> "FreyaConfig":
        d = dict(d or {})
        if "freya_hsi" in d:  # allow the whole file to be nested under one key
            d = dict(d["freya_hsi"])
        od, gd, sd, simd = (dict(d.get(k) or {}) for k in ("optics", "grating", "sensor", "simulation"))

        optics = OpticsConfig(
            aperture_diameter_m=float(od.get("aperture_diameter_m", OpticsConfig.aperture_diameter_m)),
            focal_length_m=float(od.get("focal_length_m", OpticsConfig.focal_length_m)),
            transmission=_curve_from_yaml(od.get("transmission", 1.0), base_dir, "optics.transmission"),
            psf_model=str(od.get("psf_model", "diffraction")),
            extra_blur_sigma_px=float(od.get("extra_blur_sigma_px", 0.0)),
        )

        table = None
        if gd.get("efficiency_table"):
            td = gd["efficiency_table"]
            wl = td.get("wavelength_nm")
            table = {}
            for order_key, values in (td.get("orders") or {}).items():
                if isinstance(values, (dict, int, float)):
                    table[int(order_key)] = _curve_from_yaml(values, base_dir, f"efficiency_table[{order_key}]")
                else:
                    if wl is None:
                        raise ValueError("efficiency_table needs wavelength_nm when orders are given as lists")
                    table[int(order_key)] = Curve(wl, values, extrapolate=td.get("extrapolate", "zero"),
                                                  source="efficiency_table")
        const = gd.get("constant_efficiency")
        grating = GratingConfig(
            groove_density_lpmm=float(gd.get("groove_density_lpmm", GratingConfig.groove_density_lpmm)),
            placement=str(gd.get("placement", "collimated")),
            grating_to_sensor_m=float(gd.get("grating_to_sensor_m") or 0.0),
            dispersion_angle_deg=float(gd.get("dispersion_angle_deg", GratingConfig.dispersion_angle_deg)),
            orders=[int(m) for m in gd.get("orders", [-1, 0, 1, 2])],
            efficiency_model=str(gd.get("efficiency_model", "blaze")),
            blaze_wavelength_nm=float(gd.get("blaze_wavelength_nm", GratingConfig.blaze_wavelength_nm)),
            blaze_order=int(gd.get("blaze_order", 1)),
            peak_efficiency=float(gd.get("peak_efficiency", 1.0)),
            constant_efficiency=({int(k): float(v) for k, v in const.items()} if const
                                 else GratingConfig().constant_efficiency),
            efficiency_table=table,
        )

        sensor = SensorConfig(
            pixel_pitch_um=float(sd.get("pixel_pitch_um", SensorConfig.pixel_pitch_um)),
            width_px=int(sd.get("width_px", SensorConfig.width_px)),
            height_px=int(sd.get("height_px", SensorConfig.height_px)),
            quantum_efficiency=_curve_from_yaml(sd.get("quantum_efficiency", 1.0), base_dir,
                                                "sensor.quantum_efficiency"),
            shutter=str(sd.get("shutter", "unknown")),
        )

        simulation = SimulationConfig(
            wavelength_min_nm=float(simd.get("wavelength_min_nm", SimulationConfig.wavelength_min_nm)),
            wavelength_max_nm=float(simd.get("wavelength_max_nm", SimulationConfig.wavelength_max_nm)),
            continuum_samples_per_px=float(simd.get("continuum_samples_per_px",
                                                    SimulationConfig.continuum_samples_per_px)),
            pointing_offset_px=float(simd.get("pointing_offset_px", 0.0)),
        )

        return cls(optics=optics, grating=grating, sensor=sensor, simulation=simulation,
                   status=str(d.get("status", "placeholder")), name=str(d.get("name", cls.name)),
                   notes=str(d.get("notes", "") or "")).validate()

    @classmethod
    def from_yaml(cls, path: str = DEFAULT_CONFIG_PATH) -> "FreyaConfig":
        with open(path, "r", encoding="utf-8") as fh:
            d = yaml.safe_load(fh) or {}
        cfg = cls.from_dict(d, base_dir=os.path.dirname(os.path.abspath(path)))
        cfg.source_file = os.path.abspath(path)
        return cfg

    @classmethod
    def default(cls) -> "FreyaConfig":
        """The placeholder configuration shipped with the package."""
        if os.path.exists(DEFAULT_CONFIG_PATH):
            return cls.from_yaml(DEFAULT_CONFIG_PATH)
        return cls().validate()

    def to_dict(self) -> dict:
        o, g, s, sim = self.optics, self.grating, self.sensor, self.simulation
        grating = {
            "groove_density_lpmm": g.groove_density_lpmm,
            "placement": g.placement,
            "grating_to_sensor_m": g.grating_to_sensor_m,
            "dispersion_angle_deg": g.dispersion_angle_deg,
            "orders": list(g.orders),
            "efficiency_model": g.efficiency_model,
            "blaze_wavelength_nm": g.blaze_wavelength_nm,
            "blaze_order": g.blaze_order,
            "peak_efficiency": g.peak_efficiency,
            "constant_efficiency": {int(k): float(v) for k, v in g.constant_efficiency.items()},
        }
        if g.efficiency_table:
            grating["efficiency_table"] = {"orders": {int(m): c.to_dict() for m, c in g.efficiency_table.items()}}
        return {
            "name": self.name,
            "status": self.status,
            "notes": self.notes,
            "optics": {
                "aperture_diameter_m": o.aperture_diameter_m,
                "focal_length_m": o.focal_length_m,
                "transmission": o.transmission.to_dict(),
                "psf_model": o.psf_model,
                "extra_blur_sigma_px": o.extra_blur_sigma_px,
            },
            "grating": grating,
            "sensor": {
                "pixel_pitch_um": s.pixel_pitch_um,
                "width_px": int(s.width_px),
                "height_px": int(s.height_px),
                "quantum_efficiency": s.quantum_efficiency.to_dict(),
                "shutter": s.shutter,
            },
            "simulation": {
                "wavelength_min_nm": sim.wavelength_min_nm,
                "wavelength_max_nm": sim.wavelength_max_nm,
                "continuum_samples_per_px": sim.continuum_samples_per_px,
                "pointing_offset_px": sim.pointing_offset_px,
            },
        }

    def save_yaml(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("# Freya slitless HSI configuration written by DebriSim\n")
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    # ------------------------------------------------------------------
    def with_geometry(self, aperture_diameter_m=None, focal_length_m=None, pixel_pitch_um=None,
                      width_px=None, height_px=None) -> "FreyaConfig":
        """Copy with the optics/sensor geometry replaced (used by the GUIs, which own these fields)."""
        cfg = self.copy()
        if aperture_diameter_m is not None: cfg.optics.aperture_diameter_m = float(aperture_diameter_m)
        if focal_length_m is not None: cfg.optics.focal_length_m = float(focal_length_m)
        if pixel_pitch_um is not None: cfg.sensor.pixel_pitch_um = float(pixel_pitch_um)
        if width_px is not None: cfg.sensor.width_px = int(width_px)
        if height_px is not None: cfg.sensor.height_px = int(height_px)
        return cfg.validate()


def parse_orders(text: str) -> List[int]:
    """Parse an order list such as '-1, 0, 1, 2' or '-2..2'."""
    text = (text or "").strip()
    if ".." in text:
        lo, hi = (int(x) for x in text.split(".."))
        return list(range(min(lo, hi), max(lo, hi) + 1))
    orders = sorted({int(tok) for tok in text.replace(";", ",").replace(" ", ",").split(",") if tok.strip()})
    if not orders:
        raise ValueError("No diffraction orders given")
    return orders


def format_orders(orders: Sequence[int]) -> str:
    return ", ".join(str(int(m)) for m in orders)
