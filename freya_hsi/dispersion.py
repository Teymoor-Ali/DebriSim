"""
Slitless dispersion engine for the Freya hyperspectral camera.

Point sources with line (and optional continuum) spectra in, focal-plane photon
and expected-electron images out.  No GUI code here, so the same functions can
be wrapped as a Pyxel model later.

Conventions
-----------
* Pixel coordinates (u, v): u = column index, v = row index.  Pixel centres are
  at integer coordinates, pixel i covers [i - 0.5, i + 0.5).  Images are arrays
  indexed [v, u] with shape (height_px, width_px).
* The optical axis meets the sensor at (width/2, height/2), the same principal
  point used by ``convert_ecef_to_pixel`` in the Satellite Simulator.
* A source's (u, v) is its undeviated position, i.e. where its zeroth order lands.

Physics (ideal optics, phase 1)
-------------------------------
* Grating equation in direction-cosine form (exact, includes conical diffraction
  for off-axis sources):  l_m = l_0 + m * lambda / d,  g_m = g_0,
  n_m = sqrt(1 - l_m^2 - g_m^2); orders with n_m^2 <= 0 are evanescent.
  - collimated placement (grating in front of the lens): x_m = f * (l_m, g_m) / n_m
  - converging placement (grating at distance L before the sensor):
    x_m = x_0 + L * [(l_m, g_m) / n_m - (l_0, g_0) / n_0]
* Order efficiency: scalar blaze model peak * sinc^2(m - m_B * lambda_B / lambda),
  per-order constants, or tabulated curves.
* PSF: Gaussian approximation of the diffraction-limited Airy core,
  sigma = 0.42 * lambda * N, plus optional extra blur, integrated over each pixel.
* Radiometry per component: photons = I [W/sr] / R^2 * A_aperture * t_exp / (h c / lambda)
  * geometric factor, then * T_optics(lambda) * eta_m(lambda) on the detector,
  then * QE(lambda) for expected photo-electrons.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import erf

from .config import FreyaConfig
from .spectra import (LineCatalogue, PointSource, greybody_intensity, photon_energy_J,
                      wavelength_to_rgb)

_SQRT2 = np.sqrt(2.0)
AIRY_GAUSS_SIGMA = 0.42          # sigma of the Gaussian fit to the Airy core, in units of lambda*N
MIN_SIGMA_PX = 1e-3
CONTINUUM_SMEAR = 0.6            # continuum samples are widened by this x their length along the trace
OLD_PHOTONS_PER_WATT_SECOND = 3e18  # simplified background conversion kept from the filter-imager version


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------
def principal_point(cfg: FreyaConfig):
    return cfg.sensor.width_px / 2.0, cfg.sensor.height_px / 2.0


def dispersion_axes(cfg: FreyaConfig):
    """Unit vectors (in u, v) along the dispersion direction and along the grooves."""
    phi = np.radians(cfg.grating.dispersion_angle_deg)
    e_d = np.array([np.cos(phi), np.sin(phi)])
    e_g = np.array([-np.sin(phi), np.cos(phi)])
    return e_d, e_g


def apply_pointing_offset(cfg: FreyaConfig, u, v):
    """Shift undeviated positions along the dispersion axis by simulation.pointing_offset_px."""
    off = cfg.simulation.pointing_offset_px
    if not off:
        return np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    e_d, _ = dispersion_axes(cfg)
    return np.asarray(u, dtype=float) + off * e_d[0], np.asarray(v, dtype=float) + off * e_d[1]


def order_efficiency(cfg: FreyaConfig, wavelength_nm, order: int) -> np.ndarray:
    g = cfg.grating
    wl = np.asarray(wavelength_nm, dtype=float)
    if g.efficiency_model == "blaze":
        x = order - g.blaze_order * g.blaze_wavelength_nm / wl
        return g.peak_efficiency * np.sinc(x) ** 2          # np.sinc(x) = sin(pi x) / (pi x)
    if g.efficiency_model == "constant":
        return np.full(wl.shape, float(g.constant_efficiency.get(int(order), 0.0)))
    if g.efficiency_model == "table":
        curve = (g.efficiency_table or {}).get(int(order))
        return curve(wl) if curve is not None else np.zeros(wl.shape)
    raise ValueError(f"Unknown efficiency model {g.efficiency_model!r}")


def diffracted_positions(cfg: FreyaConfig, u0, v0, wavelength_nm, order):
    """
    Detector position of diffraction order ``order`` for sources whose zeroth order is
    at (u0, v0).  Inputs broadcast against each other.  Returns (u, v, valid); u and v are
    NaN where the order is evanescent.
    """
    u0, v0, wl, m = np.broadcast_arrays(np.asarray(u0, float), np.asarray(v0, float),
                                        np.asarray(wavelength_nm, float), np.asarray(order, float))
    p = cfg.sensor.pixel_pitch_m
    f = cfg.optics.focal_length_m
    cx, cy = principal_point(cfg)
    e_d, e_g = dispersion_axes(cfg)

    X = (u0 - cx) * p
    Y = (v0 - cy) * p
    r = np.sqrt(X * X + Y * Y + f * f)
    kx, ky, kz = X / r, Y / r, f / r
    l0 = kx * e_d[0] + ky * e_d[1]
    g0 = kx * e_g[0] + ky * e_g[1]

    lm = l0 + m * wl * 1e-9 / cfg.grating.groove_spacing_m
    n2 = 1.0 - lm * lm - g0 * g0
    valid = n2 > 1e-12
    nm = np.sqrt(np.where(valid, n2, 1.0))

    if cfg.grating.placement == "collimated":
        a = f * lm / nm
        b = f * g0 / nm
    else:
        L = cfg.grating.grating_to_sensor_m
        a = (X * e_d[0] + Y * e_d[1]) + L * (lm / nm - l0 / kz)
        b = (X * e_g[0] + Y * e_g[1]) + L * (g0 / nm - g0 / kz)

    u = cx + (a * e_d[0] + b * e_g[0]) / p
    v = cy + (a * e_d[1] + b * e_g[1]) / p
    return np.where(valid, u, np.nan), np.where(valid, v, np.nan), valid


def psf_sigma_px(cfg: FreyaConfig, wavelength_nm) -> np.ndarray:
    wl = np.asarray(wavelength_nm, dtype=float)
    if cfg.optics.psf_model == "diffraction":
        diff = AIRY_GAUSS_SIGMA * wl * 1e-9 * cfg.optics.f_number / cfg.sensor.pixel_pitch_m
    else:
        diff = np.zeros_like(wl)
    return np.maximum(np.sqrt(diff ** 2 + cfg.optics.extra_blur_sigma_px ** 2), MIN_SIGMA_PX)


def dispersion_summary(cfg: FreyaConfig, order: int = 1, wavelength_nm: float = 550.0,
                       u0: Optional[float] = None, v0: Optional[float] = None) -> dict:
    """Local dispersion (px/nm, nm/px) and offset from the zeroth order, at the field centre by default."""
    cx, cy = principal_point(cfg)
    u0 = cx if u0 is None else u0
    v0 = cy if v0 is None else v0
    wl = np.array([wavelength_nm - 0.5, wavelength_nm, wavelength_nm + 0.5])
    u, v, valid = diffracted_positions(cfg, u0, v0, wl, order)
    out = {"order": int(order), "wavelength_nm": float(wavelength_nm), "valid": bool(valid.all())}
    if not valid.all():
        out.update(px_per_nm=np.nan, nm_per_px=np.nan, offset_px=np.nan)
        return out
    px_per_nm = float(np.hypot(u[2] - u[0], v[2] - v[0]))
    out.update(px_per_nm=px_per_nm, nm_per_px=(1.0 / px_per_nm if px_per_nm > 0 else np.inf),
               offset_px=float(np.hypot(u[1] - u0, v[1] - v0)),
               u_px=float(u[1]), v_px=float(v[1]))
    return out


def max_dispersion_offset_px(cfg: FreyaConfig, wavelengths_nm: Optional[Iterable[float]] = None,
                             orders: Optional[Sequence[int]] = None) -> float:
    """Largest distance between a zeroth order and any simulated order/wavelength (field centre)."""
    orders = list(cfg.grating.orders if orders is None else orders)
    wl = np.linspace(cfg.simulation.wavelength_min_nm, cfg.simulation.wavelength_max_nm, 64)
    if wavelengths_nm is not None:
        wl = np.concatenate([wl, np.asarray(list(wavelengths_nm), dtype=float)])
    cx, cy = principal_point(cfg)
    best = 0.0
    for m in orders:
        if m == 0:
            continue
        u, v, valid = diffracted_positions(cfg, cx, cy, wl, m)
        if valid.any():
            best = max(best, float(np.nanmax(np.hypot(u - cx, v - cy))))
    return best


def continuum_wavelength_grid(cfg: FreyaConfig, orders: Sequence[int]):
    """Bin centres and width (nm) for sampling continua finely enough along the fastest trace."""
    lo, hi = cfg.simulation.wavelength_min_nm, cfg.simulation.wavelength_max_nm
    cx, cy = principal_point(cfg)
    probe = np.linspace(lo, hi, 256)
    rate = 0.0
    for m in orders:
        if m == 0:
            continue
        u, v, valid = diffracted_positions(cfg, cx, cy, probe, m)
        if valid.sum() > 1:
            du, dv, dl = np.diff(u[valid]), np.diff(v[valid]), np.diff(probe[valid])
            rate = max(rate, float(np.nanmax(np.hypot(du, dv) / dl)))
    if rate <= 0:
        step = (hi - lo) / 200.0
    else:
        step = 1.0 / (cfg.simulation.continuum_samples_per_px * rate)
    n = max(int(np.ceil((hi - lo) / step)), 1)
    step = (hi - lo) / n
    return lo + (np.arange(n) + 0.5) * step, step


def simplified_background(cfg: FreyaConfig, radiance: float, exposure_s: float,
                          orders: Optional[Sequence[int]] = None):
    """
    Uniform background per pixel, kept from the filter-imager version's simplified model
    (radiance x pixel solid angle x aperture area x 3e18 photons/W/s), with the old
    average filter transmission and QE replaced by band averages of T * sum(eta_m) and QE.
    A spatially uniform scene stays uniform after slitless dispersion, so a constant
    level is a fair first approximation away from the sensor edges.
    Returns (photons_per_px, electrons_per_px).
    """
    if radiance <= 0 or exposure_s <= 0:
        return 0.0, 0.0
    orders = list(cfg.grating.orders if orders is None else orders)
    wl = np.linspace(cfg.simulation.wavelength_min_nm, cfg.simulation.wavelength_max_nm, 512)
    eta = sum(order_efficiency(cfg, wl, m) for m in orders)
    t_eta = cfg.optics.transmission(wl) * eta
    pixel_solid_angle = (cfg.sensor.pixel_pitch_m / cfg.optics.focal_length_m) ** 2
    base = radiance * pixel_solid_angle * cfg.optics.aperture_area_m2 * exposure_s * OLD_PHOTONS_PER_WATT_SECOND
    photons = base * float(np.mean(t_eta))
    electrons = base * float(np.mean(t_eta * cfg.sensor.quantum_efficiency(wl)))
    return photons, electrons


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------
@dataclass
class FrameResult:
    photons: np.ndarray                         # photons reaching the detector per pixel
    electrons: np.ndarray                       # expected photo-electrons per pixel (QE applied)
    placements: pd.DataFrame                    # one row per (source, line component, order)
    sources: pd.DataFrame                       # one row per source
    config: FreyaConfig
    exposure_s: float
    orders: List[int]
    layers_by_feature: Dict[str, np.ndarray] = field(default_factory=dict)   # expected e- per emission column
    layers_by_order: Dict[int, np.ndarray] = field(default_factory=dict)     # expected e- per order
    rgb_preview: Optional[np.ndarray] = None    # (H, W, 3) wavelength-coloured electrons, display only
    meta: dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def shape(self):
        return self.electrons.shape

    def to_xarray(self):
        """xarray Dataset (the data structure Pyxel uses)."""
        import xarray as xr
        H, W = self.electrons.shape
        ds = xr.Dataset(
            {"photons": (("y", "x"), self.photons), "electrons": (("y", "x"), self.electrons)},
            coords={"y": np.arange(H), "x": np.arange(W)},
            attrs={"exposure_s": self.exposure_s, "orders": list(self.orders),
                   "config_name": self.config.name, "config_status": self.config.status},
        )
        if self.layers_by_feature:
            names = list(self.layers_by_feature)
            ds["electrons_by_feature"] = (("feature", "y", "x"), np.stack([self.layers_by_feature[k] for k in names]))
            ds = ds.assign_coords(feature=names)
        if self.layers_by_order:
            orders = sorted(self.layers_by_order)
            ds["electrons_by_order"] = (("order", "y", "x"), np.stack([self.layers_by_order[m] for m in orders]))
            ds = ds.assign_coords(order=orders)
        return ds


def _pixel_gauss(idx, mu, sigma):
    """Fraction of a 1-D Gaussian (mu, sigma) that falls in pixels idx (centres at integers)."""
    s = sigma[:, None] * _SQRT2
    return 0.5 * (erf((idx + 0.5 - mu[:, None]) / s) - erf((idx - 0.5 - mu[:, None]) / s))


def render_frame(sources: Sequence[PointSource], cfg: FreyaConfig, catalogue: LineCatalogue,
                 exposure_s: float, orders: Optional[Sequence[int]] = None,
                 keep_feature_layers: bool = True, keep_order_layers: bool = False,
                 rgb_preview: bool = True, background_photons_per_px: float = 0.0,
                 background_electrons_per_px: float = 0.0, chunk_size: int = 20000) -> FrameResult:
    """Render the dispersed focal-plane frame for a set of point sources."""
    cfg.validate()
    orders = [int(m) for m in (cfg.grating.orders if orders is None else orders)]
    H, W = int(cfg.sensor.height_px), int(cfg.sensor.width_px)
    warnings: List[str] = []

    # ---- 1. spectral components of every source (photons at the aperture) ----------
    comp_src, comp_feat, comp_wl, comp_ph, comp_I, comp_is_line = [], [], [], [], [], []
    features: List[str] = []
    unknown = set()
    cont_grid = cont_step = None
    src_u0 = np.array([s.u_px for s in sources], dtype=float)
    src_v0 = np.array([s.v_px for s in sources], dtype=float)
    src_u0, src_v0 = apply_pointing_offset(cfg, src_u0, src_v0)

    def feature_index(name):
        if name not in features:
            features.append(name)
        return features.index(name)

    for i, s in enumerate(sources):
        if not (s.range_m > 0) or not (s.geometric_factor > 0):
            continue
        scale = cfg.optics.aperture_area_m2 * exposure_s * s.geometric_factor / s.range_m ** 2
        for column, intensity in s.lines.items():
            group = catalogue.groups.get(column)
            if group is None:
                unknown.add(column)
                continue
            if not (intensity > 0):
                continue
            fi = feature_index(column)
            I_k = intensity * group.weights
            comp_src.append(np.full(group.wavelengths_nm.size, i))
            comp_feat.append(np.full(group.wavelengths_nm.size, fi))
            comp_wl.append(group.wavelengths_nm)
            comp_I.append(I_k)
            comp_ph.append(I_k * scale / photon_energy_J(group.wavelengths_nm))
            comp_is_line.append(np.ones(group.wavelengths_nm.size, dtype=bool))
        if s.has_continuum:
            if cont_grid is None:
                cont_grid, cont_step = continuum_wavelength_grid(cfg, orders)
            fi = feature_index("continuum")
            I_bin = greybody_intensity(cont_grid, s.continuum_T_K, s.continuum_area_m2,
                                       s.continuum_emissivity) * cont_step
            comp_src.append(np.full(cont_grid.size, i))
            comp_feat.append(np.full(cont_grid.size, fi))
            comp_wl.append(cont_grid)
            comp_I.append(I_bin)
            comp_ph.append(I_bin * scale / photon_energy_J(cont_grid))
            comp_is_line.append(np.zeros(cont_grid.size, dtype=bool))
    if unknown:
        warnings.append("Ignored emission columns not in the line catalogue: " + ", ".join(sorted(unknown)))

    if comp_src:
        c_src = np.concatenate(comp_src); c_feat = np.concatenate(comp_feat)
        c_wl = np.concatenate(comp_wl); c_ph = np.concatenate(comp_ph)
        c_I = np.concatenate(comp_I); c_line = np.concatenate(comp_is_line)
    else:
        c_src = np.zeros(0, int); c_feat = np.zeros(0, int); c_wl = np.zeros(0)
        c_ph = np.zeros(0); c_I = np.zeros(0); c_line = np.zeros(0, bool)

    trans = cfg.optics.transmission(c_wl)
    qe = cfg.sensor.quantum_efficiency(c_wl)
    sigma = psf_sigma_px(cfg, c_wl)

    # ---- 2. one deposit per (component, order) ----------------------------------------
    d_src, d_feat, d_order, d_wl, d_u, d_v, d_ph, d_e, d_sig, d_eta, d_comp = ([] for _ in range(11))
    cont = np.flatnonzero(~c_line)
    for m in orders:
        eta = order_efficiency(cfg, c_wl, m)
        u, v, valid = diffracted_positions(cfg, src_u0[c_src], src_v0[c_src], c_wl, m)
        ph_det = c_ph * trans * eta
        sig_m = sigma
        if cont.size and m != 0:
            # A continuum bin is a short segment of the trace, not a point.  With a near-delta PSF,
            # point samples alias against the pixel grid (comb ripple), so each sample is widened by
            # CONTINUUM_SMEAR x its length along the trace (ripple ~ exp(-2 pi^2 0.6^2) < 0.1 %).
            half = 0.5 * cont_step
            ua, va, _ = diffracted_positions(cfg, src_u0[c_src[cont]], src_v0[c_src[cont]], c_wl[cont] - half, m)
            ub, vb, _ = diffracted_positions(cfg, src_u0[c_src[cont]], src_v0[c_src[cont]], c_wl[cont] + half, m)
            seg = np.nan_to_num(np.hypot(ub - ua, vb - va), nan=0.0)
            sig_m = sigma.copy()
            sig_m[cont] = np.sqrt(sigma[cont] ** 2 + (CONTINUUM_SMEAR * seg) ** 2)
        d_src.append(c_src); d_feat.append(c_feat); d_order.append(np.full(c_src.size, m))
        d_wl.append(c_wl); d_u.append(u); d_v.append(v); d_ph.append(np.where(valid, ph_det, 0.0))
        d_e.append(np.where(valid, ph_det * qe, 0.0)); d_sig.append(sig_m); d_eta.append(eta)
        d_comp.append(np.arange(c_src.size))
    cat = lambda parts, dt=float: np.concatenate(parts) if parts else np.zeros(0, dt)
    d_src, d_feat, d_order = cat(d_src, int), cat(d_feat, int), cat(d_order, int)
    d_wl, d_u, d_v, d_ph, d_e, d_sig, d_eta = map(cat, (d_wl, d_u, d_v, d_ph, d_e, d_sig, d_eta))
    d_comp = cat(d_comp, int)
    captured = np.zeros(d_src.size)

    # ---- 3. deposit pixel-integrated PSF stamps -----------------------------------------
    photons_img = np.zeros(H * W)
    electrons_img = np.zeros(H * W)
    feat_layers = {fi: np.zeros(H * W) for fi in range(len(features))} if keep_feature_layers else {}
    order_layers = {m: np.zeros(H * W) for m in orders} if keep_order_layers else {}
    rgb = np.zeros((3, H * W)) if rgb_preview else None
    colours = wavelength_to_rgb(d_wl) if rgb_preview and d_wl.size else None

    margin = 5.0 * (float(d_sig.max()) if d_sig.size else 1.0) + 2.0
    todo = np.flatnonzero(np.isfinite(d_u) & np.isfinite(d_v) & (d_ph > 0)
                          & (d_u > -margin) & (d_u < W - 1 + margin)
                          & (d_v > -margin) & (d_v < H - 1 + margin))
    for start in range(0, todo.size, chunk_size):
        sel = todo[start:start + chunk_size]
        u, v, sg = d_u[sel], d_v[sel], d_sig[sel]
        hw = int(np.clip(np.ceil(5.0 * sg.max() + 0.5), 1, 30))
        k = np.arange(-hw, hw + 1)
        cols = np.floor(u + 0.5).astype(np.int64)[:, None] + k[None, :]
        rows = np.floor(v + 0.5).astype(np.int64)[:, None] + k[None, :]
        fx = _pixel_gauss(cols, u, sg); fx /= fx.sum(axis=1, keepdims=True)
        fy = _pixel_gauss(rows, v, sg); fy /= fy.sum(axis=1, keepdims=True)
        fx *= (cols >= 0) & (cols < W)
        fy *= (rows >= 0) & (rows < H)
        captured[sel] = fx.sum(axis=1) * fy.sum(axis=1)
        w = fy[:, :, None] * fx[:, None, :]
        inside = w > 0
        if not inside.any():
            continue
        flat = (rows[:, :, None] * W + cols[:, None, :])[inside]
        w_in = w[inside]
        owner = np.broadcast_to(np.arange(sel.size)[:, None, None], w.shape)[inside]
        e_vals = w_in * d_e[sel][owner]
        np.add.at(photons_img, flat, w_in * d_ph[sel][owner])
        np.add.at(electrons_img, flat, e_vals)
        if feat_layers:
            f_el = d_feat[sel][owner]
            for fi in np.unique(f_el):
                msk = f_el == fi
                np.add.at(feat_layers[fi], flat[msk], e_vals[msk])
        if order_layers:
            o_el = d_order[sel][owner]
            for m in np.unique(o_el):
                msk = o_el == m
                np.add.at(order_layers[int(m)], flat[msk], e_vals[msk])
        if rgb is not None:
            col_el = colours[sel][owner]
            for c in range(3):
                np.add.at(rgb[c], flat, e_vals * col_el[:, c])

    photons_img = photons_img.reshape(H, W)
    electrons_img = electrons_img.reshape(H, W)
    if background_photons_per_px > 0 or background_electrons_per_px > 0:
        photons_img += background_photons_per_px
        electrons_img += background_electrons_per_px
        if rgb is not None:
            rgb += background_electrons_per_px / 3.0

    # ---- 4. tables ----------------------------------------------------------------------
    line_dep = np.flatnonzero(c_line[d_comp]) if d_comp.size else np.zeros(0, int)
    src_ids = np.array([s.source_id for s in sources], dtype=int)
    ranges_km = np.array([s.range_m / 1000.0 for s in sources], dtype=float)
    in_sensor = (d_u >= -0.5) & (d_u < W - 0.5) & (d_v >= -0.5) & (d_v < H - 0.5)
    placements = pd.DataFrame({
        "source_id": src_ids[d_src[line_dep]] if line_dep.size else np.zeros(0, int),
        "feature": [features[f] for f in d_feat[line_dep]],
        "label": [catalogue.label(features[f]) for f in d_feat[line_dep]],
        "wavelength_nm": d_wl[line_dep],
        "order": d_order[line_dep],
        "u_px": d_u[line_dep],
        "v_px": d_v[line_dep],
        "on_sensor": in_sensor[line_dep],
        "range_km": ranges_km[d_src[line_dep]] if line_dep.size else np.zeros(0),
        "intensity_W_sr": c_I[d_comp[line_dep]],
        "photons_aperture": c_ph[d_comp[line_dep]],
        "transmission": trans[d_comp[line_dep]],
        "order_efficiency": d_eta[line_dep],
        "qe": qe[d_comp[line_dep]],
        "photons_detector": d_ph[line_dep],
        "electrons": d_e[line_dep],
        "electrons_captured": d_e[line_dep] * captured[line_dep],
    })

    rows_out = []
    for i, s in enumerate(sources):
        dep_i = d_src == i
        comp_i = c_src == i
        row = {"source_id": s.source_id, "label": s.label, "u0_px": src_u0[i], "v0_px": src_v0[i],
               "range_km": s.range_m / 1000.0, "geometric_factor": s.geometric_factor,
               "zeroth_on_sensor": bool(-0.5 <= src_u0[i] < W - 0.5 and -0.5 <= src_v0[i] < H - 0.5)}
        for column in catalogue.columns():
            row[f"I_{column}_W_sr"] = s.lines.get(column, 0.0)
        row["continuum_T_K"] = s.continuum_T_K if s.has_continuum else np.nan
        row["photons_aperture"] = float(c_ph[comp_i].sum())
        row["photons_detector"] = float(d_ph[dep_i].sum())
        row["electrons_expected"] = float(d_e[dep_i].sum())
        row["electrons_on_sensor"] = float((d_e[dep_i] * captured[dep_i]).sum())
        for m in orders:
            dm = dep_i & (d_order == m)
            row[f"electrons_order_{m:+d}"] = float((d_e[dm] * captured[dm]).sum())
        rows_out.append(row)
    sources_df = pd.DataFrame(rows_out)

    meta = {
        "exposure_s": float(exposure_s),
        "orders": orders,
        "features": list(features),
        "n_sources": len(sources),
        "n_components": int(c_src.size),
        "n_deposits": int(todo.size),
        "continuum_step_nm": float(cont_step) if cont_step else None,
        "background_photons_per_px": float(background_photons_per_px),
        "background_electrons_per_px": float(background_electrons_per_px),
        "dispersion_order1_550nm": dispersion_summary(cfg, 1, 550.0),
        "config_status": cfg.status,
    }
    return FrameResult(
        photons=photons_img, electrons=electrons_img, placements=placements, sources=sources_df,
        config=cfg, exposure_s=float(exposure_s), orders=orders,
        layers_by_feature={features[fi]: arr.reshape(H, W).astype(np.float32) for fi, arr in feat_layers.items()},
        layers_by_order={m: arr.reshape(H, W).astype(np.float32) for m, arr in order_layers.items()},
        rgb_preview=None if rgb is None else np.moveaxis(rgb.reshape(3, H, W), 0, -1),
        meta=meta, warnings=warnings,
    )


# ----------------------------------------------------------------------
# Spectrum extraction
# ----------------------------------------------------------------------
def _box_sum_cdf(z, a, b):
    """CDF of the sum of two centred uniforms of widths a >= b >= 0 (a pixel projected on a line)."""
    z = np.asarray(z, dtype=float)
    a = np.broadcast_to(np.asarray(a, dtype=float), z.shape)
    b = np.broadcast_to(np.asarray(b, dtype=float), z.shape)
    out = np.empty(z.shape)
    box = b < 1e-9
    out[box] = np.clip(z[box] / a[box] + 0.5, 0.0, 1.0)
    t = ~box
    zt, at, bt = np.abs(z[t]), a[t], b[t]
    inner = 0.5 + zt / at                                          # |z| <= (a - b) / 2
    outer = 1.0 - np.clip((at + bt) / 2 - zt, 0.0, None) ** 2 / (2 * at * bt)
    upper = np.where(zt <= (at - bt) / 2, inner, outer)            # value of F(|z|)
    out[t] = np.where(z[t] >= 0, upper, 1.0 - upper)
    return out


def extract_trace(image: np.ndarray, cfg: FreyaConfig, u0: float, v0: float, order: int = 1,
                  half_width_px: int = 2, step_px: float = 1.0,
                  wavelength_min_nm: Optional[float] = None,
                  wavelength_max_nm: Optional[float] = None) -> pd.DataFrame:
    """
    Extracted spectrum along the order-``order`` trace of a source whose zeroth order is at
    (u0, v0) (positions as used in the frame, i.e. after the pointing offset).

    Pixels whose centres lie within +/- (half_width_px + 0.5) of the trace are projected onto
    the trace direction; each pixel's value is shared between bins of ``step_px`` according to
    the exact overlap of its projected footprint, so flux is conserved and tilted traces do
    not pick up pixelisation ripple.  For traces along rows/columns the bins coincide with
    pixels.  Returns wavelength_nm, u_px, v_px, signal (image units per bin), on_sensor.
    """
    lo = cfg.simulation.wavelength_min_nm if wavelength_min_nm is None else wavelength_min_nm
    hi = cfg.simulation.wavelength_max_nm if wavelength_max_nm is None else wavelength_max_nm
    empty = pd.DataFrame(columns=["wavelength_nm", "u_px", "v_px", "signal", "on_sensor"])
    if order == 0:
        return empty
    wl = np.linspace(lo, hi, 4000)
    u, v, valid = diffracted_positions(cfg, u0, v0, wl, order)
    wl, u, v = wl[valid], u[valid], v[valid]
    if wl.size < 2:
        return empty
    chord = np.array([u[-1] - u[0], v[-1] - v[0]])
    length = float(np.hypot(*chord))
    if length < step_px:
        return empty
    e_t = chord / length
    e_c = np.array([-e_t[1], e_t[0]])
    t_tr = (u - u[0]) * e_t[0] + (v - v[0]) * e_t[1]
    c_tr = (u - u[0]) * e_c[0] + (v - v[0]) * e_c[1]
    order_t = np.argsort(t_tr)
    t_tr, c_tr, wl_s, u_s, v_s = t_tr[order_t], c_tr[order_t], wl[order_t], u[order_t], v[order_t]

    # bin centres every step_px, phased so they fall on pixel centres for row/column traces
    phase = (np.round(u[0]) - u[0]) * e_t[0] + (np.round(v[0]) - v[0]) * e_t[1]
    k0 = int(np.ceil((t_tr[0] - phase) / step_px))
    k1 = int(np.floor((t_tr[-1] - phase) / step_px))
    if k1 < k0:
        return empty
    centres = phase + np.arange(k0, k1 + 1) * step_px

    img = np.asarray(image, dtype=float)
    H, W = img.shape
    pad = half_width_px + 2
    umin, umax = max(int(np.floor(u.min() - pad)), 0), min(int(np.ceil(u.max() + pad)), W - 1)
    vmin, vmax = max(int(np.floor(v.min() - pad)), 0), min(int(np.ceil(v.max() + pad)), H - 1)
    signal = np.zeros(centres.size)
    if umin <= umax and vmin <= vmax:
        pv, pu = np.mgrid[vmin:vmax + 1, umin:umax + 1]
        pu, pv = pu.ravel().astype(float), pv.ravel().astype(float)
        tp = (pu - u[0]) * e_t[0] + (pv - v[0]) * e_t[1]
        cp = (pu - u[0]) * e_c[0] + (pv - v[0]) * e_c[1]
        inside = np.abs(cp - np.interp(tp, t_tr, c_tr)) <= half_width_px + 0.5
        vals = img[pv[inside].astype(int), pu[inside].astype(int)]
        tp = tp[inside]
        keep = vals != 0
        vals, tp = vals[keep], tp[keep]
        a, b = sorted((abs(e_t[0]), abs(e_t[1])), reverse=True)
        half = 0.5 * step_px
        reach = int(np.ceil((a + b) / 2 / step_px)) + 1
        nearest = np.round((tp - phase) / step_px).astype(int) - k0
        for off in range(-reach, reach + 1):
            idx = nearest + off
            ok = (idx >= 0) & (idx < centres.size)
            if not ok.any():
                continue
            c = centres[idx[ok]]
            frac = _box_sum_cdf(c + half - tp[ok], a, b) - _box_sum_cdf(c - half - tp[ok], a, b)
            np.add.at(signal, idx[ok], vals[ok] * frac)

    wl_k = np.interp(centres, t_tr, wl_s)
    u_k = np.interp(centres, t_tr, u_s)
    v_k = np.interp(centres, t_tr, v_s)
    return pd.DataFrame({
        "wavelength_nm": wl_k, "u_px": u_k, "v_px": v_k, "signal": signal,
        "on_sensor": (u_k >= -0.5) & (u_k < W - 0.5) & (v_k >= -0.5) & (v_k < H - 0.5),
    })
