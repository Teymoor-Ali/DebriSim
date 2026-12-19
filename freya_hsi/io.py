"""
Saving Freya HSI frames.

File set written for a base name ``<base>``:
  <base>_HSI_electrons.npy     2-D float32, expected photo-electrons per pixel (QE applied).
                               This is the file to load in the Sensor Simulator / Pyxel
                               (use PyxelYaml/Freya_HSI.yml, which has QE = 1).
  <base>_HSI.fits              optional: primary = electrons, PHOTONS image, PLACEMENTS table
  <base>_HSI_placements.csv    where every (fragment, line, order) landed and its signal
  <base>_HSI_sources.csv       one row per fragment
  <base>_HSI_spectrum.csv      optional: extracted spectrum of the tracked fragment
  <base>_HSI_metadata.json     configuration, geometry and run metadata

Only the electrons image is written as .npy so batch tools that pick up every .npy
in a folder process exactly one image per frame.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .dispersion import FrameResult, dispersion_summary

HSI_TAG = "_HSI"


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return str(obj)


def _fits_safe(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else "nan"
    text = str(value)
    return text.encode("ascii", "replace").decode("ascii")[:68]


def fits_header_cards(result: FrameResult, extra: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    cfg = result.config
    o, g, s = cfg.optics, cfg.grating, cfg.sensor
    disp = dispersion_summary(cfg, 1, 550.0)
    cards = {
        "INSTRUME": "FREYA-HSI-SIM",
        "SOFTWARE": "DebriSim freya_hsi",
        "CREATED": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "BUNIT": "electron",
        "CFGSTAT": cfg.status,
        "EXPTIME": result.exposure_s,
        "APERTURE": o.aperture_diameter_m,
        "FOCALLEN": o.focal_length_m,
        "PSFMODEL": o.psf_model,
        "BLURPX": o.extra_blur_sigma_px,
        "PIXPITCH": s.pixel_pitch_um,
        "GROOVES": g.groove_density_lpmm,
        "GRPLACE": g.placement,
        "GRDIST": g.grating_to_sensor_m,
        "DISPANG": g.dispersion_angle_deg,
        "ORDERS": ",".join(str(m) for m in result.orders),
        "EFFMODEL": g.efficiency_model,
        "BLAZEWL": g.blaze_wavelength_nm,
        "BLAZEORD": g.blaze_order,
        "PEAKEFF": g.peak_efficiency,
        "PTOFFSET": cfg.simulation.pointing_offset_px,
        "DISP1": disp.get("nm_per_px", np.nan),
        "DISP1OFF": disp.get("offset_px", np.nan),
        "BKG_E": result.meta.get("background_electrons_per_px", 0.0),
        "NSOURCES": result.meta.get("n_sources", 0),
    }
    if extra:
        cards.update(extra)
    return cards


def save_frame_products(result: FrameResult, out_dir: str, basename: str,
                        metadata: Optional[dict] = None, save_npy: bool = True, save_fits: bool = False,
                        spectrum: Optional[pd.DataFrame] = None,
                        fits_extra: Optional[Dict[str, object]] = None) -> List[str]:
    """Write the HSI file set; returns the list of written paths."""
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{basename}{HSI_TAG}")
    written = []

    if save_npy:
        path = f"{stem}_electrons.npy"
        np.save(path, result.electrons.astype(np.float32))
        written.append(path)

    if save_fits:
        from astropy.io import fits
        from astropy.table import Table

        header = fits.Header()
        for key, value in fits_header_cards(result, fits_extra).items():
            header[str(key)[:8].upper()] = _fits_safe(value)
        hdus = [fits.PrimaryHDU(result.electrons.astype(np.float32), header=header),
                fits.ImageHDU(result.photons.astype(np.float32), name="PHOTONS")]
        if not result.placements.empty:
            tab = Table.from_pandas(result.placements.astype({"feature": str, "label": str}))
            hdus.append(fits.BinTableHDU(tab, name="PLACEMENTS"))
        path = f"{stem}.fits"
        fits.HDUList(hdus).writeto(path, overwrite=True)
        written.append(path)

    path = f"{stem}_placements.csv"
    result.placements.to_csv(path, index=False)
    written.append(path)

    path = f"{stem}_sources.csv"
    result.sources.to_csv(path, index=False)
    written.append(path)

    if spectrum is not None and not spectrum.empty:
        path = f"{stem}_spectrum.csv"
        spectrum.to_csv(path, index=False)
        written.append(path)

    meta = {
        "product": "Freya slitless HSI simulated frame",
        "units": {"electrons_npy": "expected photo-electrons per pixel (QE applied, no noise)",
                  "fits_primary": "expected photo-electrons per pixel",
                  "fits_PHOTONS": "photons reaching the detector per pixel"},
        "pyxel_note": "Load the _electrons.npy with QE = 1 (PyxelYaml/Freya_HSI.yml); "
                      "QE(lambda) has already been applied per wavelength.",
        "image_shape": list(result.electrons.shape),
        "frame_meta": result.meta,
        "warnings": result.warnings,
        "config": result.config.to_dict(),
        "config_source_file": result.config.source_file,
        "totals": {"photons_detector": float(result.photons.sum()),
                   "electrons": float(result.electrons.sum())},
        "files": [os.path.basename(p) for p in written] + [os.path.basename(f"{stem}_metadata.json")],
    }
    if metadata:
        meta["run"] = metadata
    path = f"{stem}_metadata.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=_json_default)
    written.append(path)
    return written
