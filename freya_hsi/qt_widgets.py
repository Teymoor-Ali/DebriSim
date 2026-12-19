"""
PyQt5 widgets shared by the DebriSim GUIs for the Freya HSI model.

HSIConfigPanel holds the grating / PSF / pointing settings and the loaded
configuration (curves etc.).  The host GUI owns the optics and sensor geometry
(aperture, focal length, pixel pitch, sensor size) and supplies them through
``set_geometry_provider``.

SingleFragmentHSITab renders one fragment at a chosen range - the quick loop for
band and grating trade-offs (no orbit set-up needed).
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                             QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSpinBox,
                             QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .config import DEFAULT_CONFIG_PATH, EFFICIENCY_MODELS, PLACEMENTS, FreyaConfig, format_orders, parse_orders
from .dispersion import apply_pointing_offset, dispersion_summary, extract_trace, principal_point, render_frame
from .io import save_frame_products
from .spectra import DEFAULT_CATALOGUE_PATH, LineCatalogue, PointSource, wavelength_to_rgb

PLACEHOLDER_STYLE = "color: #b35900; background-color: #fff3e0; font-weight: bold; padding: 3px;"
FINAL_STYLE = "color: #1b5e20; background-color: #e8f5e9; padding: 3px;"


def _spin(lo, hi, value, decimals=2, step=1.0, suffix=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    return w


class HSIConfigPanel(QGroupBox):
    configChanged = pyqtSignal()
    geometryLoaded = pyqtSignal(dict)   # optics/sensor values from a loaded YAML, for the host to apply
    catalogueChanged = pyqtSignal()

    def __init__(self, title: str = "Freya HSI (slitless grating)", parent=None):
        super().__init__(title, parent)
        self._geometry_provider: Optional[Callable[[], dict]] = None
        self._updating = False
        try:
            self._base = FreyaConfig.default()
        except Exception as exc:  # keep the GUI usable if the YAML is broken
            print(f"Warning: could not load {DEFAULT_CONFIG_PATH}: {exc}")
            self._base = FreyaConfig().validate()
        try:
            self.catalogue = LineCatalogue.default()
        except Exception as exc:
            print(f"Warning: could not load {DEFAULT_CATALOGUE_PATH}: {exc}")
            self.catalogue = LineCatalogue([])

        form = QFormLayout(self)
        form.setVerticalSpacing(3)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        form.addRow(self.status_label)

        file_row = QHBoxLayout()
        self.load_btn = QPushButton("Load config…")
        self.save_btn = QPushButton("Save config…")
        self.load_btn.setToolTip("Load a Freya configuration YAML (grating, lens, sensor, curves)")
        self.save_btn.setToolTip("Save the current settings (including geometry) to YAML")
        self.load_btn.clicked.connect(self._load_yaml)
        self.save_btn.clicked.connect(self._save_yaml)
        file_row.addWidget(self.load_btn)
        file_row.addWidget(self.save_btn)
        form.addRow(file_row)
        self.file_label = QLabel()
        self.file_label.setStyleSheet("color: #666; font-size: 9px;")
        self.file_label.setWordWrap(True)
        form.addRow(self.file_label)

        self.grooves = _spin(1, 5000, 300, 1, 10, " l/mm")
        self.grooves.setToolTip("Grating groove density")
        self.placement = QComboBox()
        for p in PLACEMENTS:
            self.placement.addItem({"collimated": "Collimated (in front of lens)",
                                    "converging": "Converging beam (before sensor)"}[p], p)
        self.grating_dist = _spin(0.0, 1000.0, 0.0, 2, 1.0, " mm")
        self.grating_dist.setToolTip("Grating-to-sensor distance (converging-beam placement only)")
        self.disp_angle = _spin(-180.0, 180.0, 90.0, 1, 5.0, " °")
        self.disp_angle.setToolTip("Direction of the +1 order on the sensor: 0° = along a row (+u), "
                                   "90° = down a column (+v)")
        self.orders = QLineEdit()
        self.orders.setToolTip("Diffraction orders to simulate, e.g. '-1, 0, 1, 2' or '-2..2'")
        self.eff_model = QComboBox()
        for m in EFFICIENCY_MODELS:
            self.eff_model.addItem(m, m)
        self.eff_model.setToolTip("blaze: scalar blazed-grating model; constant: per-order values from YAML; "
                                  "table: measured curves from YAML")
        self.blaze_wl = _spin(100.0, 2000.0, 550.0, 1, 10.0, " nm")
        self.peak_eff = _spin(0.0, 1.0, 0.8, 3, 0.05)
        self.blur = _spin(0.0, 50.0, 0.0, 2, 0.25, " px")
        self.blur.setToolTip("Extra Gaussian blur on top of the diffraction-limited PSF (defocus, jitter)")
        self.offset = _spin(-20000.0, 20000.0, 0.0, 1, 50.0, " px")
        self.offset.setToolTip("Move the tracked target along the dispersion axis (pointing offset), e.g. "
                               "negative values leave more room for the +1 order")

        form.addRow("Groove density:", self.grooves)
        form.addRow("Grating placement:", self.placement)
        form.addRow("Grating→sensor:", self.grating_dist)
        form.addRow("Dispersion angle:", self.disp_angle)
        form.addRow("Orders:", self.orders)
        form.addRow("Order efficiency:", self.eff_model)
        form.addRow("Blaze λ:", self.blaze_wl)
        form.addRow("Peak efficiency:", self.peak_eff)
        form.addRow("Extra blur σ:", self.blur)
        form.addRow("Pointing offset:", self.offset)

        self.curves_label = QLabel()
        self.curves_label.setWordWrap(True)
        self.curves_label.setStyleSheet("color: #444; font-size: 9px;")
        form.addRow(self.curves_label)

        cat_row = QHBoxLayout()
        self.cat_label = QLabel()
        self.cat_label.setWordWrap(True)
        self.cat_label.setStyleSheet("font-size: 9px;")
        self.cat_btn = QPushButton("Lines…")
        self.cat_btn.setMaximumWidth(60)
        self.cat_btn.setToolTip("Load a line catalogue YAML (emission column → wavelengths)")
        self.cat_btn.clicked.connect(self._load_catalogue)
        cat_row.addWidget(self.cat_label, 1)
        cat_row.addWidget(self.cat_btn)
        form.addRow(cat_row)

        self.readout = QLabel()
        self.readout.setWordWrap(True)
        self.readout.setStyleSheet("color: #0055aa; font-size: 10px;")
        form.addRow(self.readout)

        self._apply_to_widgets(self._base)
        for w in (self.grooves, self.grating_dist, self.disp_angle, self.blaze_wl, self.peak_eff, self.blur,
                  self.offset):
            w.valueChanged.connect(self._changed)
        self.placement.currentIndexChanged.connect(self._changed)
        self.eff_model.currentIndexChanged.connect(self._changed)
        self.orders.editingFinished.connect(self._changed)
        self._refresh_labels()

    # ------------------------------------------------------------------
    def set_geometry_provider(self, fn: Callable[[], dict]):
        """fn() -> dict(aperture_diameter_m, focal_length_m, pixel_pitch_um, width_px, height_px)"""
        self._geometry_provider = fn
        self._refresh_labels()

    def refresh(self):
        self._refresh_labels()

    def current_config(self) -> FreyaConfig:
        cfg = self._base.copy()
        g = cfg.grating
        g.groove_density_lpmm = self.grooves.value()
        g.placement = self.placement.currentData()
        g.grating_to_sensor_m = self.grating_dist.value() * 1e-3
        g.dispersion_angle_deg = self.disp_angle.value()
        g.orders = parse_orders(self.orders.text())
        g.efficiency_model = self.eff_model.currentData()
        g.blaze_wavelength_nm = self.blaze_wl.value()
        g.peak_efficiency = self.peak_eff.value()
        cfg.optics.extra_blur_sigma_px = self.blur.value()
        cfg.simulation.pointing_offset_px = self.offset.value()
        if self._geometry_provider is not None:
            cfg = cfg.with_geometry(**self._geometry_provider())
        return cfg.validate()

    # ------------------------------------------------------------------
    def _apply_to_widgets(self, cfg: FreyaConfig):
        self._updating = True
        try:
            g = cfg.grating
            self.grooves.setValue(g.groove_density_lpmm)
            self.placement.setCurrentIndex(max(self.placement.findData(g.placement), 0))
            self.grating_dist.setValue(g.grating_to_sensor_m * 1e3)
            self.disp_angle.setValue(g.dispersion_angle_deg)
            self.orders.setText(format_orders(g.orders))
            self.eff_model.setCurrentIndex(max(self.eff_model.findData(g.efficiency_model), 0))
            self.blaze_wl.setValue(g.blaze_wavelength_nm)
            self.peak_eff.setValue(g.peak_efficiency)
            self.blur.setValue(cfg.optics.extra_blur_sigma_px)
            self.offset.setValue(cfg.simulation.pointing_offset_px)
        finally:
            self._updating = False

    def _changed(self, *args):
        if self._updating:
            return
        try:
            parse_orders(self.orders.text())
        except ValueError:
            self.orders.setText(format_orders(self._base.grating.orders))
        self._refresh_labels()
        self.configChanged.emit()

    def _refresh_labels(self):
        cfg = self._base
        if cfg.is_placeholder:
            self.status_label.setText(f"⚠ Config status: {cfg.status.upper()} – values are not yet the "
                                      f"partners' numbers")
            self.status_label.setStyleSheet(PLACEHOLDER_STYLE)
        else:
            self.status_label.setText(f"Config status: {cfg.status}")
            self.status_label.setStyleSheet(FINAL_STYLE)
        self.file_label.setText(f"File: {cfg.source_file or '(built-in defaults)'}")

        is_conv = self.placement.currentData() == "converging"
        self.grating_dist.setEnabled(is_conv)
        model = self.eff_model.currentData()
        self.blaze_wl.setEnabled(model == "blaze")
        self.peak_eff.setEnabled(model == "blaze")

        table_txt = (", ".join(f"m={m}" for m in sorted(cfg.grating.efficiency_table))
                     if cfg.grating.efficiency_table else "none")
        const_txt = ", ".join(f"{m:+d}:{v:.2f}" for m, v in sorted(cfg.grating.constant_efficiency.items()))
        self.curves_label.setText(
            f"QE: {cfg.sensor.quantum_efficiency.describe()}\n"
            f"Lens T: {cfg.optics.transmission.describe()}\n"
            f"Constant η: {const_txt} | table: {table_txt}\n"
            f"Shutter: {cfg.sensor.shutter} (not simulated) | band {cfg.simulation.wavelength_min_nm:.0f}–"
            f"{cfg.simulation.wavelength_max_nm:.0f} nm")
        cols = self.catalogue.columns()
        self.cat_label.setText("Lines: " + (", ".join(self.catalogue.label(c) for c in cols) if cols else "none"))

        try:
            cur = self.current_config()
            parts = []
            for wl in (400.0, 550.0, 777.4):
                s = dispersion_summary(cur, 1, wl)
                if s["valid"]:
                    parts.append(f"{wl:.0f} nm: {s['nm_per_px']:.2f} nm/px, {s['offset_px']:.0f} px")
            self.readout.setText("Order +1 at field centre – " + "; ".join(parts) if parts
                                 else "Order +1 is evanescent for these settings")
        except Exception as exc:
            self.readout.setText(f"Config error: {exc}")

    # ------------------------------------------------------------------
    def _load_yaml(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Freya HSI configuration",
                                              os.path.dirname(self._base.source_file or DEFAULT_CONFIG_PATH),
                                              "YAML (*.yml *.yaml)")
        if not path:
            return
        try:
            self.load_config_file(path)
        except Exception as exc:
            QMessageBox.critical(self, "Configuration error", f"Could not load {path}:\n{exc}")

    def load_config_file(self, path: str):
        cfg = FreyaConfig.from_yaml(path)
        self._base = cfg
        self._apply_to_widgets(cfg)
        self.geometryLoaded.emit({
            "aperture_diameter_m": cfg.optics.aperture_diameter_m,
            "focal_length_m": cfg.optics.focal_length_m,
            "pixel_pitch_um": cfg.sensor.pixel_pitch_um,
            "width_px": cfg.sensor.width_px,
            "height_px": cfg.sensor.height_px,
        })
        self._refresh_labels()
        self.configChanged.emit()

    def _save_yaml(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Freya HSI configuration", "freya_config.yml",
                                              "YAML (*.yml *.yaml)")
        if not path:
            return
        try:
            self.current_config().save_yaml(path)
        except Exception as exc:
            QMessageBox.critical(self, "Save error", str(exc))

    def _load_catalogue(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load line catalogue", os.path.dirname(DEFAULT_CATALOGUE_PATH),
                                              "YAML (*.yml *.yaml)")
        if not path:
            return
        try:
            self.catalogue = LineCatalogue.from_yaml(path)
        except Exception as exc:
            QMessageBox.critical(self, "Catalogue error", f"Could not load {path}:\n{exc}")
            return
        self._refresh_labels()
        self.catalogueChanged.emit()


# ----------------------------------------------------------------------
# Display helpers
# ----------------------------------------------------------------------
def display_array(arr: np.ndarray, log: bool = False) -> np.ndarray:
    """Scale an image for display. RGB previews are normalised to the 99.5th percentile."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3:
        peak = a.max(axis=2)
        nz = peak[peak > 0]
        scale = np.percentile(nz, 99.5) if nz.size else 1.0
        a = a / (scale if scale > 0 else 1.0)
        if log:
            a = np.log10(1.0 + 99.0 * np.clip(a, 0, None)) / 2.0
        return np.clip(a, 0.0, 1.0)
    if log:
        return np.log10(1.0 + np.clip(a, 0, None))
    return a


def ghost_wavelengths(catalogue: LineCatalogue, features: Sequence[str], trace_order: int,
                      orders: Sequence[int], band: Tuple[float, float]) -> List[Tuple[float, str]]:
    """
    Apparent wavelengths at which other orders of the catalogue lines fall on the trace of
    ``trace_order`` (exact on-axis for a collimated grating: lambda_app = m * lambda / n).
    """
    out = []
    for column in features:
        group = catalogue.groups.get(column)
        if group is None:
            continue
        for m in orders:
            if m in (0, trace_order) or np.sign(m) != np.sign(trace_order):
                continue
            wl_app = m * group.mean_wavelength_nm / trace_order
            if band[0] <= wl_app <= band[1]:
                out.append((wl_app, f"{group.label} (m={m:+d})"))
    return out


def draw_spectrum(plot: pg.PlotWidget, curves: Sequence[Tuple[pd.DataFrame, str, str]],
                  catalogue: LineCatalogue, features: Sequence[str], cfg: FreyaConfig, trace_order: int,
                  title: str = ""):
    """
    Plot extracted spectra (list of (dataframe, name, colour)) against wavelength and mark the
    catalogue lines (solid) and other-order ghosts (dashed).
    """
    plot.clear()
    if plot.plotItem.legend is None:
        plot.addLegend(offset=(-10, 10))
    else:
        plot.plotItem.legend.clear()
    plot.setLabel("bottom", f"Wavelength on order {trace_order:+d} trace", units="nm")
    plot.setLabel("left", "Signal per px step (e⁻)")
    plot.setTitle(title)
    plot.showGrid(x=True, y=True, alpha=0.3)
    ymax = 0.0
    for df, name, colour in curves:
        if df is None or df.empty:
            continue
        plot.plot(df["wavelength_nm"].values, df["signal"].values, pen=pg.mkPen(colour, width=1.5), name=name)
        ymax = max(ymax, float(np.nanmax(df["signal"].values)))
    band = (cfg.simulation.wavelength_min_nm, cfg.simulation.wavelength_max_nm)
    for column in features:
        group = catalogue.groups.get(column)
        if group is None:
            continue
        wl = group.mean_wavelength_nm
        rgb = (wavelength_to_rgb(wl) * 255).astype(int).tolist()
        line = pg.InfiniteLine(pos=wl, angle=90, pen=pg.mkPen(rgb, width=1),
                               label=group.label, labelOpts={"position": 0.92, "color": rgb, "rotateAxis": (1, 0)})
        plot.addItem(line)
    for wl_app, label in ghost_wavelengths(catalogue, features, trace_order, cfg.grating.orders, band):
        line = pg.InfiniteLine(pos=wl_app, angle=90, pen=pg.mkPen((160, 160, 160), width=1, style=Qt.DashLine),
                               label=label, labelOpts={"position": 0.75, "color": (160, 160, 160),
                                                       "rotateAxis": (1, 0)})
        plot.addItem(line)
    plot.setXRange(*band, padding=0.01)


# ----------------------------------------------------------------------
# Single-fragment explorer
# ----------------------------------------------------------------------
class SingleFragmentHSITab(QWidget):
    """
    Render one fragment at a known range through the Freya HSI model.

    geometry_provider() -> dict(aperture_diameter_m, focal_length_m, pixel_pitch_um, width_px, height_px)
    geometry_setter(dict) is called when a Freya YAML is loaded (optional)
    exposure_provider() -> exposure time in seconds
    """

    def __init__(self, geometry_provider: Callable[[], dict], exposure_provider: Callable[[], float],
                 geometry_setter: Optional[Callable[[dict], None]] = None, parent=None):
        super().__init__(parent)
        self._geometry_provider = geometry_provider
        self._exposure_provider = exposure_provider
        self.emissions_df = pd.DataFrame()
        self.result = None
        self.spectra: List[Tuple[pd.DataFrame, str, tuple]] = []
        self.spectrum_table = None
        self.products: Dict[str, np.ndarray] = {}
        self.line_spins: Dict[str, QDoubleSpinBox] = {}

        outer = QHBoxLayout(self)

        # ---- controls -------------------------------------------------
        controls = QWidget()
        cl = QVBoxLayout(controls)
        frag = QGroupBox("Fragment")
        ff = QFormLayout(frag)
        self.source_combo = QComboBox()
        self.source_combo.addItem("Manual entry", None)
        self.source_combo.setToolTip("Fill the intensities from a row of the loaded emissions CSV")
        self.source_combo.currentIndexChanged.connect(self._source_selected)
        ff.addRow("Emissions row:", self.source_combo)
        self.range_km = _spin(0.001, 1e6, 500.0, 3, 10.0, " km")
        self.geom_factor = _spin(0.0, 1.0, 1.0, 3, 0.05)
        self.geom_factor.setToolTip("Wavelength-independent factor on all light (e.g. the cos(elevation) correction)")
        self.u0 = _spin(-1e5, 1e5, 0.0, 1, 10.0, " px")
        self.v0 = _spin(-1e5, 1e5, 0.0, 1, 10.0, " px")
        centre_btn = QPushButton("Centre")
        centre_btn.setMaximumWidth(60)
        centre_btn.clicked.connect(self._centre)
        pos_row = QHBoxLayout()
        pos_row.addWidget(self.u0)
        pos_row.addWidget(self.v0)
        pos_row.addWidget(centre_btn)
        ff.addRow("Range:", self.range_km)
        ff.addRow("Geometric factor:", self.geom_factor)
        ff.addRow("Zeroth order (u, v):", pos_row)
        ff.addRow(QLabel("Line intensities [W/sr]:"))
        self.line_holder = QWidget()
        self.line_form = QFormLayout(self.line_holder)
        self.line_form.setContentsMargins(0, 0, 0, 0)
        ff.addRow(self.line_holder)
        self.cont_enable = QCheckBox("Grey-body continuum")
        self.cont_T = _spin(100.0, 20000.0, 2500.0, 0, 100.0, " K")
        self.cont_area = _spin(0.0, 1e6, 0.1, 4, 0.01, " m²")
        self.cont_eps = _spin(0.0, 1.0, 1.0, 3, 0.05)
        ff.addRow(self.cont_enable)
        ff.addRow("Temperature:", self.cont_T)
        ff.addRow("Projected area:", self.cont_area)
        ff.addRow("Emissivity:", self.cont_eps)
        cl.addWidget(frag)

        self.panel = HSIConfigPanel("Freya HSI (slitless grating)")
        self.panel.set_geometry_provider(geometry_provider)
        if geometry_setter is not None:
            self.panel.geometryLoaded.connect(geometry_setter)
        self.panel.catalogueChanged.connect(self._rebuild_line_inputs)
        cl.addWidget(self.panel)

        opts = QGroupBox("Display / output")
        of = QFormLayout(opts)
        self.spec_order = QSpinBox(); self.spec_order.setRange(-5, 5); self.spec_order.setValue(1)
        self.spec_half = QSpinBox(); self.spec_half.setRange(0, 50); self.spec_half.setValue(2)
        self.spec_half.setSuffix(" px")
        self.log_display = QCheckBox("Log display")
        self.log_display.toggled.connect(lambda _: self._update_image())
        self.save_fits = QCheckBox("Also save FITS")
        of.addRow("Spectrum order:", self.spec_order)
        of.addRow("Aperture ±:", self.spec_half)
        of.addRow(self.log_display)
        of.addRow(self.save_fits)
        cl.addWidget(opts)

        btns = QHBoxLayout()
        self.render_btn = QPushButton("Render HSI frame")
        self.render_btn.setStyleSheet("background-color: #0088cc; font-weight: bold; padding: 6px;")
        self.render_btn.clicked.connect(self.render)
        self.save_btn = QPushButton("Save…")
        self.save_btn.setEnabled(False)
        self.save_btn.setToolTip("Save _HSI_electrons.npy (load it in the Sensor Simulator), tables and metadata")
        self.save_btn.clicked.connect(self.save)
        btns.addWidget(self.render_btn)
        btns.addWidget(self.save_btn)
        cl.addLayout(btns)
        cl.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        scroll.setMinimumWidth(380)
        scroll.setMaximumWidth(480)
        outer.addWidget(scroll)

        # ---- views ----------------------------------------------------
        views = QSplitter(Qt.Vertical)
        img_box = QWidget()
        il = QVBoxLayout(img_box)
        il.setContentsMargins(0, 0, 0, 0)
        self.product_combo = QComboBox()
        self.product_combo.currentIndexChanged.connect(self._update_image)
        il.addWidget(self.product_combo)
        self.image_view = pg.ImageView()
        self.image_view.ui.roiBtn.hide()
        self.image_view.ui.menuBtn.hide()
        il.addWidget(self.image_view, 1)
        views.addWidget(img_box)
        self.plot = pg.PlotWidget()
        views.addWidget(self.plot)
        table_box = QWidget()
        tl = QVBoxLayout(table_box)
        tl.setContentsMargins(0, 0, 0, 0)
        self.summary = QLabel("Set the fragment and press 'Render HSI frame'.")
        self.summary.setWordWrap(True)
        tl.addWidget(self.summary)
        self.table = QTableWidget()
        tl.addWidget(self.table, 1)
        views.addWidget(table_box)
        views.setSizes([450, 300, 200])
        outer.addWidget(views, 1)

        self._rebuild_line_inputs()
        self._centre()

    # ------------------------------------------------------------------
    def set_emissions(self, df: pd.DataFrame):
        """Offer the rows of a loaded emissions table as fragment presets."""
        self.emissions_df = df.copy() if df is not None else pd.DataFrame()
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        self.source_combo.addItem("Manual entry", None)
        for idx, row in self.emissions_df.iterrows():
            label = f"Assembly {row.get('Assembly_ID', '?')}"
            if "Iteration" in row:
                label += f", iteration {row['Iteration']}"
            self.source_combo.addItem(label, idx)
        self.source_combo.blockSignals(False)

    def _rebuild_line_inputs(self):
        old = {c: s.value() for c, s in self.line_spins.items()}
        while self.line_form.rowCount():
            self.line_form.removeRow(0)
        self.line_spins = {}
        for column in self.panel.catalogue.columns():
            spin = _spin(0.0, 1e12, old.get(column, 0.0), 6, 1.0)
            spin.setToolTip(column)
            self.line_spins[column] = spin
            self.line_form.addRow(self.panel.catalogue.label(column) + ":", spin)

    def _source_selected(self, _index=None):
        idx = self.source_combo.currentData()
        if idx is None or self.emissions_df.empty:
            return
        row = self.emissions_df.loc[idx]
        for column, spin in self.line_spins.items():
            try:
                val = float(row.get(column, 0.0))
            except (TypeError, ValueError):
                val = 0.0
            spin.setValue(val if np.isfinite(val) and val > 0 else 0.0)
        cc = self.panel.catalogue.continuum_columns
        try:
            T, area = float(row.get(cc.temperature_K, np.nan)), float(row.get(cc.area_m2, np.nan))
        except (TypeError, ValueError):
            T = area = np.nan
        has_cont = np.isfinite(T) and np.isfinite(area) and T > 0 and area > 0
        self.cont_enable.setChecked(bool(has_cont))
        if has_cont:
            self.cont_T.setValue(T)
            self.cont_area.setValue(area)
            eps = row.get(cc.emissivity, np.nan)
            try:
                if np.isfinite(float(eps)):
                    self.cont_eps.setValue(float(eps))
            except (TypeError, ValueError):
                pass

    def _centre(self):
        g = self._geometry_provider()
        self.u0.setValue(g["width_px"] / 2.0)
        self.v0.setValue(g["height_px"] / 2.0)

    # ------------------------------------------------------------------
    def _source(self) -> PointSource:
        lines = {c: s.value() for c, s in self.line_spins.items() if s.value() > 0}
        cont = self.cont_enable.isChecked() and self.cont_area.value() > 0
        return PointSource(source_id=1, u_px=self.u0.value(), v_px=self.v0.value(),
                           range_m=self.range_km.value() * 1e3, lines=lines,
                           continuum_T_K=self.cont_T.value() if cont else None,
                           continuum_area_m2=self.cont_area.value() if cont else 0.0,
                           continuum_emissivity=self.cont_eps.value(), geometric_factor=self.geom_factor.value(),
                           label=self.source_combo.currentText())

    def render(self):
        try:
            cfg = self.panel.current_config()
        except Exception as exc:
            QMessageBox.warning(self, "HSI configuration", f"Invalid settings:\n{exc}")
            return
        src = self._source()
        if not src.lines and not src.has_continuum:
            QMessageBox.warning(self, "No emission", "Enter at least one line intensity or enable the continuum.")
            return
        cat = self.panel.catalogue
        exposure = float(self._exposure_provider())
        order = int(self.spec_order.value()) or 1
        half = int(self.spec_half.value())
        res = render_frame([src], cfg, cat, exposure, keep_feature_layers=True, keep_order_layers=True,
                           rgb_preview=True)
        pure = render_frame([src], cfg, cat, exposure, orders=[order], keep_feature_layers=False, rgb_preview=False)
        u0, v0 = apply_pointing_offset(cfg, src.u_px, src.v_px)
        all_spec = extract_trace(res.electrons, cfg, u0, v0, order, half)
        own_spec = extract_trace(pure.electrons, cfg, u0, v0, order, half)
        self.spectra = [(all_spec, "All orders", (255, 200, 0)), (own_spec, f"Order {order:+d} only", (0, 200, 255))]
        self.spectrum_table = None
        if not all_spec.empty:
            self.spectrum_table = all_spec.rename(columns={"signal": "signal_all_orders"})
            self.spectrum_table["signal_this_order"] = own_spec["signal"].values
            self.spectrum_table.insert(0, "order", order)
            self.spectrum_table.insert(1, "aperture_half_width_px", half)
        self.result = res

        self.products = {"electrons": res.electrons, "photons": res.photons, "rgb": res.rgb_preview}
        names = [("Expected e⁻", "electrons"), ("Photons on detector", "photons"), ("Wavelength-coloured", "rgb")]
        for m, layer in sorted(res.layers_by_order.items()):
            self.products[f"order:{m}"] = layer
            names.append((f"Order {m:+d} only – e⁻", f"order:{m}"))
        for feature, layer in res.layers_by_feature.items():
            self.products[f"feature:{feature}"] = layer
            names.append((("Continuum" if feature == "continuum" else cat.label(feature)) + " – e⁻",
                          f"feature:{feature}"))
        previous = self.product_combo.currentData()
        self.product_combo.blockSignals(True)
        self.product_combo.clear()
        for text, key in names:
            self.product_combo.addItem(text, key)
        idx = self.product_combo.findData(previous)
        self.product_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.product_combo.blockSignals(False)
        self._update_image()

        draw_spectrum(self.plot, self.spectra, cat, res.meta.get("features", []), cfg, order,
                      title=f"{self.range_km.value():.1f} km, t = {exposure:g} s, ±{half} px")
        self._fill_table(res)
        s = res.sources.iloc[0]
        per_order = ", ".join(f"{m:+d}: {s[f'electrons_order_{m:+d}']:.3g}" for m in res.orders)
        disp = dispersion_summary(cfg, 1, 550.0)
        warn = ("  ⚠ PLACEHOLDER parameters." if cfg.is_placeholder else "")
        self.summary.setText(
            f"Total on sensor: {s['electrons_on_sensor']:.4g} e⁻ (of {s['electrons_expected']:.4g} e⁻ into the "
            f"simulated orders) | per order: {per_order} | peak pixel {res.electrons.max():.4g} e⁻ | "
            f"order +1 at 550 nm: {disp.get('nm_per_px', float('nan')):.3f} nm/px.{warn}")
        self.save_btn.setEnabled(True)

    def _update_image(self, *args):
        key = self.product_combo.currentData()
        arr = self.products.get(key)
        if arr is None:
            self.image_view.clear()
            return
        self.image_view.setImage(display_array(arr, self.log_display.isChecked()), autoLevels=True, autoRange=True)

    def _fill_table(self, res):
        cols = ["label", "wavelength_nm", "order", "u_px", "v_px", "on_sensor", "order_efficiency", "qe",
                "electrons_captured"]
        df = res.placements[cols]
        self.table.clear()
        self.table.setRowCount(len(df))
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(["line", "λ [nm]", "order", "u [px]", "v [px]", "on sensor", "η",
                                              "QE", "e⁻ on sensor"])
        for i, (_, row) in enumerate(df.iterrows()):
            for j, c in enumerate(cols):
                v = row[c]
                text = (f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v))
                self.table.setItem(i, j, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()

    def save(self):
        if self.result is None:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Select output directory for the HSI frame", "")
        if not out_dir:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"hsi_fragment_R{self.range_km.value():.0f}km_{stamp}"
        src = self._source()
        meta = {"mode": "single fragment", "range_km": self.range_km.value(),
                "geometric_factor": self.geom_factor.value(), "zeroth_order_px": [src.u_px, src.v_px],
                "line_intensities_W_sr": src.lines,
                "continuum": ({"T_K": src.continuum_T_K, "area_m2": src.continuum_area_m2,
                               "emissivity": src.continuum_emissivity} if src.has_continuum else None),
                "emissions_row": self.source_combo.currentText(),
                "line_catalogue_file": self.panel.catalogue.source_file}
        try:
            written = save_frame_products(self.result, out_dir, base, metadata=meta, save_npy=True,
                                          save_fits=self.save_fits.isChecked(), spectrum=self.spectrum_table)
        except Exception as exc:
            QMessageBox.critical(self, "Save error", str(exc))
            return
        QMessageBox.information(self, "Saved", f"Saved to {out_dir}:\n" +
                                "\n".join(os.path.basename(p) for p in written))
