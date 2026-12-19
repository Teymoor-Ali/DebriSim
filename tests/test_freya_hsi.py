"""
Validation tests for the Freya slitless HSI engine.

Run from the repository root:
    python -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freya_hsi import (Curve, FreyaConfig, LineCatalogue, PointSource, apply_pointing_offset,  # noqa: E402
                       diffracted_positions, dispersion_summary, extract_trace, greybody_intensity,
                       order_efficiency, parse_orders, photon_energy_J, principal_point, render_frame,
                       save_frame_products, source_from_row)

H_PLANCK = 6.62607015e-34
C_LIGHT = 299792458.0


def make_cfg(**changes):
    """Small, fully specified configuration (independent of the placeholder YAML)."""
    cfg = FreyaConfig.from_dict({
        "status": "test",
        "optics": {"aperture_diameter_m": 0.04, "focal_length_m": 0.05, "transmission": 1.0,
                   "psf_model": "diffraction", "extra_blur_sigma_px": 0.0},
        "grating": {"groove_density_lpmm": 300, "placement": "collimated", "dispersion_angle_deg": 90,
                    "orders": [-1, 0, 1, 2], "efficiency_model": "constant",
                    "constant_efficiency": {-1: 0.05, 0: 0.10, 1: 0.60, 2: 0.05}},
        "sensor": {"pixel_pitch_um": 15.04, "width_px": 400, "height_px": 3000, "quantum_efficiency": 0.5},
        "simulation": {"wavelength_min_nm": 350, "wavelength_max_nm": 1000},
    })
    for path, value in changes.items():
        obj = cfg
        parts = path.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        setattr(obj, parts[-1], value)
    return cfg.validate()


def make_catalogue(lines):
    return LineCatalogue.from_dict({"lines": {k: {"wavelengths_nm": v} for k, v in lines.items()}})


class GratingGeometry(unittest.TestCase):
    def test_zeroth_order_is_undeviated(self):
        for placement, dist in (("collimated", 0.0), ("converging", 0.02)):
            cfg = make_cfg(**{"grating.placement": placement, "grating.grating_to_sensor_m": dist,
                              "grating.dispersion_angle_deg": 33.0})
            rng = np.random.default_rng(1)
            u0 = rng.uniform(0, 400, 50)
            v0 = rng.uniform(0, 3000, 50)
            wl = rng.uniform(350, 1000, 50)
            u, v, valid = diffracted_positions(cfg, u0, v0, wl, 0)
            self.assertTrue(valid.all())
            np.testing.assert_allclose(u, u0, atol=1e-9)
            np.testing.assert_allclose(v, v0, atol=1e-9)

    def test_on_axis_matches_grating_equation(self):
        cfg = make_cfg()
        cx, cy = principal_point(cfg)
        d = 1e-3 / 300
        for m in (1, 2, -1):
            for wl in (394.512, 550.0, 777.408):
                theta = np.arcsin(m * wl * 1e-9 / d)
                expected_px = 0.05 * np.tan(theta) / 15.04e-6
                u, v, valid = diffracted_positions(cfg, cx, cy, wl, m)
                self.assertTrue(bool(valid))
                self.assertAlmostEqual(float(u), cx, places=9)
                self.assertAlmostEqual(float(v) - cy, expected_px, places=6)

    def test_off_axis_in_dispersion_plane(self):
        """Field angle alpha along the dispersion axis: sin(theta_m) = sin(alpha) + m lambda / d."""
        cfg = make_cfg()
        cx, cy = principal_point(cfg)
        d = 1e-3 / 300
        f, p = 0.05, 15.04e-6
        for v0 in (100.0, 900.0, 2500.0):
            alpha = np.arctan((v0 - cy) * p / f)
            for m, wl in ((1, 777.408), (-1, 394.512), (2, 500.0)):
                theta = np.arcsin(np.sin(alpha) + m * wl * 1e-9 / d)
                u, v, valid = diffracted_positions(cfg, cx, v0, wl, m)
                self.assertAlmostEqual(float(v), cy + f * np.tan(theta) / p, places=6)
                self.assertAlmostEqual(float(u), cx, places=9)

    def test_converging_beam_offset(self):
        cfg = make_cfg(**{"grating.placement": "converging", "grating.grating_to_sensor_m": 0.02})
        cx, cy = principal_point(cfg)
        d = 1e-3 / 300
        theta = np.arcsin(777.408e-9 / d)
        u, v, _ = diffracted_positions(cfg, cx, cy, 777.408, 1)
        self.assertAlmostEqual(float(v) - cy, 0.02 * np.tan(theta) / 15.04e-6, places=6)

    def test_plus_minus_first_order_symmetric_on_axis(self):
        cfg = make_cfg(**{"grating.dispersion_angle_deg": 30.0})
        cx, cy = principal_point(cfg)
        up, vp, _ = diffracted_positions(cfg, cx, cy, 600.0, 1)
        um, vm, _ = diffracted_positions(cfg, cx, cy, 600.0, -1)
        self.assertAlmostEqual(float(up + um) / 2, cx, places=9)
        self.assertAlmostEqual(float(vp + vm) / 2, cy, places=9)
        # direction follows the dispersion angle
        self.assertAlmostEqual(np.degrees(np.arctan2(float(vp - cy), float(up - cx))), 30.0, places=9)

    def test_evanescent_order_is_dropped(self):
        cfg = make_cfg(**{"grating.groove_density_lpmm": 1500.0})   # 2 * 777 nm / 666.7 nm > 1
        cx, cy = principal_point(cfg)
        u, v, valid = diffracted_positions(cfg, cx, cy, 777.408, 2)
        self.assertFalse(bool(valid))
        self.assertTrue(np.isnan(u) and np.isnan(v))

    def test_dispersion_summary(self):
        cfg = make_cfg()
        s = dispersion_summary(cfg, 1, 550.0)
        d = 1e-3 / 300
        theta = np.arcsin(550e-9 / d)
        px_per_nm = 0.05 / (d * np.cos(theta) ** 3) * 1e-9 / 15.04e-6   # d(f tan theta)/d lambda
        self.assertAlmostEqual(s["px_per_nm"], px_per_nm, delta=1e-6 * px_per_nm)

    def test_pointing_offset(self):
        cfg = make_cfg(**{"simulation.pointing_offset_px": -300.0, "grating.dispersion_angle_deg": 90.0})
        u, v = apply_pointing_offset(cfg, 200.0, 1500.0)
        self.assertAlmostEqual(float(u), 200.0, places=9)
        self.assertAlmostEqual(float(v), 1200.0, places=9)


class Efficiency(unittest.TestCase):
    def test_blaze_model(self):
        cfg = make_cfg(**{"grating.efficiency_model": "blaze", "grating.blaze_wavelength_nm": 550.0,
                          "grating.peak_efficiency": 0.8})
        self.assertAlmostEqual(float(order_efficiency(cfg, 550.0, 1)), 0.8, places=12)
        self.assertAlmostEqual(float(order_efficiency(cfg, 550.0, 0)), 0.0, places=12)
        # scalar theory: all orders together carry the peak efficiency at any wavelength
        for wl in (394.5, 777.4, 950.0):
            total = sum(float(order_efficiency(cfg, wl, m)) for m in range(-400, 401))
            self.assertAlmostEqual(total, 0.8, places=3)

    def test_table_model(self):
        cfg = make_cfg(**{"grating.efficiency_model": "table",
                          "grating.efficiency_table": {1: Curve([400, 800], [0.4, 0.8], extrapolate="zero")}})
        self.assertAlmostEqual(float(order_efficiency(cfg, 600.0, 1)), 0.6, places=12)
        self.assertEqual(float(order_efficiency(cfg, 600.0, 0)), 0.0)
        self.assertEqual(float(order_efficiency(cfg, 900.0, 1)), 0.0)


class Rendering(unittest.TestCase):
    def test_regression_against_filter_imager(self):
        """
        Order 0 only, 100 % efficiency, constant transmission = old filter T, constant QE:
        the engine must give exactly the electrons of the old OI / combined-Al formula
        I / R^2 * A * T * t / (h c / lambda) * QE * cos_factor.
        """
        I_oi, I_al1, I_al2 = 37.5, 12.0, 8.0
        R, t, D, cosf = 612.3e3, 0.8, 0.04, 0.91
        A = np.pi * (D / 2) ** 2
        cases = [("OI", {"OI_emissions_atomic": I_oi}, 777.3, 0.78, 0.3, I_oi),
                 ("Al", {"AlI_1_emissions_atomic": I_al1, "AlI_2_emissions_atomic": I_al2}, 395.0, 0.33, 0.7,
                  I_al1 + I_al2)]
        for name, lines, wl, T, qe, I_tot in cases:
            cfg = make_cfg(**{"grating.orders": [0], "grating.constant_efficiency": {0: 1.0},
                              "optics.transmission": Curve.constant(T),
                              "sensor.quantum_efficiency": Curve.constant(qe)})
            cat = make_catalogue({k: [wl] for k in lines})
            src = PointSource(7, 123.0, 2001.0, R, lines=lines, geometric_factor=cosf)
            fr = render_frame([src], cfg, cat, t)
            old = I_tot / R ** 2 * A * T * t / (H_PLANCK * C_LIGHT / (wl * 1e-9)) * qe * cosf
            self.assertAlmostEqual(fr.electrons[2001, 123] / old, 1.0, places=10, msg=name)
            self.assertAlmostEqual(fr.electrons.sum() / old, 1.0, places=10, msg=name)

    def test_flux_conservation_all_orders(self):
        cfg = make_cfg(**{"optics.extra_blur_sigma_px": 1.7,
                          "sensor.quantum_efficiency": Curve([350, 1000], [0.8, 0.2])})
        cat = make_catalogue({"A": [450.0], "B": [700.0, 701.0]})
        cx, cy = principal_point(cfg)
        src = PointSource(1, cx, 900.0, 300e3, lines={"A": 5.0, "B": 9.0})
        fr = render_frame([src], cfg, cat, 0.25, keep_order_layers=True)
        A = np.pi * 0.02 ** 2
        expected = 0.0
        for name, I, wls in (("A", 5.0, [450.0]), ("B", 9.0, [700.0, 701.0])):
            for wl in wls:
                ph = I / len(wls) / (300e3) ** 2 * A * 0.25 / photon_energy_J(wl)
                qe = np.interp(wl, [350, 1000], [0.8, 0.2])
                expected += ph * qe * (0.05 + 0.10 + 0.60 + 0.05)
        self.assertTrue(fr.placements.on_sensor.all())
        self.assertAlmostEqual(fr.electrons.sum() / expected, 1.0, places=6)
        self.assertAlmostEqual(fr.placements.electrons_captured.sum() / expected, 1.0, places=6)
        for m, eta in ((-1, 0.05), (0, 0.10), (1, 0.60), (2, 0.05)):
            self.assertAlmostEqual(float(fr.layers_by_order[m].sum()) / (expected * eta / 0.80), 1.0, places=4)

    def test_off_sensor_light_is_lost_and_reported(self):
        cfg = make_cfg(**{"sensor.height_px": 1300})
        cat = make_catalogue({"OI": [777.4]})
        cx, cy = principal_point(cfg)
        fr = render_frame([PointSource(1, cx, cy, 1e5, lines={"OI": 1.0})], cfg, cat, 1.0)
        on = fr.placements[fr.placements.on_sensor]
        self.assertEqual(sorted(on.order.tolist()), [0])            # +-1 and +2 fall outside 1300 rows
        self.assertAlmostEqual(fr.electrons.sum() / on.electrons.sum(), 1.0, places=9)
        self.assertAlmostEqual(float(fr.sources.electrons_on_sensor[0]) / fr.electrons.sum(), 1.0, places=9)

    def test_psf_width_and_centroid(self):
        cfg = make_cfg(**{"optics.extra_blur_sigma_px": 2.0, "grating.orders": [0]})
        cat = make_catalogue({"L": [600.0]})
        fr = render_frame([PointSource(1, 200.3, 1500.6, 1e5, lines={"L": 1.0})], cfg, cat, 1.0)
        img = fr.electrons
        vv, uu = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        tot = img.sum()
        cu, cv = (img * uu).sum() / tot, (img * vv).sum() / tot
        self.assertAlmostEqual(cu, 200.3, places=5)
        self.assertAlmostEqual(cv, 1500.6, places=5)
        var_u = (img * (uu - cu) ** 2).sum() / tot
        sigma_diff = 0.42 * 600e-9 * (0.05 / 0.04) / 15.04e-6
        self.assertAlmostEqual(var_u, 4.0 + sigma_diff ** 2 + 1.0 / 12.0, delta=0.01)  # + pixel box

    def test_continuum_integral(self):
        cfg = make_cfg(**{"grating.orders": [0], "grating.constant_efficiency": {0: 1.0}})
        cat = make_catalogue({})
        T, area, R, t = 2200.0, 0.3, 4e5, 0.5
        fr = render_frame([PointSource(1, 200, 1500, R, continuum_T_K=T, continuum_area_m2=area)], cfg, cat, t)
        wl = np.linspace(350, 1000, 200001)
        integrand = greybody_intensity(wl, T, area) / photon_energy_J(wl)
        photons = np.trapezoid(integrand, wl) / R ** 2 * np.pi * 0.02 ** 2 * t
        self.assertAlmostEqual(fr.photons.sum() / photons, 1.0, places=4)
        self.assertIn("continuum", fr.layers_by_feature)

    def test_continuum_trace_is_smooth(self):
        """
        Regression: continuum samples must not alias against the pixel grid (comb ripple).
        Row/column traces must be smooth even with the ideal (sub-pixel) PSF.  Strongly tilted
        traces are genuinely pixelated while the PSF is undersampled, so they are checked with a
        realistic 1 px blur.
        """
        for angle, blur in ((90.0, 0.0), (0.0, 0.0), (5.0, 0.0), (30.0, 1.0), (45.0, 1.0)):
            cfg = make_cfg(**{"grating.orders": [1, 2], "grating.dispersion_angle_deg": angle,
                              "sensor.width_px": 3000, "sensor.height_px": 3000,
                              "optics.extra_blur_sigma_px": blur})
            cx, cy = principal_point(cfg)
            fr = render_frame([PointSource(1, cx - 1000 * np.cos(np.radians(angle)),
                                           cy - 1000 * np.sin(np.radians(angle)), 4e5,
                                           continuum_T_K=6000.0, continuum_area_m2=1.0)],
                              cfg, make_catalogue({}), 1.0, orders=[1])
            spec = extract_trace(fr.electrons, cfg, cx - 1000 * np.cos(np.radians(angle)),
                                 cy - 1000 * np.sin(np.radians(angle)), order=1, half_width_px=3,
                                 wavelength_min_nm=450, wavelength_max_nm=750)
            s = spec.signal.values
            curvature = np.abs(s[2:] - 2 * s[1:-1] + s[:-2]) / s[1:-1]
            self.assertLess(curvature.max(), 0.01, msg=f"dispersion angle {angle}")
            full = extract_trace(fr.electrons, cfg, cx - 1000 * np.cos(np.radians(angle)),
                                 cy - 1000 * np.sin(np.radians(angle)), order=1, half_width_px=4)
            self.assertGreater(full.signal.sum() / fr.electrons.sum(), 0.998, msg=f"flux, angle {angle}")

    def test_unknown_columns_warn(self):
        cfg = make_cfg()
        fr = render_frame([PointSource(1, 200, 1500, 1e5, lines={"Xx_emissions": 1.0})], cfg,
                          make_catalogue({"OI": [777.4]}), 1.0)
        self.assertEqual(fr.electrons.sum(), 0.0)
        self.assertTrue(any("Xx_emissions" in w for w in fr.warnings))

    def test_extracted_spectrum_finds_lines(self):
        cfg = make_cfg(**{"grating.orders": [0, 1]})
        cat = make_catalogue({"Al": [394.512], "OI": [777.408]})
        cx, cy = principal_point(cfg)
        fr = render_frame([PointSource(1, cx, 600.0, 2e5, lines={"Al": 2.0, "OI": 3.0})], cfg, cat, 1.0)
        spec = extract_trace(fr.electrons, cfg, cx, 600.0, order=1, half_width_px=2)
        disp = dispersion_summary(cfg, 1, 600.0)["nm_per_px"]
        for wl in (394.512, 777.408):
            win = spec[(spec.wavelength_nm > wl - 5) & (spec.wavelength_nm < wl + 5)]
            peak = float(win.wavelength_nm[win.signal.idxmax()])
            self.assertLess(abs(peak - wl), 1.0 * disp)
        # the extraction recovers the first-order flux
        first = fr.placements[fr.placements.order == 1].electrons.sum()
        self.assertAlmostEqual(spec.signal.sum() / first, 1.0, places=2)

    def test_default_files_load(self):
        cfg = FreyaConfig.default()
        cat = LineCatalogue.default()
        self.assertTrue(cfg.is_placeholder)
        self.assertIn("OI_emissions_atomic", cat.columns())
        self.assertAlmostEqual(float(cfg.sensor.quantum_efficiency(777.3)), 0.3)
        self.assertAlmostEqual(float(cfg.sensor.quantum_efficiency(395.0)), 0.7)
        row = {"OI_emissions_atomic": 4.0, "AlI_1_emissions_atomic": "nan", "Temperature_K": 2000,
               "Emitting_area_m2": 0.1}
        src = source_from_row(row, cat, 3, 10.0, 20.0, 1e5)
        self.assertEqual(src.lines, {"OI_emissions_atomic": 4.0})
        self.assertTrue(src.has_continuum)


class ConfigAndIO(unittest.TestCase):
    def test_parse_orders(self):
        self.assertEqual(parse_orders("-1, 0, 1, 2"), [-1, 0, 1, 2])
        self.assertEqual(parse_orders("-2..2"), [-2, -1, 0, 1, 2])
        self.assertEqual(parse_orders("1 0 1"), [0, 1])

    def test_yaml_round_trip(self):
        cfg = make_cfg(**{"sensor.quantum_efficiency": Curve([400, 900], [0.7, 0.2]),
                          "grating.efficiency_model": "table",
                          "grating.efficiency_table": {1: Curve([400, 800], [0.5, 0.7]),
                                                       0: Curve([400, 800], [0.1, 0.1])}})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cfg.yml")
            cfg.save_yaml(path)
            back = FreyaConfig.from_yaml(path)
        self.assertEqual(back.to_dict(), cfg.to_dict())

    def test_curve_from_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "qe.csv"), "w") as fh:
                fh.write("wavelength_nm,value\n400,0.5\n800,0.9\n")
            with open(os.path.join(tmp, "cfg.yml"), "w") as fh:
                fh.write("sensor:\n  quantum_efficiency: {file: qe.csv}\n")
            cfg = FreyaConfig.from_yaml(os.path.join(tmp, "cfg.yml"))
        self.assertAlmostEqual(float(cfg.sensor.quantum_efficiency(600)), 0.7)

    def test_save_products(self):
        cfg = make_cfg()
        cat = make_catalogue({"OI": [777.4]})
        fr = render_frame([PointSource(1, 200, 1000, 1e5, lines={"OI": 1.0})], cfg, cat, 1.0)
        try:
            import astropy  # noqa: F401
            want_fits = True
        except ImportError:
            want_fits = False
        with tempfile.TemporaryDirectory() as tmp:
            paths = save_frame_products(fr, tmp, "frame", metadata={"satellite": "SAT-1"},
                                        save_npy=True, save_fits=want_fits)
            names = sorted(os.path.basename(p) for p in paths)
            self.assertIn("frame_HSI_electrons.npy", names)
            arr = np.load(os.path.join(tmp, "frame_HSI_electrons.npy"))
            self.assertEqual(arr.shape, (3000, 400))
            self.assertEqual(arr.dtype, np.float32)
            np.testing.assert_allclose(arr.sum(), fr.electrons.sum(), rtol=1e-5)
            with open(os.path.join(tmp, "frame_HSI_metadata.json")) as fh:
                meta = json.load(fh)
            self.assertEqual(meta["run"]["satellite"], "SAT-1")
            if want_fits:
                from astropy.io import fits
                with fits.open(os.path.join(tmp, "frame_HSI.fits")) as hdul:
                    self.assertEqual(hdul[0].header["GROOVES"], 300.0)
                    self.assertEqual(hdul["PHOTONS"].data.shape, (3000, 400))
                    self.assertEqual(len(hdul["PLACEMENTS"].data), 4)


if __name__ == "__main__":
    unittest.main()
