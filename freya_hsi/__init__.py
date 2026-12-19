"""
freya_hsi - slitless hyperspectral camera model for DebriSim (Freya mission).

Typical use::

    from freya_hsi import FreyaConfig, LineCatalogue, PointSource, render_frame

    cfg = FreyaConfig.default()             # placeholder parameters (freya_placeholder.yml)
    cat = LineCatalogue.default()           # emission columns -> wavelengths (line_catalogue.yml)
    src = PointSource(source_id=1, u_px=798, v_px=1196, range_m=500e3,
                      lines={"OI_emissions_atomic": 50.0, "AlI_1_emissions_atomic": 20.0})
    frame = render_frame([src], cfg, cat, exposure_s=0.1)
    frame.electrons        # 2-D expected photo-electrons (QE applied)
"""
from .config import (Curve, FreyaConfig, GratingConfig, OpticsConfig, SensorConfig, SimulationConfig,
                     DEFAULT_CONFIG_PATH, format_orders, parse_orders)
from .spectra import (LineCatalogue, LineGroup, PointSource, DEFAULT_CATALOGUE_PATH, greybody_intensity,
                      photon_energy_J, planck_radiance, source_from_row, wavelength_to_rgb)
from .dispersion import (FrameResult, apply_pointing_offset, continuum_wavelength_grid, diffracted_positions,
                         dispersion_axes, dispersion_summary, extract_trace, max_dispersion_offset_px,
                         order_efficiency, principal_point, psf_sigma_px, render_frame, simplified_background)
from .io import HSI_TAG, save_frame_products

__all__ = [
    "Curve", "FreyaConfig", "GratingConfig", "OpticsConfig", "SensorConfig", "SimulationConfig",
    "DEFAULT_CONFIG_PATH", "format_orders", "parse_orders",
    "LineCatalogue", "LineGroup", "PointSource", "DEFAULT_CATALOGUE_PATH", "greybody_intensity",
    "photon_energy_J", "planck_radiance", "source_from_row", "wavelength_to_rgb",
    "FrameResult", "apply_pointing_offset", "continuum_wavelength_grid", "diffracted_positions",
    "dispersion_axes", "dispersion_summary", "extract_trace", "max_dispersion_offset_px",
    "order_efficiency", "principal_point", "psf_sigma_px", "render_frame", "simplified_background",
    "HSI_TAG", "save_frame_products",
]
