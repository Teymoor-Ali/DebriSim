# DebriSim – Space Debris Tracking / Emission Simulator & Sensor Simulation

## Overview
DebriSim is a Python-based application for **space-situational awareness**, debris tracking, and satellite mission planning. It delivers real-time 3D visualisation, precise coordinate-system transformations, and detailed sensor modelling.

### Key Capabilities
- **Satellite Constellation Management** – Design and simulate Walker constellations  
- **Real-time 3D Visualisation** – Interactive Earth-centred scene with accurate orbital mechanics  
- **Freya Hyperspectral Camera** – Slitless diffraction-grating imager: every fragment is dispersed into its spectrum on the detector (see [Freya HSI](#freya-hsi-slitless-grating-camera))  
- **Debris-Detection Simulation** – Photon-to-electron conversion modelling for optical sensors  
- **Visibility Analysis** – Two-horizon access criterion with Earth-occlusion calculations  
- **Data Pipeline** – Import/export debris and emissions data in multiple formats  
- **Sensor Simulation** – Simulates sensor noise with the Pyxel library  

---

## Features

### Core Modules
| Module               | Description                                                                      |
|----------------------|----------------------------------------------------------------------------------|
| **Satellite Manager**| Define orbital elements, generate Walker constellations, propagate orbits        |
| **3D Visualisation** | Real-time Earth view with satellite tracks and debris rendering                   |
| **Debris Tracking**  | Load & process debris trajectories with precise coordinate transforms             |
| **Photon Conversion**| Render the Freya slitless HSI frame (grating orders, PSF, QE(λ), spectra)         |
| **Visibility Analysis**| Compute access periods using advanced geometric algorithms                     |
| **Data Export**      | CSV, NumPy, FITS, plus full metadata preservation                                 |

---

### Python Dependencies
```
numpy==2.2.6
pandas==2.3.0
astropy==7.1.0
poliastro==0.7.0
PyQt5==5.15.11
pyqtgraph==0.13.7
matplotlib==3.10.3
qt-material==2.17
openpyxl==3.1.5
xlrd==2.0.2
scipy==1.16.0
PyOpenGL==3.1.9
pyxel_sim==2.11.2
PyYAML==6.0.2
numba==0.61.2
pillow==11.3.0
xarray==2025.7.0
```

---

## Installation

### Option 1 — Clone (Recommended)
```bash
git clone https://github.com/yourusername/debrisim.git
cd debrisim

# Set up a virtual environment
python -m venv debrisim-env
# Windows:
debrisim-env\Scripts\activate
# macOS / Linux:
source debrisim-env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Option 2 — Direct Download
```bash
# Download the release archive and extract
wget https://github.com/yourusername/debrisim/releases/latest -O debrisim.zip
unzip debrisim.zip && cd debrisim

# (Optional) Download NASA Blue Marble texture
wget https://visibleearth.nasa.gov/images/57752/.../57753l -O earth.jpg
```

---

## Usage — Quick Start
### A) Satellite Simulator
1. **Earth Texture** – Place `earth.jpg` (NASA Blue Marble) in the project root.  
2. **Define Satellites** – *Satellites Tab →* add a manual satellite or generate a **Walker constellation**. Configure `a, e, i, RAAN, ω, ν`.  
3. **Load Debris Data** – *Debris Tab →* load CSV/Excel with columns `Time, Iteration, Assembly_ID, Latitude, Longitude, Altitude`.  
4. **Import Emissions** – *Emissions Tab →* load intensity data in W/sr. Columns named in `freya_hsi/line_catalogue.yml` are used (default `OI_emissions_atomic`, `AlI_1/2_emissions_atomic`); other emission columns are listed as ignored until you add their wavelengths to the catalogue. Optional thermal continuum: `Temperature_K`, `Emitting_area_m2`, `Emissivity`.  
5. **Visualise** – *Visualisation Tab →* inspect the 3‑D Earth scene; choose target & epoch.  
6. **Analyse Visibility** – *Visibility Analysis Tab →* run **Two-Horizon** analysis; export access periods/matrices.  
7. **Photon Conversion Tab**

      **Select Satellite** – Choose observing satellite from dropdown.  
      **Track Debris** – Select debris object to center camera on.  
      **Configure Sensor** – Set aperture, focal length, pixel pitch, sensor size, exposure time.  
      **Freya HSI panel** – Grating (grooves/mm, placement, dispersion angle, orders), order efficiency, PSF blur and pointing offset. **Load config…** reads a Freya YAML (curves for T(λ), QE(λ), η_m(λ)); **Lines…** loads a different line catalogue.  
      **Background Illumination** – Optional uniform background *(typical: `1e-6 W/sr` for Earth vicinity)*.  
      **Single Frame** – Click **Compute** to render one dispersed frame of every visible fragment. The view selector shows expected e⁻, photons, a wavelength-coloured preview, single orders, single lines, the zeroth-order-only image, and the **extracted spectrum** of the tracked fragment (full frame vs. tracked fragment only, so contamination by overlapping traces is visible).  
      **Batch Processing** – Use **Track Main Body + Longest Survivor** for automated multi-timestep analysis with optional satellite handoff (Camera automatically selects any satellite that has the closest view of the debris).  
      **Save Results** – **Save HSI Frame…** writes `<name>_HSI_electrons.npy` (input for the Sensor Simulator), optional `<name>_HSI.fits`, and the placements / sources / spectrum CSV tables plus `_metadata.json`.

### B) Sensor Simulator
1. **Load Detector Config** – *File → Open YAML* and select your `.yaml/.yml` detector file. For Freya HSI frames use `Sensor Simulator/PyxelYaml/Freya_HSI.yml`.  
2. **Import Data** – *Load Image Tab →* choose `.npy` or `.fits`. The type is auto-detected from the file name: `HSI` (`*_HSI_electrons.npy`), `OI` or `Al`.  
3. **Quantum Efficiency** – Use **Auto Mode** (HSI = 1, OI = 0.3, Al = 0.7) or **Manual Mode** (from YAML). HSI frames already contain QE(λ), so Pyxel must not apply QE again.  
4. **Run Single Exposure** – Click **Perform Exposure** to simulate sensor response.  
5. **Analyse** – Open **Statistics Tab** for ADU stats; use **Time Series** if available.  
6. **Export** – Click **Export CSV** for results.  
7. **Batch** – *Batch Processing Tab →* select input folder (multiple `.npy`), set output folder, run; results stream to CSV with full metadata.

### C) Manual Spectral Simulator
`Sensor Simulator/ManualSpectralSimulator.py` – the **Freya HSI (single fragment)** tab renders one fragment at a chosen range without setting up orbits: enter line intensities (or pick a row of a loaded emissions CSV), an optional grey-body continuum, and the grating settings; it shows the frame, the extracted spectrum and a per-line table, and saves the same `_HSI_` products. This is the quick loop for grating and spectral-band trade-offs.

---

## Freya HSI (slitless grating camera)
Phase-1 model of the Freya camera: an ideal (aberration-free) imager with a transmission grating and no slit and no push-broom. Every point source produces its zeroth-order image plus a spectrum in each diffraction order, along the dispersion direction. The engine is the `freya_hsi/` package; the GUIs above are front ends to it.

**Physics**
- Grating equation in direction-cosine form, $l_m = l_0 + m\lambda/d$, so it holds off-axis; *collimated* (grating at the aperture) or *converging* (grating at distance L in front of the sensor) placement; evanescent orders are dropped.
- Order efficiency: scalar blaze model, a constant per order, or tabulated curves per order.
- PSF: diffraction-limited Airy core approximated by a Gaussian (σ = 0.42 λN) plus optional extra blur, integrated over the pixel.
- Radiometry per wavelength: photons = I / R² · A · t / (hc/λ) · T(λ) · η_m(λ); expected electrons = photons · QE(λ). Lines from the catalogue plus an optional grey-body continuum (Planck × area × emissivity).

**Configuration** – `freya_hsi/freya_placeholder.yml` holds all camera parameters (`status: placeholder` → a warning is shown in the GUIs and written to the outputs). When the Czech partners deliver the grating, lens and sensor data, copy it, fill in the values (curves as scalars, inline lists or CSV files with `wavelength_nm,value`), set `status: final`, and load it with **Load config…**.

**Line catalogue** – `freya_hsi/line_catalogue.yml` maps emission columns to vacuum wavelengths (multiplets with relative weights). Add a species there to have its column rendered.

**Hand-off to Pyxel** – frames are *expected photo-electrons* (QE already applied per wavelength). Run them with `PyxelYaml/Freya_HSI.yml` (QE = 1, Poisson shot noise on); the Sensor Simulator forces QE = 1 for `_HSI_` files in Auto mode. Its detector values (full well, gain, read noise, dark current) are placeholders until the sensor datasheet is available.

**Tests** – `python -m unittest discover -s tests` checks the grating equation, order efficiencies, flux conservation, PSF, continuum, spectrum extraction, the YAML round trip and the reduction to the previous filter imager.

The pre-HSI filter imager (OI/Al dual view) is preserved at the git tag `v1-filter-imager`.

## Institutions
Developed in collaboration with:

- Fraunhofer Institute  
- University of Strathclyde  
- European Space Agency
