# Ghana Pediatric ARI Risk: Frugal Sensor Fusion & Bayesian Small Area Estimation

This repository contains the end-to-end data ingestion, exposure calibration, and spatial epidemiology pipeline used to estimate district-level pediatric Acute Respiratory Infection (ARI) risk across Ghana.

## Overview

In low- and middle-income settings, air-quality monitors are sparse and satellite PM2.5 products carry local retrieval error, while cross-sectional health surveys have limited sample sizes per district. This project builds a two-stage Bayesian small area estimation (SAE) workflow:

1. **Stage 1 (Exposure Calibration):** Fuses Washington University ACAG V6.GL.03 monthly PM2.5 grids, WorldPop 1 km population density, and OpenAQ v3 ground monitors (28 sensors across 22 sites, 2022–2024), screening optical fouling glitches and propagating wider uncertainty in sensor-sparse rural areas.
2. **Stage 2 (District Health Modeling):** Propagates Stage 1 cluster-month exposure uncertainty (cut-feedback Berkson error) into an individual-level hierarchical logistic regression across 8,916 children under age five from the 2022–2023 Ghana DHS (193 strict ARI cases; 2.16% prevalence) with a scaled BYM2 spatial prior over Ghana's administrative districts.

## Data Sources

* **Health Survey:** 2022–2023 Ghana DHS Children's Recode (`GHKR8CDT`) and displaced cluster GPS (`GHGE8AFL`), obtained via [dhsprogram.com](https://dhsprogram.com). Restricted—cannot be redistributed publicly.
* **Satellite PM2.5:** ACAG V6.GL.03 monthly NetCDF grids streamed from WashU's AWS S3 registry (`s3://satpmdata`) and clipped to Ghana (`data/raw/acag/ghana_acag_2022_2024.nc`).
* **Ground Monitors:** OpenAQ v3 API daily/monthly PM2.5 records for Ghana (requires `OPENAQ_API_KEY` in `.env` if re-pulling).
* **Population Density:** WorldPop 2020 UN-adjusted 1 km Ghana GeoTIFF (`data/raw/worldpop/gha_pd_2020_1km_UNadj.tif`).
* **District Boundaries:** UN OCHA HDX COD-AB Ghana Admin-2 shapefile (`data/raw/shapefiles/gha_admin2.shp`). Although Ghana statutorily recognizes 261 MMDAs, the official HDX Admin-2 release contains 260 polygons; all spatial adjacency matrices and maps index cleanly to those 260 units (legacy `ghana_261_mmda_*` output filenames are kept for continuity).

## Repository Layout

```text
Project/
├── main.py                              # Single entry-point runner (full & --demo modes)
├── data/
│   ├── raw/                             # Local ACAG cube, WorldPop GeoTIFF, HDX shapefile, DHS files
│   └── processed/                       # Cleaned tables, MCMC trace (.nc), validation CSVs, PNG figures
└── src/
    ├── 01_pull_openaq_data.py           # Pulls 2022–2024 Ghana PM2.5 data from OpenAQ v3 API
    ├── 02_audit_dhs_ari.py              # Standalone initial DHS-VIII cohort & ARI definition audit
    ├── 03_clip_acag_and_colocate.py     # Streams/clips ACAG monthly rasters and colocates OpenAQ + WorldPop
    ├── 04_stage1_exposure_fusion.py     # Fits Stage 1 PyMC Bayesian exposure calibration model
    ├── 05_stage1_spatial_cv.py          # Leave-One-Site-Out (LOSO) spatial CV for Stage 1
    ├── 05b_build_stage2_inputs.py       # Applies Stage 1 QC bridge, 2km/5km DHS buffers, and BYM2 basis
    ├── 06_stage2_bym2_health_model.py   # Fits Stage 2 cut-feedback BYM2 logistic model in PyMC (nutpie)
    ├── 07_stage2_lodo_cv_and_maps.py    # 20-fold Leave-Districts-Out CV (15-pt GH) & district risk maps
    ├── 08_export_paper_summary.py       # Non-spatial confounding check & top-risk named district tables
    └── 09_generate_paper_figures.py     # Generates final manuscript & poster diagnostic figures
```

> **Note on `02_audit_dhs_ari.py`:** This script was used during initial DHS data auditing to verify the strict WHO/DHS-VIII ARI definition and variable schemas. Its cohort extraction logic was later folded into `05b_build_stage2_inputs.py` alongside DHS-8 label-based cooking fuel parsing and spatial buffering, so `main.py` does not invoke `02` directly.

## Running the Pipeline

All stochastic steps use a fixed random seed (`6420`) and run on Python 3.13 with PyMC (`nutpie` backend), ArviZ, xarray, GeoPandas, rasterstats, libpysal, and scikit-learn.

```bash
# Fast demo mode (~20-30s): rebuilds Stage 2 inputs, runs LODO CV, prints top districts, regenerates figures
python main.py --demo

# Full end-to-end run (reuses cached OpenAQ & ACAG files, refits Stage 1 & Stage 2 MCMC)
python main.py

# Full run skipping 22-fold Stage 1 LOSO MCMC
python main.py --skip-stage1-cv

# Force fresh API/S3 downloads (requires OPENAQ_API_KEY in .env)
python main.py --refresh-data
```

## Key Outputs (`data/processed/`)

* `stage1_debugged_and_stage2_bym2_prep.png` — Before/after optical-fouling QC LOSO parity plots and 260-district BYM2 variance scaling.
* `real_stage2_posterior_diagnostics.png` — Adjusted fixed-effect odds ratios (94% HDI) and BYM2 structured vs. unstructured variance decomposition.
* `ghana_261_mmda_risk_maps.png` — Side-by-side 260-district baseline-adjusted ARI risk and 95% credible interval width choropleths.
* `stage2_parameter_summary.csv`, `stage2_lodo_validation_table.csv`, and `ghana_261_mmda_named_risk_summary.csv` — Posterior summaries, LODO proper scoring metrics, and named district rankings.