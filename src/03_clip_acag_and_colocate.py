import os
import time
from pathlib import Path
import requests
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray

# Anchor all paths to e:\OMSCS\HSI\Project
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ACAG_DIR = PROJECT_ROOT / "data" / "raw" / "acag"
RAW_WORLDPOP_DIR = PROJECT_ROOT / "data" / "raw" / "worldpop"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OPENAQ_MONTHLY_CSV = PROCESSED_DIR / "ghana_openaq_monthly_2022_2024.csv"
WORLDPOP_TIF = RAW_WORLDPOP_DIR / "gha_pd_2020_1km_UNadj.tif"
GHANA_ACAG_NC = RAW_ACAG_DIR / "ghana_acag_2022_2024.nc"
STAGE1_TRAIN_CSV = PROCESSED_DIR / "stage1_colocated_training.csv"

# Core 2022 Ghana DHS fieldwork months (always required for Stage 2)
DHS_MONTHS = ["202210", "202211", "202212", "202301"]


def get_nc_engine() -> str:
    """Detects available NetCDF engine."""
    try:
        import netCDF4
        return "netcdf4"
    except ImportError:
        return "h5netcdf"


def ensure_worldpop_raster() -> Path:
    """Downloads the 1.2 MB WorldPop 1km Ghana population density GeoTIFF if not present."""
    RAW_WORLDPOP_DIR.mkdir(parents=True, exist_ok=True)
    if WORLDPOP_TIF.exists() and WORLDPOP_TIF.stat().st_size > 100_000:
        print(f"[1/4] WorldPop raster found: {WORLDPOP_TIF}")
        return WORLDPOP_TIF

    url = "https://data.worldpop.org/GIS/Population_Density/Global_2000_2020_1km_UNadj/2020/GHA/gha_pd_2020_1km_UNadj.tif"
    print(f"[1/4] Downloading WorldPop 1km Ghana density raster (~1.2 MB)...")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    WORLDPOP_TIF.write_bytes(resp.content)
    print(f"  Saved to {WORLDPOP_TIF}")
    return WORLDPOP_TIF


def get_required_months() -> list:
    """Determines the exact list of YYYYMM rasters needed for DHS + active OpenAQ sensors."""
    months = set(DHS_MONTHS)
    if OPENAQ_MONTHLY_CSV.exists():
        df = pd.read_csv(OPENAQ_MONTHLY_CSV, dtype={"ym_str": str})
        valid_oaq_months = [m for m in df["ym_str"].unique() if "202201" <= str(m) <= "202412"]
        months.update(valid_oaq_months)
    else:
        print(f"  Note: {OPENAQ_MONTHLY_CSV.name} not found yet; defaulting to DHS months {DHS_MONTHS}.")
    return sorted(list(months))


def download_and_clip_single_month(ym_str: str, engine: str) -> xr.Dataset:
    RAW_ACAG_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"V6GL03.CNNPM25.AF.{ym_str}-{ym_str}.nc"
    tmp_path = RAW_ACAG_DIR / fname

    candidate_urls = [
        f"https://satpmdata.s3.us-east-1.amazonaws.com/V6GL03/CNNPM25/Monthly/AF/{fname}",
        f"https://huggingface.co/datasets/faviolc/monthlypm25/resolve/main/Monthly/{fname}",
        f"https://satpmdata.s3.us-east-1.amazonaws.com/V6GL03/CNNPM25/Monthly/GL/V6GL03.CNNPM25.GL.{ym_str}-{ym_str}.nc",
    ]

    if not tmp_path.exists() or tmp_path.stat().st_size < 1000:
        downloaded = False
        for url in candidate_urls:
            try:
                with requests.get(url, stream=True, timeout=60) as r:
                    if r.status_code == 200:
                        with open(tmp_path, "wb") as f:
                            for chunk in r.iter_content(chunk_size=1024 * 1024):
                                if chunk:
                                    f.write(chunk)
                        downloaded = True
                        break
            except requests.RequestException:
                continue

        if not downloaded:
            raise RuntimeError(f"Could not download ACAG V6.GL.03 for {ym_str} from S3 or mirror.")

    # Open, extract in-memory deep copy, and explicitly close handle immediately
    try:
        with xr.open_dataset(tmp_path, engine=engine) as ds:
            lat_slice = slice(4.5, 11.5) if ds.lat[0] < ds.lat[-1] else slice(11.5, 4.5)
            ds_gh = ds.sel(lon=slice(-3.5, 1.5), lat=lat_slice).load().copy(deep=True)
            ds_gh = ds_gh.expand_dims(ym_str=[str(ym_str)])
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    # Delete raw regional file to save disk space
    try:
        tmp_path.unlink()
    except OSError:
        pass

    return ds_gh


def build_ghana_acag_cube(required_months: list, engine: str) -> xr.Dataset:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    existing_datasets = []
    already_clipped = set()

    # Safely inspect existing file without keeping file lock active
    if GHANA_ACAG_NC.exists() and GHANA_ACAG_NC.stat().st_size > 10_000:
        try:
            with xr.open_dataset(GHANA_ACAG_NC, engine=engine) as ds_existing:
                ds_copy = ds_existing.load().copy(deep=True)
            existing_datasets.append(ds_copy)
            already_clipped = set(ds_copy["ym_str"].values.astype(str))
        except Exception:
            print("  Notice: Existing ghana_acag NetCDF was incomplete or corrupted. Rebuilding...")

    missing_months = [m for m in required_months if m not in already_clipped]
    print(f"[2/4] ACAG V6.GL.03 Ghana Cube: {len(already_clipped)} months cached, {len(missing_months)} months to fetch.")

    for idx, ym in enumerate(missing_months, 1):
        print(f"  -> [{idx}/{len(missing_months)}] Streaming & clipping {ym} to Ghana...", end=" ", flush=True)
        ds_month = download_and_clip_single_month(ym, engine)
        existing_datasets.append(ds_month)
        print("Done")

    combined = xr.concat(existing_datasets, dim="ym_str")
    combined["ym_str"] = [str(x) for x in combined["ym_str"].values]
    _, unique_idx = np.unique(combined["ym_str"].values, return_index=True)
    combined = combined.isel(ym_str=np.sort(unique_idx))

    # Safe atomic save: write to temporary file, then replace to avoid Windows file locks
    tmp_out = RAW_ACAG_DIR / "ghana_acag_temp.nc"
    if tmp_out.exists():
        tmp_out.unlink()

    combined.to_netcdf(tmp_out, engine=engine)

    # Release any lingering system locks before renaming
    time.sleep(0.5)
    if GHANA_ACAG_NC.exists():
        try:
            GHANA_ACAG_NC.unlink()
        except PermissionError:
            time.sleep(1.0)
            GHANA_ACAG_NC.unlink()

    tmp_out.rename(GHANA_ACAG_NC)

    size_mb = GHANA_ACAG_NC.stat().st_size / (1024 * 1024)
    print(f"  Saved {len(combined.ym_str)} months to {GHANA_ACAG_NC} ({size_mb:.1f} MB)")
    return combined


def colocate_openaq_with_acag_and_worldpop(ds_acag: xr.Dataset):
    """Extracts colocated ACAG V6.GL.03 PM2.5 and WorldPop density without string indexing errors."""
    if not OPENAQ_MONTHLY_CSV.exists():
        print("[3/4] Skipping OpenAQ colocation because ghana_openaq_monthly_2022_2024.csv does not exist yet.")
        return

    print("[3/4] Colocating OpenAQ ground stations with ACAG V6.GL.03 & WorldPop...")
    df = pd.read_csv(OPENAQ_MONTHLY_CSV, dtype={"ym_str": str})
    df["ym_str"] = df["ym_str"].astype(str)

    ds_acag["ym_str"] = [str(x) for x in ds_acag["ym_str"].values]
    available_months = set(ds_acag["ym_str"].values)
    df = df[df["ym_str"].isin(available_months)].copy()

    pm_var = [v for v in ds_acag.data_vars if "PM25" in v.upper()][0]

    # Pre-extract WorldPop population density once per unique station coordinate
    with rioxarray.open_rasterio(WORLDPOP_TIF) as da_pop:
        da_pop = da_pop.squeeze()
        unique_coords = df[["latitude", "longitude"]].drop_duplicates()
        pop_cache = {}
        for _, loc in unique_coords.iterrows():
            lat_c, lon_c = float(loc["latitude"]), float(loc["longitude"])
            pval = float(da_pop.sel(x=lon_c, y=lat_c, method="nearest").item())
            pop_cache[(lat_c, lon_c)] = max(pval, 0.0) if not np.isnan(pval) else 0.0

    df["pop_density"] = [pop_cache[(lat, lon)] for lat, lon in zip(df["latitude"], df["longitude"])]
    df["log_pop_density"] = np.log1p(df["pop_density"])
    pop_std = df["log_pop_density"].std()
    df["log_pop_density_std"] = (
        (df["log_pop_density"] - df["log_pop_density"].mean()) / (pop_std if pop_std > 1e-6 else 1.0)
    )
    df["urban"] = (df["pop_density"] >= 1500.0).astype(int)

    # Fast, bug-free ACAG extraction: exact month slice first, then spatial lookup with coastal fallback
    acag_extracted = []
    for ym, group in df.groupby("ym_str", sort=False):
        da_month = ds_acag[pm_var].sel(ym_str=str(ym))
        for _, row in group.iterrows():
            lat_pt = float(row["latitude"])
            lon_pt = float(row["longitude"])
            val = float(da_month.sel(lat=lat_pt, lon=lon_pt, method="nearest").item())

            # If coordinate lands on a coastal ocean boundary pixel (NaN), search 3km terrestrial window
            if np.isnan(val) or val <= 0:
                lat_order = 1 if da_month.lat[0] < da_month.lat[-1] else -1
                lat_sl = slice(lat_pt - 0.03, lat_pt + 0.03) if lat_order == 1 else slice(lat_pt + 0.03, lat_pt - 0.03)
                sub_grid = da_month.sel(lat=lat_sl, lon=slice(lon_pt - 0.03, lon_pt + 0.03)).values
                valid_pixels = sub_grid[~np.isnan(sub_grid) & (sub_grid > 0)]
                val = float(np.mean(valid_pixels)) if len(valid_pixels) > 0 else np.nan

            acag_extracted.append((row["sensor_id"], ym, val))

    acag_df = pd.DataFrame(acag_extracted, columns=["sensor_id", "ym_str", "acag_pm25"])
    df = df.merge(acag_df, on=["sensor_id", "ym_str"], how="left")

    df = df[df["acag_pm25"].notna() & (df["acag_pm25"] > 0)].copy()
    df.to_csv(STAGE1_TRAIN_CSV, index=False)

    print(f"[4/4] Saved {len(df)} colocated sensor-month pairs to {STAGE1_TRAIN_CSV}")
    print(
        df[["site_id", "location_name", "ym_str", "openaq_pm25", "acag_pm25", "pop_density", "urban"]]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ensure_worldpop_raster()
    engine = get_nc_engine()
    req_months = get_required_months()
    ds_ghana = build_ghana_acag_cube(req_months, engine)
    colocate_openaq_with_acag_and_worldpop(ds_ghana)