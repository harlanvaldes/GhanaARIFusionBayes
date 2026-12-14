import os
import json
import time
from pathlib import Path
import requests
import numpy as np
import pandas as pd

# 1. Anchor all paths to e:\OMSCS\HSI\Project regardless of where the script is launched
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_OPENAQ_DIR = PROJECT_ROOT / "data" / "raw" / "openaq"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LOCATIONS_JSON = RAW_OPENAQ_DIR / "ghana_locations.json"

# Extended Stage 1 calibration window (Jan 2022 - Dec 2024)
START_DATE = "2022-01-01T00:00:00Z"
END_DATE   = "2025-01-01T00:00:00Z"


def load_api_key() -> str:
    """Loads OPENAQ_API_KEY from environment or from a .env file in PROJECT_ROOT or src/."""
    for env_path in [PROJECT_ROOT / ".env", PROJECT_ROOT / "src" / ".env"]:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    os.environ.setdefault(k, v)

    api_key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            f"Could not find OPENAQ_API_KEY!\n"
            f"Create a file at {PROJECT_ROOT / '.env'} containing:\n"
            f"OPENAQ_API_KEY=your_actual_key_here\n"
            f"Or run in PowerShell: $env:OPENAQ_API_KEY='your_actual_key_here'"
        )
    return api_key


def load_or_fetch_locations(headers: dict) -> dict:
    """Loads ghana_locations.json safely on Windows, or fetches it from OpenAQ v3 if missing."""
    RAW_OPENAQ_DIR.mkdir(parents=True, exist_ok=True)

    if LOCATIONS_JSON.exists() and LOCATIONS_JSON.stat().st_size > 10:
        print(f"[1/4] Loading existing locations file: {LOCATIONS_JSON}")
        # Try utf-8-sig first, fallback to utf-16 in case PowerShell '>' created it
        for enc in ("utf-8-sig", "utf-16", "utf-8"):
            try:
                return json.loads(LOCATIONS_JSON.read_text(encoding=enc))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
        print("  Warning: Local ghana_locations.json could not be parsed. Re-fetching from API...")

    print("[1/4] Fetching Ghana PM2.5 locations from OpenAQ v3 API...")
    url = "https://api.openaq.org/v3/locations"
    params = {"iso": "GH", "parameters_id": 2, "limit": 1000}
    resp = requests.get(url, headers=headers, params=params, timeout=30)
    if resp.status_code == 401:
        raise PermissionError("401 Unauthorized: Check that your OPENAQ_API_KEY in .env is valid.")
    resp.raise_for_status()
    data = resp.json()
    LOCATIONS_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  Saved {len(data.get('results', []))} locations to {LOCATIONS_JSON}")
    return data


def assign_spatial_site_ids(df: pd.DataFrame, threshold_km: float = 0.5) -> pd.DataFrame:
    """
    Pure-NumPy Haversine distance clustering (no scipy needed).
    Groups co-located sensors within `threshold_km` (0.5 km) into a shared `site_id`.
    """
    lats = np.radians(df["latitude"].values)
    lons = np.radians(df["longitude"].values)
    n = len(df)

    # Pairwise Haversine distance matrix in km
    dlat = lats[:, None] - lats[None, :]
    dlon = lons[:, None] - lons[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(dlon / 2.0) ** 2
    dist_km = 2 * 6371.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))

    # Connected components for sensors within threshold_km
    visited = np.zeros(n, dtype=bool)
    site_labels = np.zeros(n, dtype=int)
    cluster_id = 0
    for i in range(n):
        if not visited[i]:
            cluster_id += 1
            queue = [i]
            while queue:
                curr = queue.pop()
                if not visited[curr]:
                    visited[curr] = True
                    site_labels[curr] = cluster_id
                    neighbors = np.where((dist_km[curr] <= threshold_km) & (~visited))[0]
                    queue.extend(neighbors.tolist())

    df["site_id"] = [f"GH_SITE_{c:02d}" for c in site_labels]
    return df


def extract_active_pm25_sensors(data: dict) -> pd.DataFrame:
    sensors_list = []
    for loc in data.get("results", []):
        dt_first = (loc.get("datetimeFirst") or {}).get("utc")
        dt_last  = (loc.get("datetimeLast") or {}).get("utc")

        if not dt_first or not dt_last:
            continue
        if dt_first >= END_DATE or dt_last < START_DATE:
            continue

        for s in loc.get("sensors", []):
            if (s.get("parameter") or {}).get("id") == 2:
                sensors_list.append({
                    "location_id": loc["id"],
                    "location_name": (loc.get("name") or f"Station_{loc['id']}").strip(),
                    "sensor_id": s["id"],
                    "provider": (loc.get("provider") or {}).get("name"),
                    "is_monitor": bool(loc.get("isMonitor", False)),
                    "latitude": float(loc["coordinates"]["latitude"]),
                    "longitude": float(loc["coordinates"]["longitude"]),
                    "datetime_first": dt_first,
                    "datetime_last": dt_last
                })

    df = pd.DataFrame(sensors_list)
    if df.empty:
        raise RuntimeError("No active PM2.5 sensors found in the specified date window.")
    return assign_spatial_site_ids(df, threshold_km=0.5)


def fetch_daily_pm25_for_sensor(sensor_id: int, date_from: str, date_to: str, headers: dict) -> list:
    url = f"https://api.openaq.org/v3/sensors/{sensor_id}/days"
    records = []
    page = 1

    while True:
        params = {
            "date_from": date_from[:10],
            "date_to": date_to[:10],
            "limit": 1000,
            "page": page
        }
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        if resp.status_code == 429:
            print("    Rate limited (429), sleeping 5s...")
            time.sleep(5)
            continue
        resp.raise_for_status()

        results = resp.json().get("results", [])
        if not results:
            break

        for r in results:
            period = r.get("period") or {}
            dt_from = (period.get("datetimeFrom") or {}).get("utc")
            summary = r.get("summary") or {}
            coverage = r.get("coverage") or {}
            records.append({
                "sensor_id": sensor_id,
                "date_utc": dt_from[:10] if dt_from else None,
                "pm25_daily_mean": r.get("value"),
                "pm25_sd": summary.get("sd"),
                "obs_count": coverage.get("observedCount", 0)
            })

        if len(results) < 1000:
            break
        page += 1
        time.sleep(0.25)

    return records


if __name__ == "__main__":
    api_key = load_api_key()
    headers = {"X-API-Key": api_key}

    loc_data = load_or_fetch_locations(headers)
    active_sensors = extract_active_pm25_sensors(loc_data)

    print(
        f"\n[2/4] Found {len(active_sensors)} active PM2.5 sensors across "
        f"{active_sensors['site_id'].nunique()} unique spatial sites (2022-2024):"
    )
    print(active_sensors[["site_id", "location_id", "sensor_id", "location_name", "is_monitor", "datetime_first"]].to_string(index=False))

    print("\n[3/4] Pulling daily PM2.5 summaries from OpenAQ v3...")
    all_daily = []
    for idx, row in active_sensors.iterrows():
        sid = row["sensor_id"]
        q_start = max(row["datetime_first"], START_DATE)
        q_end   = min(row["datetime_last"], END_DATE)
        print(f"  -> {row['site_id']} | sensor_id={sid} ({row['location_name']}) [{q_start[:10]} to {q_end[:10]}]...", end=" ")
        daily_rows = fetch_daily_pm25_for_sensor(sid, q_start, q_end, headers)
        print(f"{len(daily_rows)} days")
        all_daily.extend(daily_rows)
        time.sleep(0.35)

    daily_df = pd.DataFrame(all_daily)
    if daily_df.empty:
        raise RuntimeError("API returned 0 daily records across all sensors. Check date parameters.")

    merged_daily = daily_df.merge(active_sensors, on="sensor_id", how="left")

    # Quality control filter
    merged_daily = merged_daily[
        merged_daily["date_utc"].notna() &
        (merged_daily["date_utc"] >= "2022-01-01") &
        (merged_daily["date_utc"] <= "2024-12-31") &
        (merged_daily["pm25_daily_mean"] > 1.0) &
        (merged_daily["pm25_daily_mean"] < 1000.0)
    ].copy()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    daily_out = PROCESSED_DIR / "ghana_openaq_daily_2022_2024.csv"
    merged_daily.to_csv(daily_out, index=False)

    # Aggregate to Sensor-Month (require >= 10 active days/month)
    merged_daily["ym_str"] = merged_daily["date_utc"].str.slice(0, 7).str.replace("-", "")
    monthly_df = (
        merged_daily.groupby(
            ["site_id", "location_id", "sensor_id", "location_name", "provider", "is_monitor", "latitude", "longitude", "ym_str"],
            as_index=False
        )
        .agg(
            openaq_pm25=("pm25_daily_mean", "mean"),
            openaq_pm25_sd=("pm25_daily_mean", "std"),
            active_days=("date_utc", "count")
        )
    )
    monthly_df = monthly_df[monthly_df["active_days"] >= 10].copy()
    monthly_df["month_num"] = monthly_df["ym_str"].str.slice(4, 6).astype(int)
    monthly_df["is_harmattan"] = monthly_df["month_num"].isin([11, 12, 1, 2]).astype(int)
    monthly_df["in_dhs_window"] = monthly_df["ym_str"].isin(["202210", "202211", "202212", "202301"]).astype(int)

    monthly_out = PROCESSED_DIR / "ghana_openaq_monthly_2022_2024.csv"
    monthly_df.to_csv(monthly_out, index=False)

    print(f"\n[4/4] Done!")
    print(f"  - Daily records saved:   {len(merged_daily)} rows -> {daily_out}")
    print(f"  - Monthly records saved: {len(monthly_df)} rows -> {monthly_out}")
    print(f"  - DHS Window (Oct 2022 - Jan 2023) station-months: {monthly_df['in_dhs_window'].sum()}")