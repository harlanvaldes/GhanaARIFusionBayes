from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr
import rioxarray  # noqa: F401
from rasterstats import zonal_stats
from libpysal.weights import Queen
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parent.parent
RAW_DHS = ROOT / "data" / "raw" / "dhs"
RAW_ACAG = ROOT / "data" / "raw" / "acag" / "ghana_acag_2022_2024.nc"
RAW_POP = ROOT / "data" / "raw" / "worldpop" / "gha_pd_2020_1km_UNadj.tif"
MMDA_SHP = ROOT / "data" / "raw" / "shapefiles" / "gha_admin2.shp"
PROC = ROOT / "data" / "processed"


def build_safe_bym2(W: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    for i in np.where(W.sum(axis=1) == 0)[0]:
        nbr = i - 1 if i > 0 else 1
        W[i, nbr] = W[nbr, i] = 1.0
    Q = np.diag(W.sum(axis=1)) - W
    ev, ec = eigh(Q)
    pos = ev > 1e-6
    s = float(np.exp(np.mean(np.log(np.sum((ec[:, pos] ** 2) / ev[pos], axis=1)))))
    L = ec[:, pos] @ np.diag(1.0 / np.sqrt(ev[pos] * s))
    return W, s, L


def fit_stage1_bridge(train_csv: Path, unit_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    tr = pd.read_csv(train_csv)
    tr = tr[~((~tr["is_monitor"].astype(bool)) & ((tr["openaq_pm25"] / tr["acag_pm25"]) > 3.5))].copy()

    pop_m, pop_s = tr["log_pop_density"].mean(), max(tr["log_pop_density"].std(), 1e-6)
    p_tr = ((tr["log_pop_density"] - pop_m) / pop_s).values
    p_te = (np.log1p(unit_df["pop_density"].values) - pop_m) / pop_s

    y_tr, x_tr = np.log(tr["openaq_pm25"].values), np.log(tr["acag_pm25"].values)
    xm = x_tr.mean()
    xc_tr, xc_te = x_tr - xm, np.log(unit_df["acag_pm25"].values) - xm
    u_tr, u_te = tr["urban"].values.astype(float), unit_df["urban"].values.astype(float)
    h_tr = tr["is_harmattan"].values.astype(float)
    h_te = unit_df["ym_str"].str.slice(4, 6).astype(int).isin([11, 12, 1, 2]).astype(float).values

    X_tr = np.column_stack([np.ones_like(xc_tr), h_tr, xc_tr, u_tr * xc_tr, p_tr * xc_tr])
    X_te = np.column_stack([np.ones_like(xc_te), h_te, xc_te, u_te * xc_te, p_te * xc_te])

    b0 = np.array([xm, 0.0, 1.0, 0.0, 0.0])
    P0 = np.diag(1.0 / (np.array([0.30, 0.15, 0.20, 0.10, 0.10]) ** 2))
    tier = (~tr["is_monitor"].astype(bool)).astype(int).values
    r0 = y_tr - x_tr
    sig_v = np.where(tier == 0, max(np.std(r0[tier == 0]), 0.12), max(np.std(r0[tier == 1]), 0.20))

    W_inv = np.diag(1.0 / (sig_v ** 2))
    cov = np.linalg.inv(P0 + X_tr.T @ W_inv @ X_tr)
    b_post = cov @ (P0 @ b0 + X_tr.T @ W_inv @ y_tr)
    sig_site = max(float(pd.Series(y_tr - X_tr @ b_post).groupby(tr["site_id"].values).mean().std()) * 0.6, 0.08)

    mu_te = X_te @ b_post
    sd_te = np.sqrt(np.sum((X_te @ cov) * X_te, axis=1) + sig_site ** 2)
    return mu_te, sd_te


def main():
    kr_path = next((RAW_DHS / "GHKR8CDT").glob("*.dta"))
    ge_path = next((RAW_DHS / "GHGE8AFL").glob("*.shp"))

    cols = ["v001", "v005", "v008", "v025", "v106", "v161", "v190", "v191", "b5", "b19", "h31", "h31b", "h31c"]
    df = pd.read_stata(kr_path, columns=cols, convert_categoricals=False)
    df = df[(df["b5"] == 1) & (df["b19"] < 60)].copy()
    df["ari"] = ((df["h31"] == 2) & (df["h31b"] == 1) & (df["h31c"].isin([1, 3]))).astype(int)
    df["urban"] = (df["v025"] == 1).astype(int)
    fuel_str = (
        pd.read_stata(kr_path, columns=["v161"], convert_categoricals=True)
        .loc[df.index, "v161"].astype(str).str.lower()
    )
    df["biomass"] = np.select(
        [
            fuel_str.str.contains("electric|solar|lpg|natural gas|biogas|alcohol|ethanol", regex=True),
            fuel_str.str.contains("charcoal", regex=False),
            fuel_str.str.contains("wood|straw|shrub|grass|crop|dung|biomass|sawdust|coal|lignite", regex=True),
        ],
        [0.0, 1.0, 2.0],
        default=np.nan,
    )
    print("DHS-8 fuel tier counts (0=Clean, 1=Charcoal, 2=Raw Biomass):\n", df["biomass"].value_counts(dropna=False))
    df["wealth_z"] = (df["v191"] - df["v191"].mean()) / df["v191"].std()
    yr = 1900 + ((df["v008"] - 1) // 12).astype(int)
    mo = (df["v008"] - 12 * (yr - 1900)).astype(int)
    df["ym_str"] = yr.astype(str) + mo.astype(str).str.zfill(2)
    df = df.dropna(subset=["v001", "ari", "biomass", "wealth_z", "v106"]).copy()
    df["v001"] = df["v001"].astype(int)

    # 261 MMDAs & Queen adjacency
    mmda = gpd.read_file(MMDA_SHP).reset_index(drop=True)
    mmda["mmda_id"] = np.arange(len(mmda))
    mmda_utm = mmda.to_crs(epsg=32630)
    W_mmda, s_bym2, L_icar = build_safe_bym2(Queen.from_dataframe(mmda_utm, use_index=False).full()[0])

    # DHS clusters -> MMDA + 2km urban / 5km rural buffers
    gps = gpd.read_file(ge_path)
    gps = gps[(gps["LATNUM"] != 0) & (gps["LONGNUM"] != 0)].copy()
    gps["DHSCLUST"] = gps["DHSCLUST"].astype(int)
    gps_utm = gps.to_crs(epsg=32630)

    joined = gpd.sjoin_nearest(gps_utm[["DHSCLUST", "URBAN_RURA", "geometry"]], mmda_utm[["mmda_id", "geometry"]], how="left")
    joined = joined.drop_duplicates("DHSCLUST").reset_index(drop=True)
    buf_wgs = joined.set_geometry(joined.geometry.buffer(np.where(joined["URBAN_RURA"] == "U", 2000, 5000))).to_crs(epsg=4326)

    pop_stats = zonal_stats(buf_wgs, str(RAW_POP), stats=["mean"], all_touched=True)
    buf_wgs["pop_density"] = [max(s["mean"], 0.0) if s["mean"] is not None else 0.0 for s in pop_stats]
    buf_wgs["urban"] = (buf_wgs["URBAN_RURA"] == "U").astype(int)

    df = df.merge(buf_wgs[["DHSCLUST", "mmda_id", "pop_density"]], left_on="v001", right_on="DHSCLUST", how="inner")
    units = df[["v001", "ym_str", "mmda_id", "urban", "pop_density"]].drop_duplicates().reset_index(drop=True)
    units["unit_id"] = np.arange(len(units))
    df = df.merge(units[["v001", "ym_str", "unit_id"]], on=["v001", "ym_str"], how="left")

    # In-memory buffered ACAG extraction (north-up sorted, no temp files)
    with xr.open_dataset(RAW_ACAG) as ds:
        pm_var = [v for v in ds.data_vars if "PM25" in v.upper()][0]
        ds = ds.assign_coords(ym_str=[str(x) for x in ds["ym_str"].values])
        avail = sorted(ds["ym_str"].values.tolist())
        acag_vals = np.full(len(units), np.nan)

        for ym, grp in units.groupby("ym_str"):
            target_ym = ym if ym in avail else min(avail, key=lambda a: abs(int(a) - int(ym)))
            da = ds[pm_var].sel(ym_str=target_ym).transpose("lat", "lon")
            if da.lat[0] < da.lat[-1]:
                da = da.sortby("lat", ascending=False)
            da = da.rio.set_spatial_dims(x_dim="lon", y_dim="lat").rio.write_crs("EPSG:4326")
            sub_buf = buf_wgs.set_index("DHSCLUST").loc[grp["v001"].values].reset_index()
            zs = zonal_stats(sub_buf, da.values, affine=da.rio.transform(), nodata=np.nan, stats=["mean"], all_touched=True)
            acag_vals[grp.index] = [s["mean"] if s["mean"] is not None else np.nan for s in zs]

    units["acag_pm25"] = pd.Series(acag_vals).fillna(np.nanmedian(acag_vals)).values
    mu_u, sd_u = fit_stage1_bridge(PROC / "stage1_colocated_training.csv", units)
    units["log_pm_mean"], units["log_pm_sd"] = mu_u, sd_u

    assert len(df) > 5000 and not np.isnan(mu_u).any() and (sd_u > 0).all()

    np.savez(
        PROC / "real_ghana_stage2_inputs.npz",
        ari=df["ari"].values.astype(int),
        child_unit=df["unit_id"].values.astype(int),
        child_mmda=df["mmda_id"].values.astype(int),
        child_urban=df["urban"].values.astype(float),
        child_biomass=df["biomass"].values.astype(float),
        child_wealth_z=df["wealth_z"].values.astype(float),
        unit_log_pm_mean=mu_u,
        unit_log_pm_sd=sd_u,
        unit_urban=units["urban"].values.astype(float),
        W_mmda=W_mmda,
        L_icar=L_icar,
        s_bym2=s_bym2,
        shp_path=str(MMDA_SHP),
    )
    units.to_csv(PROC / "real_dhs_cluster_exposures.csv", index=False)
    print(f"SUCCESS: N={len(df)} | ARI={df['ari'].mean()*100:.2f}% | Clusters={df['v001'].nunique()} | MMDAs={len(mmda)} (ICAR rank={L_icar.shape[1]})")


if __name__ == "__main__":
    main()