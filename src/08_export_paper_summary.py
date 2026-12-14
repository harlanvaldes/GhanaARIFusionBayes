from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.optimize import minimize
from scipy.special import expit

PROC = Path(__file__).resolve().parent.parent / "data" / "processed"


def find_name_col(cols: list[str]) -> str:
    non_geom = [c for c in cols if c.lower() != "geometry"]
    for fn in [
        lambda c: "adm2" in c.lower() and ("en" in c.lower() or "name" in c.lower()),
        lambda c: any(k in c.lower() for k in ("dist", "mmda", "name_2")),
        lambda c: "name" in c.lower(),
    ]:
        hits = [c for c in non_geom if fn(c)]
        if hits:
            return hits[0]
    return non_geom[0]


if __name__ == "__main__":
    d = np.load(PROC / "real_ghana_stage2_inputs.npz", allow_pickle=True)
    ari = d["ari"]
    pm = d["unit_log_pm_mean"][d["child_unit"]]
    pm_c = pm - pm.mean()
    urb = d["child_urban"]
    bio = d["child_biomass"]
    wlth = d["child_wealth_z"]
    shp_path = str(d["shp_path"].item()) if d["shp_path"].ndim == 0 else str(d["shp_path"])

    print(f"Cohort: N={len(ari)}, ARI_cases={int(ari.sum())} ({ari.mean()*100:.2f}%), "
          f"Units={len(d['unit_log_pm_mean'])}, MMDAs={d['W_mmda'].shape[0]}, ICAR_rank={d['L_icar'].shape[1]}")

    # Spatial confounding check: non-spatial logistic fixed effects vs. BYM2
    X = np.column_stack([np.ones(len(ari)), pm_c, urb, pm_c * urb, bio, wlth])
    res = minimize(
        lambda w: -np.sum(ari * np.log(np.clip(expit(X @ w), 1e-9, 1 - 1e-9))
                          + (1 - ari) * np.log(np.clip(1 - expit(X @ w), 1e-9, 1 - 1e-9)))
                  + 0.5 * np.sum((w[1:] / 0.5) ** 2),
        np.array([-3.8, 0, 0, 0, 0, 0]),
        method="BFGS",
    )
    ns_cols = ["alpha", "beta_pm25", "beta_urban", "beta_pm_urban", "beta_biomass", "beta_wealth"]
    print("\n--- NON-SPATIAL LOGISTIC (SPATIAL CONFOUNDING CHECK) ---")
    for k, v in zip(ns_cols, res.x):
        print(f"  {k:15s}: {v:+.3f} (OR={np.exp(v):.2f})")

    g = gpd.read_file(shp_path).reset_index(drop=True)
    r = pd.read_csv(PROC / "ghana_261_mmda_risk_summary.csv")
    name_col = find_name_col(list(g.columns))
    m = pd.concat([g[[name_col]], r], axis=1)
    m.to_csv(PROC / "ghana_261_mmda_named_risk_summary.csv", index=False)

    print(f"\nShapefile columns: {list(g.columns)} -> using '{name_col}'")
    print("\n--- TOP 5 HIGHEST-RISK MMDAs ---")
    print(m.nlargest(5, "ari_risk_pct").to_string(index=False))
    print("\n--- TOP 5 WIDEST-CI MMDAs ---")
    print(m.nlargest(5, "ci95_width_pct").to_string(index=False))