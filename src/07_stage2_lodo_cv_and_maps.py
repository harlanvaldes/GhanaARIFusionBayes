import os
os.environ["PYTENSOR_FLAGS"] = "cxx="

from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import pearsonr
from sklearn.metrics import brier_score_loss, log_loss

GH_X, GH_W_RAW = np.polynomial.hermite.hermgauss(15)
GH_Z, GH_W = np.sqrt(2.0) * GH_X, GH_W_RAW / np.sqrt(np.pi)


def logistic_normal_gh(eta: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.sum(expit(eta[:, None] + sd[:, None] * GH_Z[None, :]) * GH_W[None, :], axis=1)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SHP_DIR = PROJECT_ROOT / "data" / "raw" / "shapefiles"
TRACE_NC = PROCESSED_DIR / "stage2_bym2_fit.nc"


def build_safe_bym2_basis(W: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    W = 0.5 * (np.asarray(W, float) + np.asarray(W, float).T)
    np.fill_diagonal(W, 0.0)
    for i in np.where(W.sum(axis=1) == 0)[0]:
        nbr = i - 1 if i > 0 else 1
        W[i, nbr] = W[nbr, i] = 1.0
    Q = np.diag(W.sum(axis=1)) - W
    eigvals, eigvecs = eigh(Q)
    pos = eigvals > 1e-6
    s = float(np.exp(np.mean(np.log(np.sum((eigvecs[:, pos] ** 2) / eigvals[pos], axis=1)))))
    L_icar = eigvecs[:, pos] @ np.diag(1.0 / np.sqrt(eigvals[pos] * s))
    return W, s, L_icar


def fit_nonspatial_fold(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    def nll(w):
        p = np.clip(expit(X_tr @ w), 1e-9, 1 - 1e-9)
        return -np.sum(y_tr * np.log(p) + (1 - y_tr) * np.log(1 - p)) + 0.5 * np.sum((w[1:] / 0.5) ** 2)
    return minimize(nll, np.zeros(X_tr.shape[1]), method="BFGS").x


def fit_bym2_map_fold(X_tr: np.ndarray, y_tr: np.ndarray, mmda_tr: np.ndarray, Prec_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nf, nm = X_tr.shape[1], Prec_b.shape[0]
    Prec_beta = np.diag(1.0 / (np.array([2.0, 0.5, 0.5, 0.3, 0.5, 0.5])[:nf] ** 2))
    Prec_beta[0, 0] = 0.0

    def obj_grad(theta):
        beta, b = theta[:nf], theta[nf:]
        p = np.clip(expit(X_tr @ beta + b[mmda_tr]), 1e-9, 1 - 1e-9)
        loss = (
            -np.sum(y_tr * np.log(p) + (1 - y_tr) * np.log(1 - p))
            + 0.5 * (beta @ (Prec_beta @ beta))
            + 0.5 * (b @ (Prec_b @ b))
        )
        resid = p - y_tr
        g_beta = X_tr.T @ resid + Prec_beta @ beta
        g_b = np.bincount(mmda_tr, weights=resid, minlength=nm) + Prec_b @ b
        return loss, np.concatenate([g_beta, g_b])

    x0 = np.zeros(nf + nm)
    x0[0] = -3.0
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B")
    return res.x[:nf], res.x[nf:]


def run_lodo_cv(X: np.ndarray, y: np.ndarray, mmda_idx: np.ndarray, L_icar: np.ndarray, sigma_hat: float, rho_hat: float) -> pd.DataFrame:
    nm = L_icar.shape[0]
    Sigma_b = (sigma_hat ** 2) * (rho_hat * (L_icar @ L_icar.T) + (1.0 - rho_hat) * np.eye(nm))
    Prec_b = np.linalg.inv(Sigma_b)

    rng = np.random.default_rng(6420)
    unique_d = np.unique(mmda_idx)
    folds = np.array_split(rng.permutation(unique_d), 20)

    p_ns, p_na, p_ic = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    b_sd = np.sqrt(1.0 / np.diag(Prec_b))

    for fold_d in folds:
        te = np.isin(mmda_idx, fold_d)
        w_ns = fit_nonspatial_fold(X[~te], y[~te])
        p_ns[te] = expit(X[te] @ w_ns)

        beta_h, b_h = fit_bym2_map_fold(X[~te], y[~te], mmda_idx[~te], Prec_b)
        p_na[te] = expit(X[te] @ beta_h)
        eta_tr_fix = X[~te] @ beta_h
        d0 = float(minimize(
            lambda d: (
                logistic_normal_gh(
                    eta_tr_fix + d[0],
                    np.full((~te).sum(), sigma_hat),
                ).mean() - y[~te].mean()
            ) ** 2,
            [0.0],
            method="BFGS",
        ).x[0])
        eta_ic = X[te] @ beta_h + b_h[mmda_idx[te]] + d0
        p_ic[te] = logistic_normal_gh(eta_ic, b_sd[mmda_idx[te]])

    rows = []
    for label, p_vec, use_sd in [("Non-Spatial", p_ns, False), ("BYM2_Naive_b0", p_na, False), ("BYM2_Cond_ICAR", p_ic, True)]:
        obs_d, prd_d, cov_d, wid_d = [], [], [], []
        for d in unique_d:
            m = mmda_idx == d
            nd, o, pr = int(m.sum()), y[m].mean(), p_vec[m].mean()
            obs_d.append(o * 100)
            prd_d.append(pr * 100)
            if use_sd:
                lgt = np.log(np.clip(pr, 1e-5, 1 - 1e-5) / (1 - np.clip(pr, 1e-5, 1 - 1e-5)))
                rep = rng.binomial(nd, expit(lgt + rng.normal(0, b_sd[d], 1000))) / nd
            else:
                rep = rng.binomial(nd, pr, 1000) / nd
            lo, hi = np.percentile(rep, [2.5, 97.5])
            cov_d.append(lo <= o <= hi)
            wid_d.append((hi - lo) * 100)
        rows.append({
            "Model": label,
            "Brier_Score": round(brier_score_loss(y, p_vec), 5),
            "Log_Loss": round(log_loss(y, np.clip(p_vec, 1e-6, 1 - 1e-6)), 5),
            "District_r": round(pearsonr(obs_d, prd_d)[0], 3),
            "Dist_95_Cov_Pct": round(np.mean(cov_d) * 100, 1),
            "Mean_95_Width_Pct": round(np.mean(wid_d), 2),
        })
    return pd.DataFrame(rows)


def export_risk_maps(b_mmda_post: np.ndarray, alpha_post: np.ndarray, coords: np.ndarray, out_png: Path):
    """Generate two-panel maps of district ARI risk and 95% credible interval width."""
    # Baseline district ARI risk draws (child at mean covariates)
    risk_draws = expit(alpha_post[:, None] + b_mmda_post) * 100.0
    risk_mean = risk_draws.mean(axis=0)
    ci_width = np.percentile(risk_draws, 97.5, axis=0) - np.percentile(risk_draws, 2.5, axis=0)

    mmda_df = pd.DataFrame({"mmda_id": np.arange(len(risk_mean)), "ari_risk_pct": risk_mean, "ci95_width_pct": ci_width})
    mmda_df.to_csv(PROCESSED_DIR / "ghana_261_mmda_risk_summary.csv", index=False)

    adm2_files = sorted(
        p for p in SHP_DIR.glob("*.shp")
        if "adm" in p.name.lower() and "2" in p.name.lower() and "_em" not in p.name.lower()
    ) if SHP_DIR.exists() else []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), dpi=300)

    if adm2_files:
        import geopandas as gpd
        gdf = gpd.read_file(adm2_files[0]).reset_index(drop=True)
        gdf["ari_risk_pct"] = risk_mean[:len(gdf)]
        gdf["ci95_width_pct"] = ci_width[:len(gdf)]
        gdf.plot(column="ari_risk_pct", cmap="YlOrRd", legend=True, edgecolor="0.3", lw=0.25, ax=axes[0])
        gdf.plot(column="ci95_width_pct", cmap="PuBu", legend=True, edgecolor="0.3", lw=0.25, ax=axes[1])
    else:
        sc0 = axes[0].scatter(coords[:, 1], coords[:, 0], c=risk_mean, cmap="YlOrRd", s=45, edgecolor="k", lw=0.3)
        sc1 = axes[1].scatter(coords[:, 1], coords[:, 0], c=ci_width, cmap="PuBu", s=45, edgecolor="k", lw=0.3)
        plt.colorbar(sc0, ax=axes[0], label="Posterior Mean ARI Risk (%)")
        plt.colorbar(sc1, ax=axes[1], label="95% Credible Interval Width (%)")

    axes[0].set_title("A. District Posterior Mean ARI Risk (%)", fontweight="bold")
    axes[1].set_title("B. District 95% Credible Interval Width (%)", fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


if __name__ == "__main__":
    d = np.load(PROCESSED_DIR / "real_ghana_stage2_inputs.npz", allow_pickle=True)
    n_mmda = d["W_mmda"].shape[0]
    with h5py.File(TRACE_NC, "r") as f:
        post = f["posterior"]
        sigma_hat = float(post["sigma_bym2"][:].mean())
        rho_hat = float(post["rho_bym2"][:].mean())
        alpha_post = post["alpha"][:].reshape(-1)
        b_mmda_post = post["b_mmda"][:].reshape(-1, n_mmda)
        assert int(np.sum(f["sample_stats"]["diverging"][:])) == 0, "Trace has divergences!"

    pm_c = d["unit_log_pm_mean"][d["child_unit"]] - d["unit_log_pm_mean"].mean()
    X_mat = np.column_stack([
        np.ones(len(d["ari"])), pm_c, d["child_urban"], pm_c * d["child_urban"],
        d["child_biomass"], d["child_wealth_z"]
    ])

    lodo_df = run_lodo_cv(X_mat, d["ari"], d["child_mmda"], d["L_icar"], sigma_hat, rho_hat)
    print(lodo_df.to_string(index=False))
    lodo_df.to_csv(PROCESSED_DIR / "stage2_lodo_validation_table.csv", index=False)

    assert lodo_df[["Brier_Score", "Log_Loss"]].notna().all().all(), "NaN in LODO scores!"
    assert np.isfinite(lodo_df[["Brier_Score", "Log_Loss"]].to_numpy(dtype=float)).all(), "Non-finite LODO scores!"
    ns, ic = lodo_df.iloc[0], lodo_df.iloc[2]
    print(f"\nLODO Delta (BYM2 - Non-Spatial): dBrier={ic['Brier_Score']-ns['Brier_Score']:+.5f}, dLogLoss={ic['Log_Loss']-ns['Log_Loss']:+.5f}")

    import geopandas as gpd
    adm2_files = sorted(
        p for p in SHP_DIR.glob("*.shp")
        if "adm" in p.name.lower() and "2" in p.name.lower() and "_em" not in p.name.lower()
    )
    if not adm2_files:
        raise FileNotFoundError(f"No Ghana ADM2 shapefile found in {SHP_DIR}")
    mmda_gdf = gpd.read_file(adm2_files[0]).reset_index(drop=True)
    if len(mmda_gdf) != n_mmda:
        raise ValueError(f"ADM2 shapefile has {len(mmda_gdf)} features, expected {n_mmda}")
    centroids = mmda_gdf.to_crs(epsg=32630).geometry.centroid.to_crs(epsg=4326)
    coords = np.column_stack([centroids.y, centroids.x])
    map_path = PROCESSED_DIR / "ghana_261_mmda_risk_maps.png"
    export_risk_maps(b_mmda_post, alpha_post, coords, map_path)
    if not map_path.is_file() or map_path.stat().st_size == 0:
        raise RuntimeError(f"Risk map was not exported successfully: {map_path}")
    print(f"\nSaved LODO table & {n_mmda}-MMDA maps to {PROCESSED_DIR}")