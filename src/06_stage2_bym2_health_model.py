import os
os.environ["PYTENSOR_FLAGS"] = "cxx="

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
import pymc as pm
import arviz as az

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_CSV = PROCESSED_DIR / "stage1_colocated_training.csv"


def clean_optical_glitches(df: pd.DataFrame, max_ratio: float = 3.5) -> pd.DataFrame:
    """Removes low-cost optical fouling spikes (>3.5x colocated ACAG) that distort Harmattan slopes."""
    bad = (~df["is_monitor"].astype(bool)) & ((df["openaq_pm25"] / df["acag_pm25"]) > max_ratio)
    return df[~bad].copy()


def build_safe_bym2_basis(W: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Computes Riebler et al. (2016) BYM2 scaling factor `s` and spectral ICAR basis `L_icar`
    such that `u_struct = L_icar @ z` (with z ~ N(0, I)) has scaled covariance (Q * s)^- and geo-mean variance 1.0.
    """
    W = 0.5 * (np.asarray(W, float) + np.asarray(W, float).T)
    np.fill_diagonal(W, 0.0)
    deg = W.sum(axis=1)
    for i in np.where(deg == 0)[0]:  # Guard against island polygons
        nbr = max(0, i - 1) if i > 0 else 1
        W[i, nbr] = W[nbr, i] = 1.0
    Q = np.diag(W.sum(axis=1)) - W
    eigvals, eigvecs = eigh(Q)
    pos = eigvals > 1e-6
    Q_ginv_diag = np.sum((eigvecs[:, pos] ** 2) / eigvals[pos], axis=1)
    s = float(np.exp(np.mean(np.log(Q_ginv_diag))))
    L_icar = eigvecs[:, pos] @ np.diag(1.0 / np.sqrt(eigvals[pos] * s))
    return s, L_icar


def fit_stage2_bym2_ari(
    ari: np.ndarray,
    child_cluster: np.ndarray,
    child_mmda: np.ndarray,
    cluster_log_pm_mean: np.ndarray,
    cluster_log_pm_sd: np.ndarray,
    cluster_urban: np.ndarray,
    biomass_fuel: np.ndarray,
    wealth_z: np.ndarray,
    W_mmda: np.ndarray,
):
    """Fits Stage 2 Hierarchical Logistic Regression with BYM2 prior & Stage 1 exposure uncertainty propagation."""
    _, L_icar = build_safe_bym2_basis(W_mmda)
    n_mmda, n_rank = L_icar.shape
    n_clusters = len(cluster_log_pm_mean)
    z_center = float(cluster_log_pm_mean.mean())

    with pm.Model() as model:
        # 1. Cut-Feedback Stage 1 -> Stage 2 Berkson Exposure Uncertainty Propagation
        z_err = pm.Normal("z_err", 0.0, 1.0, shape=n_clusters)
        log_pm_true = cluster_log_pm_mean + z_err * cluster_log_pm_sd - z_center

        # 2. Epidemiological Fixed Effects (Log-Odds)
        alpha = pm.Normal("alpha", mu=-3.0, sigma=1.0)
        beta_pm25 = pm.Normal("beta_pm25", mu=0.0, sigma=0.5)
        beta_urban = pm.Normal("beta_urban", 0.0, 0.5)
        beta_pm_urban = pm.Normal("beta_pm_urban", mu=0.0, sigma=0.3)
        beta_biomass = pm.Normal("beta_biomass", mu=0.0, sigma=0.5)
        beta_wealth = pm.Normal("beta_wealth", mu=0.0, sigma=0.5)

        # 3. 261-MMDA Riebler BYM2 Spatial Random Effect
        sigma_bym2 = pm.HalfNormal("sigma_bym2", sigma=0.5)
        rho_bym2 = pm.Beta("rho_bym2", alpha=1.5, beta=1.5)  # Spatial vs unstructured mixing fraction

        z_struct = pm.Normal("z_struct", 0.0, 1.0, shape=n_rank)
        u_struct = pm.math.dot(L_icar, z_struct)
        v_iid = pm.Normal("v_iid", 0.0, 1.0, shape=n_mmda)

        b_mmda = pm.Deterministic(
            "b_mmda",
            sigma_bym2 * (pm.math.sqrt(rho_bym2) * u_struct + pm.math.sqrt(1.0 - rho_bym2) * v_iid)
        )

        # 4. Child-Level Linear Predictor & Bernoulli Likelihood
        child_exp = log_pm_true[child_cluster]
        logit_p = (
            alpha
            + (beta_pm25 + beta_pm_urban * cluster_urban[child_cluster]) * child_exp
            + beta_urban * cluster_urban[child_cluster]
            + beta_biomass * biomass_fuel
            + beta_wealth * wealth_z
            + b_mmda[child_mmda]
        )
        pm.Bernoulli("ari_obs", logit_p=logit_p, observed=ari)

        sampler = "nutpie"
        try:
            import nutpie
        except ImportError:
            sampler = "pymc"

        kw = dict(draws=1000, tune=1000, chains=4, target_accept=0.92, random_seed=6420)
        if sampler == "nutpie":
            kw["nuts_sampler"] = "nutpie"
        idata = pm.sample(**kw)

    return idata


if __name__ == "__main__":
    d = np.load(PROCESSED_DIR / "real_ghana_stage2_inputs.npz", allow_pickle=True)
    idata = fit_stage2_bym2_ari(
        d["ari"], d["child_unit"], d["child_mmda"], d["unit_log_pm_mean"],
        d["unit_log_pm_sd"], d["unit_urban"], d["child_biomass"], d["child_wealth_z"], d["W_mmda"]
    )
    vars_out = ["alpha", "beta_pm25", "beta_urban", "beta_pm_urban", "beta_biomass", "beta_wealth", "sigma_bym2", "rho_bym2"]
    summary = az.summary(idata, var_names=vars_out)
    print(summary.to_string())
    summary.to_csv(PROCESSED_DIR / "stage2_parameter_summary.csv")
    out_nc = PROCESSED_DIR / "stage2_bym2_fit.nc"
    if out_nc.exists():
        out_nc.unlink()
    idata.to_netcdf(out_nc)