from pathlib import Path
import numpy as np
import pandas as pd
import pymc as pm
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_CSV = PROCESSED_DIR / "stage1_colocated_training.csv"
CV_RESULTS_CSV = PROCESSED_DIR / "stage1_loso_evaluation_table.csv"
CV_PREDS_CSV = PROCESSED_DIR / "stage1_loso_predictions.csv"
CV_PLOT_PNG = PROCESSED_DIR / "stage1_loso_parity_plot.png"


def get_best_sampler() -> str:
    """Detects fastest installed NUTS backend (nutpie -> numpyro -> pymc)."""
    try:
        import nutpie
        return "nutpie"
    except Exception:
        pass
    try:
        import numpyro
        import jax
        return "numpyro"
    except Exception:
        pass
    return "pymc"


def run_single_loso_fold(train_df: pd.DataFrame, test_df: pd.DataFrame, sampler: str, rng: np.random.Generator) -> np.ndarray:
    """Fits Stage 1 on train_df and generates out-of-sample posterior predictive PM2.5 draws for test_df."""
    # Re-standardize log_pop_density strictly using training fold statistics to prevent CV leakage
    pop_mean = train_df["log_pop_density"].mean()
    pop_sd = train_df["log_pop_density"].std()
    pop_sd = pop_sd if pop_sd > 1e-6 else 1.0

    pop_train = ((train_df["log_pop_density"] - pop_mean) / pop_sd).values.astype(float)
    pop_test  = ((test_df["log_pop_density"] - pop_mean) / pop_sd).values.astype(float)

    log_y_train = np.log(train_df["openaq_pm25"].values)
    log_x_train = np.log(train_df["acag_pm25"].values)
    log_x_test  = np.log(test_df["acag_pm25"].values)

    urban_train = train_df["urban"].values.astype(float)
    urban_test  = test_df["urban"].values.astype(float)

    harm_train  = train_df["is_harmattan"].values.astype(float)
    harm_test   = test_df["is_harmattan"].values.astype(float)

    tier_train  = (~train_df["is_monitor"].astype(bool)).astype(int).values
    tier_test   = (~test_df["is_monitor"].astype(bool)).astype(int).values

    all_months = sorted(list(set(train_df["ym_str"].astype(str)).union(set(test_df["ym_str"].astype(str)))))
    month_to_idx = {m: i for i, m in enumerate(all_months)}
    m_idx_train = np.array([month_to_idx[str(m)] for m in train_df["ym_str"]])
    m_idx_test  = np.array([month_to_idx[str(m)] for m in test_df["ym_str"]])

    site_idx_train, unique_train_sites = pd.factorize(train_df["site_id"].astype(str), sort=True)

    with pm.Model() as model:
        alpha_0 = pm.Normal("alpha_0", mu=0.0, sigma=0.4)
        alpha_harm = pm.Normal("alpha_harmattan", mu=0.0, sigma=0.3)
        beta_0 = pm.Normal("beta_0", mu=1.0, sigma=0.25)
        beta_urban = pm.Normal("beta_urban", mu=0.0, sigma=0.15)
        beta_pop = pm.Normal("beta_pop", mu=0.0, sigma=0.15)

        sigma_month = pm.HalfNormal("sigma_month", sigma=0.2)
        z_month = pm.Normal("z_month", mu=0.0, sigma=1.0, shape=len(all_months))
        gamma_month = z_month * sigma_month

        sigma_site = pm.HalfNormal("sigma_site", sigma=0.15)
        z_site = pm.Normal("z_site", mu=0.0, sigma=1.0, shape=len(unique_train_sites))
        u_site = z_site * sigma_site

        sigma_sensor = pm.HalfNormal("sigma_sensor", sigma=[0.12, 0.30], shape=2)

        slope_train = beta_0 + beta_urban * urban_train + beta_pop * pop_train
        mu_train = (
            alpha_0
            + alpha_harm * harm_train
            + gamma_month[m_idx_train]
            + u_site[site_idx_train]
            + slope_train * log_x_train
        )

        pm.Normal("y_obs", mu=mu_train, sigma=sigma_sensor[tier_train], observed=log_y_train)

        # Structural mean at held-out test site
        slope_test = beta_0 + beta_urban * urban_test + beta_pop * pop_test
        mu_test_struct = pm.Deterministic(
            "mu_test_struct",
            alpha_0 + alpha_harm * harm_test + gamma_month[m_idx_test] + slope_test * log_x_test
        )

        sample_kwargs = dict(draws=500, tune=500, chains=2, random_seed=6420, target_accept=0.90, progressbar=False)
        if sampler in ("nutpie", "numpyro"):
            sample_kwargs["nuts_sampler"] = sampler
        else:
            sample_kwargs["cores"] = 1  # Avoid Windows multiprocessing overhead per fold

        idata = pm.sample(**sample_kwargs)

    # Extract posterior samples: shape (n_samples, len(test_df))
    mu_samples = idata.posterior["mu_test_struct"].stack(sample=("chain", "draw")).values.T
    sig_site_samples = idata.posterior["sigma_site"].stack(sample=("chain", "draw")).values[:, None]
    sig_sens_samples = idata.posterior["sigma_sensor"].stack(sample=("chain", "draw")).values.T[:, tier_test]

    # Total out-of-sample variance on log scale = site heterogeneity + sensor noise
    total_sd = np.sqrt(sig_site_samples ** 2 + sig_sens_samples ** 2)
    log_y_pred = rng.normal(loc=mu_samples, scale=total_sd)
    return np.exp(log_y_pred)


def execute_loso_cv(df: pd.DataFrame):
    sampler = get_best_sampler()
    rng = np.random.default_rng(6420)
    sites = sorted(df["site_id"].unique())
    print(f"Running Leave-One-Site-Out (LOSO) CV across {len(sites)} spatial sites using '{sampler}'...")

    predictions = []
    for idx, site in enumerate(sites, 1):
        test_mask = (df["site_id"] == site)
        train_df = df[~test_mask].copy()
        test_df  = df[test_mask].copy()

        print(f"  -> Fold [{idx}/{len(sites)}] Holding out {site} ({len(test_df)} station-months)...", end=" ", flush=True)
        draws = run_single_loso_fold(train_df, test_df, sampler, rng)
        print("Done")

        # Use posterior median & mean alongside 95% predictive interval
        p_mean   = np.mean(draws, axis=0)
        p_median = np.median(draws, axis=0)
        p_lo     = np.percentile(draws, 2.5, axis=0)
        p_hi     = np.percentile(draws, 97.5, axis=0)

        for i, (_, row) in enumerate(test_df.iterrows()):
            predictions.append({
                "site_id": site,
                "location_name": row["location_name"],
                "ym_str": row["ym_str"],
                "urban": "Urban" if row["urban"] == 1 else "Peri-Urban/Rural",
                "y_true": row["openaq_pm25"],
                "raw_acag": row["acag_pm25"],
                "fused_mean": p_mean[i],
                "fused_median": p_median[i],
                "ci_2.5": p_lo[i],
                "ci_97.5": p_hi[i],
            })

    res_df = pd.DataFrame(predictions)
    res_df.to_csv(CV_PREDS_CSV, index=False)

    eval_records = []
    for group in ["All Sites", "Urban", "Peri-Urban/Rural"]:
        sub = res_df if group == "All Sites" else res_df[res_df["urban"] == group]
        if sub.empty:
            continue

        y = sub["y_true"].values
        raw = sub["raw_acag"].values
        fused = sub["fused_median"].values  # Median is standard point estimator for log-normal posteriors
        lo = sub["ci_2.5"].values
        hi = sub["ci_97.5"].values

        eval_records.append({
            "Stratum": group,
            "N_Obs": len(sub),
            "Raw_ACAG_RMSE": round(np.sqrt(np.mean((raw - y) ** 2)), 2),
            "Fused_Stage1_RMSE": round(np.sqrt(np.mean((fused - y) ** 2)), 2),
            "Raw_ACAG_Bias": round(np.mean(raw - y), 2),
            "Fused_Stage1_Bias": round(np.mean(fused - y), 2),
            "CI95_Coverage_Pct": round(np.mean((y >= lo) & (y <= hi)) * 100.0, 1),
            "CI95_Sharpness_ugm3": round(np.mean(hi - lo), 1),
        })

    eval_table = pd.DataFrame(eval_records)
    eval_table.to_csv(CV_RESULTS_CSV, index=False)

    print("\n" + "=" * 85)
    print("STAGE 1 LEAVE-ONE-SITE-OUT (LOSO) VALIDATION TABLE")
    print("=" * 85)
    print(eval_table.to_string(index=False))

    plt.figure(figsize=(7, 6), dpi=300)
    sns.scatterplot(data=res_df, x="y_true", y="fused_median", hue="urban", style="urban", s=65, alpha=0.85)
    max_val = max(res_df["y_true"].max(), res_df["fused_median"].max()) + 10
    plt.plot([0, max_val], [0, max_val], "k--", lw=1.2, label="1:1 Parity")
    plt.title("Stage 1 Out-of-Sample Calibration (Leave-One-Site-Out CV)", fontsize=11, fontweight="bold")
    plt.xlabel("Observed Ground PM2.5 (OpenAQ, µg/m³)", fontsize=10)
    plt.ylabel("Posterior Predictive Fused PM2.5 (µg/m³)", fontsize=10)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(CV_PLOT_PNG)
    plt.close()
    print(f"\nSaved parity diagnostic plot to: {CV_PLOT_PNG}")


if __name__ == "__main__":
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"Missing {TRAIN_CSV}. Run 03_clip_acag_and_colocate.py first.")
    df_data = pd.read_csv(TRAIN_CSV)
    execute_loso_cv(df_data)