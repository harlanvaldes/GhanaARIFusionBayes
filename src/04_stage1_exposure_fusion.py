from pathlib import Path
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_CSV = PROCESSED_DIR / "stage1_colocated_training.csv"
MODEL_TRACE_NC = PROCESSED_DIR / "stage1_model_fit.nc"
SUMMARY_CSV = PROCESSED_DIR / "stage1_parameter_summary.csv"


def get_best_sampler() -> str:
    """Safely detects fastest working sampler without crashing on Windows."""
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


def build_and_fit_stage1(df: pd.DataFrame):
    print(f"\n[1/3] Building PyMC model for {len(df)} sensor-month observations...")

    # Log-transformed quantities
    log_y = np.log(df["openaq_pm25"].values)
    log_x = np.log(df["acag_pm25"].values)
    urban = df["urban"].values.astype(float)
    pop_std = df["log_pop_density_std"].values.astype(float)
    harm = df["is_harmattan"].values.astype(float)
    
    # 0 = Reference BAM monitor, 1 = Low-cost Clarity/AirGradient
    sensor_tier = (~df["is_monitor"].astype(bool)).astype(int).values

    # Factorize categorical grouping indices
    month_idx, unique_months = pd.factorize(df["ym_str"].astype(str), sort=True)
    site_idx, unique_sites = pd.factorize(df["site_id"].astype(str), sort=True)

    coords = {
        "month": unique_months,
        "site": unique_sites,
        "sensor_tier": ["reference_bam", "low_cost_sensor"],
        "obs_id": np.arange(len(df))
    }

    with pm.Model(coords=coords) as model:
        # 1. Structural calibration parameters
        alpha_0 = pm.Normal("alpha_0", mu=0.0, sigma=0.4)
        alpha_harm = pm.Normal("alpha_harmattan", mu=0.0, sigma=0.3)

        beta_0 = pm.Normal("beta_0", mu=1.0, sigma=0.25)
        beta_urban = pm.Normal("beta_urban", mu=0.0, sigma=0.15)
        beta_pop = pm.Normal("beta_pop", mu=0.0, sigma=0.15)

        # 2. Hierarchical seasonal month deviation (non-centered)
        sigma_month = pm.HalfNormal("sigma_month", sigma=0.2)
        z_month = pm.Normal("z_month", mu=0.0, sigma=1.0, dims="month")
        gamma_month = pm.Deterministic("gamma_month", z_month * sigma_month, dims="month")

        # 3. Spatial site-level unstructured random effect
        sigma_site = pm.HalfNormal("sigma_site", sigma=0.15)
        z_site = pm.Normal("z_site", mu=0.0, sigma=1.0, dims="site")
        u_site = pm.Deterministic("u_site", z_site * sigma_site, dims="site")

        # 4. Instrument error (BAM vs Low-Cost)
        sigma_sensor = pm.HalfNormal("sigma_sensor", sigma=[0.12, 0.30], dims="sensor_tier")

        # Expected log(PM2.5)
        slope = beta_0 + beta_urban * urban + beta_pop * pop_std
        mu = alpha_0 + alpha_harm * harm + gamma_month[month_idx] + u_site[site_idx] + slope * log_x

        # Likelihood
        pm.Normal(
            "y_obs",
            mu=mu,
            sigma=sigma_sensor[sensor_tier],
            observed=log_y,
            dims="obs_id"
        )

        sampler = get_best_sampler()
        print(f"[2/3] Sampling 4 chains (1000 draws, 1000 tune) using engine: '{sampler}'...")
        
        sample_kwargs = dict(draws=1000, tune=1000, chains=4, random_seed=6420, target_accept=0.92)
        if sampler in ("nutpie", "numpyro"):
            sample_kwargs["nuts_sampler"] = sampler

        idata = pm.sample(**sample_kwargs)

    return idata


if __name__ == "__main__":
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"Missing {TRAIN_CSV}. Run 03_clip_acag_and_colocate.py first.")

    df_train = pd.read_csv(TRAIN_CSV)
    idata = build_and_fit_stage1(df_train)

    print("\n[3/3] Inspecting posterior convergence diagnostics:")
    params = ["alpha_0", "alpha_harmattan", "beta_0", "beta_urban", "beta_pop", "sigma_month", "sigma_site", "sigma_sensor"]
    summary = az.summary(idata, var_names=params)
    print(summary[["mean", "sd", "hdi_3%", "hdi_97%", "ess_bulk", "r_hat"]].to_string())

    summary.to_csv(SUMMARY_CSV)
    idata.to_netcdf(MODEL_TRACE_NC)
    print(f"\nSaved summary to: {SUMMARY_CSV}")
    print(f"Saved MCMC trace to: {MODEL_TRACE_NC}")