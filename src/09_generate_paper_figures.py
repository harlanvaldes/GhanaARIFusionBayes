from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import eigh

PROC = Path(__file__).resolve().parent.parent / "data" / "processed"


def fit_stage1_fold(tr: pd.DataFrame, te: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    pm, ps = tr["log_pop_density"].mean(), max(tr["log_pop_density"].std(), 1e-6)
    p_tr = ((tr["log_pop_density"] - pm) / ps).values
    p_te = ((te["log_pop_density"] - pm) / ps).values
    y_tr, x_tr, x_te = np.log(tr["openaq_pm25"].values), np.log(tr["acag_pm25"].values), np.log(te["acag_pm25"].values)
    xm = x_tr.mean()
    xc_tr, xc_te = x_tr - xm, x_te - xm
    u_tr, u_te = tr["urban"].values.astype(float), te["urban"].values.astype(float)
    h_tr, h_te = tr["is_harmattan"].values.astype(float), te["is_harmattan"].values.astype(float)

    X_tr = np.column_stack([np.ones_like(xc_tr), h_tr, xc_tr, u_tr * xc_tr, p_tr * xc_tr])
    X_te = np.column_stack([np.ones_like(xc_te), h_te, xc_te, u_te * xc_te, p_te * xc_te])
    b0 = np.array([xm, 0.0, 1.0, 0.0, 0.0])
    P0 = np.diag(1.0 / (np.array([0.30, 0.15, 0.20, 0.10, 0.10]) ** 2))
    t_tr = (~tr["is_monitor"].astype(bool)).astype(int).values
    t_te = (~te["is_monitor"].astype(bool)).astype(int).values
    r0 = y_tr - x_tr
    sb = max(np.std(r0[t_tr == 0]) if (t_tr == 0).sum() > 2 else 0.18, 0.12)
    sl = max(np.std(r0[t_tr == 1]) if (t_tr == 1).sum() > 2 else 0.28, 0.20)
    W = np.diag(1.0 / (np.where(t_tr == 0, sb, sl) ** 2))
    cov = np.linalg.inv(P0 + X_tr.T @ W @ X_tr)
    bp = cov @ (P0 @ b0 + X_tr.T @ W @ y_tr)
    ss = max(float(pd.Series(y_tr - X_tr @ bp).groupby(tr["site_id"].values).mean().std()) * 0.6, 0.08)
    draws = rng.multivariate_normal(bp, cov, size=2000) @ X_te.T
    tot_sd = np.sqrt(ss ** 2 + np.where(t_te == 0, sb, sl) ** 2)
    return np.exp(rng.normal(draws, tot_sd[None, :]))


def make_figure1():
    train_df = pd.read_csv(PROC / "stage1_colocated_training.csv")
    loso_df = pd.read_csv(PROC / "stage1_loso_predictions.csv")
    d_real = np.load(PROC / "real_ghana_stage2_inputs.npz", allow_pickle=True)
    W_mmda = d_real["W_mmda"]

    ratio = train_df["openaq_pm25"] / train_df["acag_pm25"]
    clean_df = train_df[~((~train_df["is_monitor"].astype(bool)) & (ratio > 3.5))].copy()

    rng = np.random.default_rng(6420)
    rows = []
    for site in sorted(clean_df["site_id"].unique()):
        m = clean_df["site_id"] == site
        med = np.median(fit_stage1_fold(clean_df[~m], clean_df[m], rng), axis=0)
        for i, (_, r) in enumerate(clean_df[m].iterrows()):
            rows.append({"urban": "Urban" if r["urban"] == 1 else "Peri-Urban/Rural", "y_true": r["openaq_pm25"], "fused_median": med[i]})
    clean_res = pd.DataFrame(rows)

    Q = np.diag(W_mmda.sum(axis=1)) - W_mmda
    ev, ec = eigh(Q)
    pos = ev > 1e-6
    unscaled_vars = np.sum((ec[:, pos] ** 2) / ev[pos], axis=1)
    s_bym2 = float(np.exp(np.mean(np.log(unscaled_vars))))
    scaled_vars = unscaled_vars / s_bym2

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300)

    ax = axes[0]
    for lbl, mk, col in [("Urban", "o", "#1f77b4"), ("Peri-Urban/Rural", "X", "#ff7f0e")]:
        sub = loso_df[loso_df["urban"] == lbl]
        ax.scatter(sub["y_true"], sub["fused_median"], label=lbl, marker=mk, c=col, s=45, alpha=0.8, edgecolors="w", lw=0.5)
    ax.plot([0, 220], [0, 220], "k--", lw=1.1, label="1:1 Parity")
    ax.annotate("Optical Fouling Glitch\n(120–212 µg/m³)", xy=(166, 16), xytext=(95, 65),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2), fontsize=8.5, fontweight="bold", color="#d62728")
    ax.set_title("A. Before Fix: Unscreened LOSO CV\n(RMSE = 22.39 vs Raw 20.30 µg/m³)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Observed OpenAQ PM2.5 (µg/m³)")
    ax.set_ylabel("Fused Stage 1 PM2.5 (µg/m³)")
    ax.set_xlim(0, 225)
    ax.set_ylim(0, 110)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1]
    for lbl, mk, col in [("Urban", "o", "#1f77b4"), ("Peri-Urban/Rural", "X", "#2ca02c")]:
        sub = clean_res[clean_res["urban"] == lbl]
        ax.scatter(sub["y_true"], sub["fused_median"], label=lbl, marker=mk, c=col, s=45, alpha=0.85, edgecolors="w", lw=0.5)
    ax.plot([0, 80], [0, 80], "k--", lw=1.1, label="1:1 Parity")
    ax.set_title("B. After Fix: Centered + QC LOSO CV\n(RMSE = 9.38 vs Raw 10.95 µg/m³, 93.7% Cov)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Observed OpenAQ PM2.5 (µg/m³)")
    ax.set_ylabel("Fused Stage 1 PM2.5 (µg/m³)")
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 80)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.hist(unscaled_vars, bins=22, alpha=0.65, color="#d62728", label=f"Unscaled ICAR (Geo. Mean = {s_bym2:.2f})")
    ax.hist(scaled_vars, bins=22, alpha=0.75, color="#1f77b4", label="BYM2 Scaled ICAR (Geo. Mean = 1.00)")
    ax.axvline(1.0, color="k", linestyle="--", lw=1.2, label="Target Unit Variance (1.0)")
    ax.set_title(f"C. Stage 2 BYM2 Adjacency Scaling\n({len(W_mmda)} Ghana Districts Marginal Variance)", fontsize=10, fontweight="bold")
    ax.set_xlabel("District Marginal Variance diag(Q⁻)")
    ax.set_ylabel(f"Number of Districts (Total = {len(W_mmda)})")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out1 = PROC / "stage1_debugged_and_stage2_bym2_prep.png"
    plt.savefig(out1, dpi=300)
    plt.close()
    print(f"Saved: {out1}")


def make_figure2():
    df = pd.read_csv(PROC / "stage2_parameter_summary.csv").rename(columns={"Unnamed: 0": "parameter"}).set_index("parameter")
    fixed_params = ["beta_pm25", "beta_urban", "beta_pm_urban", "beta_biomass", "beta_wealth"]
    labels = {
        "beta_pm25": "Ambient log-PM2.5\n(per log-unit)",
        "beta_urban": "Urban Residence\n(vs. Rural)",
        "beta_pm_urban": "Urban × log-PM2.5\nInteraction",
        "beta_biomass": "Indoor Cooking Fuel\n(Clean → Charcoal → Wood)",
        "beta_wealth": "Household Wealth\n(per +1 SD)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    ax = axes[0]
    for i, p in enumerate(fixed_params):
        r = df.loc[p]
        m, lo, hi = np.exp(r["mean"]), np.exp(r["hdi_3%"]), np.exp(r["hdi_97%"])
        col = "#2ca02c" if p == "beta_wealth" else "#1f77b4"
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4.5, markersize=7)
        ax.text(hi + 0.05, i, f"OR={m:.2f} [{lo:.2f}, {hi:.2f}]", va="center", fontsize=8.2)
    ax.axvline(1.0, color="#d62728", linestyle="--", lw=1.3, label="Null Effect (OR = 1.0)")
    ax.set_yticks(np.arange(len(fixed_params)))
    ax.set_yticklabels([labels[p] for p in fixed_params], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.05, 2.35)
    ax.set_xlabel("Adjusted Odds Ratio (94% Posterior HDI)")
    ax.set_title("A. Real 2022 Ghana DHS Fixed-Effect Odds Ratios", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    sig, rho = df.loc["sigma_bym2", "mean"], df.loc["rho_bym2", "mean"]
    v_tot, v_iid, v_str = sig ** 2, (1.0 - rho) * sig ** 2, rho * sig ** 2
    mor = np.exp(np.sqrt(2.0) * sig * 0.6745)
    bars = ax.bar(
        ["Total District\nVariance (σ²)", f"Unstructured IID\n(1 - ρ)σ² = {(1-rho)*100:.1f}%", f"Structured ICAR\nρσ² = {rho*100:.1f}%"],
        [v_tot, v_iid, v_str],
        color=["#34495e", "#ff7f0e", "#2ca02c"], alpha=0.88, edgecolor="k", lw=0.8, width=0.52,
    )
    for b, v in zip(bars, [v_tot, v_iid, v_str]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"Var = {v:.3f}\n(SD = {np.sqrt(v):.3f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, v_tot + 0.18)
    ax.set_ylabel("District Log-Odds Variance Component")
    ax.set_title(f"B. Real 260-District BYM2 Variance Decomposition\n(σ = {sig:.3f}, ρ = {rho:.3f}, MOR = {mor:.2f})", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out2 = PROC / "real_stage2_posterior_diagnostics.png"
    plt.savefig(out2, dpi=300)
    plt.close()
    print(f"Saved: {out2}")


if __name__ == "__main__":
    make_figure1()
    make_figure2()