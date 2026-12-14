import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"


def run_step(script_name: str, label: str) -> None:
    script_path = SRC / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Expected script not found: {script_path}")

    print(f"\n{'=' * 72}")
    print(f"[RUN] {label} ({script_name})")
    print(f"{'=' * 72}", flush=True)

    t0 = time.perf_counter()
    res = subprocess.run([sys.executable, str(script_path)], cwd=str(ROOT))
    elapsed = time.perf_counter() - t0

    if res.returncode != 0:
        print(f"\n[ERROR] {script_name} failed with exit code {res.returncode} after {elapsed:.1f}s.")
        sys.exit(res.returncode)
    print(f"[DONE] {script_name} finished in {elapsed:.1f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Ghana pediatric ARI two-stage Bayesian SAE pipeline."
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Re-run OpenAQ API pull (01) and ACAG S3 clipping (03) even if local files exist.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Fast live-demo mode: runs DHS/ACAG/MMDA assembly, LODO CV, summary export, and figures using the saved MCMC trace.",
    )
    parser.add_argument(
        "--skip-stage1-cv",
        action="store_true",
        help="Skip 05_stage1_spatial_cv.py (22-fold LOSO MCMC) to save time during full runs.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()

    # Fast mode for the <=25% presentation video demo
    if args.demo:
        print("Running in FAST DEMO mode (using cached raw files and saved Stage 2 MCMC trace).")
        required = [
            RAW / "acag" / "ghana_acag_2022_2024.nc",
            RAW / "worldpop" / "gha_pd_2020_1km_UNadj.tif",
            RAW / "shapefiles" / "gha_admin2.shp",
            PROC / "stage1_colocated_training.csv",
            PROC / "stage2_bym2_fit.nc",
        ]
        missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Demo mode requires cached artifacts. Missing: {missing}")

        run_step("05b_build_stage2_inputs.py", "Assemble Real 2022 DHS + ACAG + WorldPop + 260-MMDA Inputs")
        run_step("07_stage2_lodo_cv_and_maps.py", "20-Fold Leave-Districts-Out CV & 260-MMDA Risk Maps")
        run_step("08_export_paper_summary.py", "Spatial Confounding Check & Top-Risk District Summary")
        run_step("09_generate_paper_figures.py", "Generate Publication-Ready Figures")
        print(f"\nDemo pipeline completed cleanly in {time.perf_counter() - t_start:.1f}s.")
        return

    # Full pipeline mode (skips API/S3 pulls if cached unless --refresh-data is set)
    openaq_cached = (PROC / "ghana_openaq_monthly_2022_2024.csv").exists()
    acag_cached = (RAW / "acag" / "ghana_acag_2022_2024.nc").exists() and (
        PROC / "stage1_colocated_training.csv"
    ).exists()

    if args.refresh_data or not openaq_cached:
        run_step("01_pull_openaq_data.py", "Stage 0: Pull 2022-2024 OpenAQ Ground PM2.5 Data")
    else:
        print("[SKIP] 01_pull_openaq_data.py (cached OpenAQ files found; pass --refresh-data to re-pull)")

    if args.refresh_data or not acag_cached:
        run_step("03_clip_acag_and_colocate.py", "Stage 0: Stream/Clip ACAG V6.GL.03 & Colocate Sensors")
    else:
        print("[SKIP] 03_clip_acag_and_colocate.py (cached ACAG cube & training table found)")

    run_step("04_stage1_exposure_fusion.py", "Stage 1: Fit Bayesian Exposure Calibration Model")

    if not args.skip_stage1_cv:
        run_step("05_stage1_spatial_cv.py", "Stage 1: Leave-One-Site-Out (LOSO) Spatial CV")
    else:
        print("[SKIP] 05_stage1_spatial_cv.py (--skip-stage1-cv enabled)")

    run_step("05b_build_stage2_inputs.py", "Stage 1->2 Bridge: Extract DHS Cluster Buffers & BYM2 Basis")
    run_step("06_stage2_bym2_health_model.py", "Stage 2: Fit Cut-Feedback BYM2 Hierarchical Logistic Model")
    run_step("07_stage2_lodo_cv_and_maps.py", "Stage 2: 20-Fold Leave-Districts-Out CV & District Risk Maps")
    run_step("08_export_paper_summary.py", "Diagnostics: Spatial Confounding Check & Named MMDA Rankings")
    run_step("09_generate_paper_figures.py", "Figures: Export Final Diagnostics & Parity Plots")

    print(f"\nFull pipeline completed cleanly in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()