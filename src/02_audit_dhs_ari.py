# src/02_audit_dhs_ari.py
import pandas as pd
import numpy as np

def extract_dhs_ari_cohort(kr_dta_path: str) -> pd.DataFrame:
    cols = [
        "caseid", "v001", "v002", "v005", "v006", "v007", "v008", "v008a",
        "v024", "v025", "v106", "v161", "v190", "v191",
        "b4", "b5", "b19", "h31", "h31b", "h31c"
    ]
    df = pd.read_stata(kr_dta_path, columns=cols, convert_categoricals=False)
    
    # Filter to living children under 60 months
    df = df[(df["b5"] == 1) & (df["b19"] < 60)].copy()
    
    # Construct DHS-VIII strict ARI indicator (1 = Yes, 0 = No)
    has_cough = (df["h31"] == 2)
    rapid_breath = (df["h31b"] == 1)
    chest_related = df["h31c"].isin([1, 3])
    df["ari"] = (has_cough & rapid_breath & chest_related).astype(int)
    
    # Clean covariates
    df["urban"] = (df["v025"] == 1).astype(int)
    # Fuel type: 0 = Clean (Elec/LPG), 1 = Charcoal, 2 = Wood/Crop/Biomass
    df["biomass_fuel"] = np.select(
        [df["v161"].isin([1, 2, 3, 4]), df["v161"] == 7, df["v161"].isin([8, 9, 10, 11])],
        [0, 1, 2],
        default=np.nan
    )
    df["sample_weight"] = df["v005"] / 1_000_000.0
    
    # Map CMC (v008) to YYYYMM string for ACAG linkage
    year = 1900 + ((df["v008"] - 1) // 12).astype(int)
    month = (df["v008"] - 12 * (year - 1900)).astype(int)
    df["ym_str"] = year.astype(str) + month.astype(str).str.zfill(2)
    
    return df.dropna(subset=["ari", "biomass_fuel", "v190", "v106", "b19"])