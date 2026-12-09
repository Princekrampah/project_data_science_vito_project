#!/usr/bin/env python3
"""Turn the raw BirdWatch optimisation outputs (~1.4 GB of CSV) into small
Parquet/JSON files the dashboard can load instantly.

Inputs  (read-only, never committed): the project data folder from the team Drive
Outputs: data/cells.parquet, data/solutions.parquet, data/summary.json (git-ignored)

Where the data folder is looked for, in this order:
  1. python prep.py --raw /path/to/data_folder
  2. the BIRDWATCH_RAW environment variable
  3. opti_data/ at the repo root (next to this folder; git-ignored)

The data folder must contain (same layout as the team Drive):
  Optimization results/Arnoud/Budget/...                 (budget MILP runs)
  Optimization results/Sulaiman/SBP Optimization files/  (SBP results, optional)
  Information Bird Watch use case (VITO)/data/...        (VITO settings files)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
DEFAULT_RAW = HERE.parent / "opti_data"
OUT = HERE / "data"

REQUIRED = [
    Path("Optimization results") / "Arnoud" / "Budget" / "no_treatment_solution_continuous.csv",
    Path("Information Bird Watch use case (VITO)") / "data" / "Settings file optimisation - BE_FL"
    / "BE_Flanders_SBP_scenario" / "Input_MooVcore_BE_Flanders_SBP_scenario_updated.xlsx",
]


def find_raw(cli_value):
    """Resolve the data folder (CLI > env var > default) and check its layout."""
    raw = cli_value or os.environ.get("BIRDWATCH_RAW") or DEFAULT_RAW
    raw = Path(raw).expanduser().resolve()
    missing = [p for p in REQUIRED if not (raw / p).exists()]
    if missing:
        sys.exit(
            f"Data folder not usable: {raw}\nMissing:\n"
            + "\n".join(f"  - {p}" for p in missing)
            + "\n\nDownload the project data from the team Drive, then either put it in "
              f"{DEFAULT_RAW}\nor run:  python prep.py --raw /path/to/data_folder\n"
              "(or set the BIRDWATCH_RAW environment variable). Never commit the data.")
    return raw

# Fishnet definition (verified against fishnet_Parcels_Flanders_points.shp):
# Raster_id == fishnet Id (FID), row-major from the south-west corner,
# cell centres in ETRS89-LAEA (EPSG:3035).
NCOLS, X0, Y0, CELL = 1157, 3799900.0, 3074700.0, 200.0

SPECIES = [
    "Alauda_arvensis", "Anthus_pratensis", "Emberiza_citrinella", "Limosa_limosa",
    "Passer_montanus", "Streptopelia_turtur", "Sturnus_vulgaris", "Vanellus_vanellus",
]
COMMON = {
    "Alauda_arvensis": "Eurasian skylark", "Anthus_pratensis": "Meadow pipit",
    "Emberiza_citrinella": "Yellowhammer", "Limosa_limosa": "Black-tailed godwit",
    "Passer_montanus": "Tree sparrow", "Streptopelia_turtur": "European turtle dove",
    "Sturnus_vulgaris": "Common starling", "Vanellus_vanellus": "Northern lapwing",
}
TREATMENTS = [
    "no_treatment", "Fauna_grassland_3", "hedge_removal", "Fauna_edge",
    "Fauna_food_crop_crop_rotation", "Fauna_arable_land", "Hedge", "Farm_pond",
]
BUDGETS = {  # euros -> solution file (binary suitability)
    0: "no_treatment_solution_solution.csv",
    100_000: "100K/budget_solution_100000.csv",
    1_000_000: "1M/budget_solution_1000000.csv",
    5_000_000: "5M/budget_solution_5000000.csv",
    10_000_000: "10M/budget_solution_10000000.csv",
    25_000_000: "25M/budget_solution_25000000.csv",
    50_000_000: "50M/budget_solution_50000000.csv",
    100_000_000: "100M/budget_solution_100000000.csv",
}
BITS = np.array([1 << i for i in range(len(SPECIES))], dtype=np.uint16)


def species_mask(df):
    """Pack the 8 binary species columns into one uint8 bitmask."""
    return (df[SPECIES].to_numpy(dtype=np.uint16) @ BITS).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", help="path to the project data folder (see above)")
    raw = find_raw(ap.parse_args().raw)
    print(f"Reading data from: {raw}")
    budget_dir = raw / "Optimization results" / "Arnoud" / "Budget"
    sbp_xlsx = (raw / "Information Bird Watch use case (VITO)" / "data"
                / "Settings file optimisation - BE_FL" / "BE_Flanders_SBP_scenario"
                / "Input_MooVcore_BE_Flanders_SBP_scenario_updated.xlsx")
    OUT.mkdir(exist_ok=True)

    # --- Baseline: continuous scores + coordinates ---------------------------
    print("baseline…")
    base = pd.read_csv(budget_dir / "no_treatment_solution_continuous.csv")
    cells = pd.DataFrame({"raster_id": base.Raster_id.astype(np.int32)})
    rid = cells.raster_id.to_numpy()
    x = X0 + CELL * (rid % NCOLS)
    y = Y0 + CELL * (rid // NCOLS)
    lon, lat = Transformer.from_crs(3035, 4326, always_xy=True).transform(x, y)
    cells["lon"] = np.round(lon, 6).astype(np.float32)
    cells["lat"] = np.round(lat, 6).astype(np.float32)
    for sp in SPECIES:
        cells[f"hs_{sp}"] = base[sp].astype(np.float32).round(4)
    cells["base_mask"] = species_mask((base[SPECIES] >= 0.66).astype(int))

    # --- SBP zone membership --------------------------------------------------
    print("SBP zones…")
    sheets = pd.read_excel(sbp_xlsx, sheet_name=None, engine="openpyxl")
    zone_cols = {"L_limosa": "zone_godwit", "S_turtur": "zone_turtledove",
                 "E_citrinella": "zone_arable"}
    for sheet, col in zone_cols.items():
        z = sheets[sheet][["Raster_id", "Zone"]].drop_duplicates("Raster_id")
        cells = cells.merge(z.rename(columns={"Raster_id": "raster_id", "Zone": col}),
                            on="raster_id", how="left")
        cells[col] = cells[col].fillna(0).astype(np.int8)
    targets = {
        "godwit": sheets["L_limosa_targets"].to_dict("records"),
        "turtledove": sheets["S_turtur_targets"].to_dict("records"),
        "arable": sheets["E_citrinella_targets"].to_dict("records"),
    }
    rates = sheets["source_treatment"].iloc[:, :4].dropna().to_dict("records")

    # --- Budget solutions (store only treated cells) --------------------------
    summary_rows, sol_parts = [], []
    tcode = {t: i for i, t in enumerate(TREATMENTS)}
    base_mask = cells.set_index("raster_id").base_mask
    for budget, rel in BUDGETS.items():
        print(f"budget {budget:,}…")
        df = pd.read_csv(budget_dir / rel)
        df["mask"] = species_mask(df)
        untreated = df.treatment == "no_treatment"
        # Sanity check: untreated cells must keep their baseline suitability.
        assert (df.loc[untreated, "mask"].to_numpy()
                == base_mask.loc[df.loc[untreated, "Raster_id"]].to_numpy()).all()
        tr = df[~untreated]
        sol_parts.append(pd.DataFrame({
            "budget": np.int64(budget),
            "raster_id": tr.Raster_id.astype(np.int32),
            "treatment": tr.treatment.map(tcode).astype(np.int8),
            "cost": tr.cost.astype(np.float32),
            "mask": tr["mask"].astype(np.uint8),
        }))
        in_td = df.Raster_id.isin(cells.raster_id[cells.zone_turtledove > 0])
        summary_rows.append({
            "budget": budget,
            "spent": float(df.cost.sum()),
            "pairs": int(df[SPECIES].to_numpy().sum()),
            "cells_treated": int((~untreated).sum()),
            "per_species": {sp: int(df[sp].sum()) for sp in SPECIES},
            "per_treatment": {t: int((df.treatment == t).sum()) for t in TREATMENTS},
            "hedge_removal_in_turtledove_zone":
                int(((df.treatment == "hedge_removal") & in_td).sum()),
        })

    # --- SBP scenario (Sulaiman's relaxed min-cost solution) --------------------
    # Stored like a budget run, under the sentinel budget -1.
    sbp_dir = next((raw / "Optimization results" / "Sulaiman").glob("SBP Optimization files*"),
                   None)
    if sbp_dir is not None:
        print("SBP scenario…")
        sol = pd.read_csv(sbp_dir / "sbp_relaxed_solution.csv")
        sbp_cells = set(cells.raster_id[(cells.zone_godwit > 0) | (cells.zone_turtledove > 0)
                                        | (cells.zone_arable > 0)])
        assert set(sol.Raster_id) == sbp_cells, "SBP solution cells differ from VITO's zones"
        # Suitability of the chosen treatment, for all 8 species, from the same
        # binary table the budget runs were built from.
        tb = pd.read_csv(budget_dir / "Treatments_bin.csv")
        tb = tb[tb.Raster_id.isin(sbp_cells)]
        long = tb.melt(["Raster_id", "Species"], var_name="Treatment", value_name="ok")
        chosen = long.merge(sol[["Raster_id", "Treatment"]], on=["Raster_id", "Treatment"])
        wide = chosen.pivot(index="Raster_id", columns="Species", values="ok")[SPECIES]
        sol = sol.set_index("Raster_id")
        sol["mask"] = pd.Series(species_mask(wide), index=wide.index)
        # Check against Sulaiman's own per-species outcome (4 SBP species).
        comp = pd.read_csv(sbp_dir / "sbp_suitability_comparison.csv")
        piv = comp.pivot(index="Raster_id", columns="Species", values="Optimized_Suitable")
        mismatch = int((wide.loc[piv.index, piv.columns] != piv).to_numpy().sum())
        assert mismatch == 0, f"{mismatch} suitability values differ from Sulaiman's file"
        cost = sol.Subsidy_Cost  # admin fee excluded (VITO: modelling penalty only)
        print(f"  checks passed; subsidy cost €{cost.sum():,.2f}")

        treated = sol.Treatment != "no_treatment"
        tr = sol[treated]
        sol_parts.append(pd.DataFrame({
            "budget": np.int64(-1),
            "raster_id": tr.index.astype(np.int32),
            "treatment": tr.Treatment.map(tcode).astype(np.int8),
            "cost": tr.Subsidy_Cost.astype(np.float32),
            "mask": tr["mask"].astype(np.uint8),
        }))
        # Whole-Flanders totals: cells outside the SBP zones keep their baseline.
        full = base_mask.copy()
        full.loc[sol.index] = sol["mask"]
        bits = ((full.to_numpy()[:, None] & BITS[None, :].astype(np.uint8)) > 0)
        in_td = sol.index.isin(cells.raster_id[cells.zone_turtledove > 0])
        counts = sol.Treatment.value_counts()
        summary_rows.append({
            "budget": -1,
            "scenario": "sbp",
            "spent": float(cost.sum()),
            "spent_incl_admin": float(sol.Total_Cost.sum()),
            "pairs": int(bits.sum()),
            "cells_treated": int(treated.sum()),
            "per_species": {sp: int(bits[:, i].sum()) for i, sp in enumerate(SPECIES)},
            "per_treatment": {t: int(counts.get(t, 0)) for t in TREATMENTS},
            "hedge_removal_in_turtledove_zone":
                int(((sol.Treatment == "hedge_removal") & in_td).sum()),
            "target_results": pd.read_csv(
                sbp_dir / "sbp_relaxed_target_results.csv").to_dict("records"),
        })
    else:
        print("SBP results not found - skipping the SBP scenario")

    pd.concat(sol_parts).to_parquet(OUT / "solutions.parquet", index=False)
    cells.to_parquet(OUT / "cells.parquet", index=False)
    (OUT / "summary.json").write_text(json.dumps({
        "species": SPECIES, "common_names": COMMON, "treatments": TREATMENTS,
        "budgets": summary_rows, "sbp_targets": targets, "rates": rates,
        "n_cells": int(len(cells)),
    }, indent=1, default=float))
    for f in OUT.iterdir():
        print(f"  {f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
