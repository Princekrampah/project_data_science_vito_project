#!/usr/bin/env python3
"""Turn the raw BirdWatch optimisation outputs (~1.4 GB of CSV) into small
Parquet/JSON files the dashboard can load instantly, and check on the way that
the result files agree with each other and with VITO's tables.

Inputs  (read-only, never committed): the project data folder from the team Drive
Outputs: data/cells.parquet, data/solutions.parquet, data/summary.json (git-ignored)
         summary.json also holds the check results, the fingerprints of every input
         file (shown in the "Data & checks" tab) and the boxplot statistics of the
         habitat-suitability scores per plan and species (shown in the "Species" tab).

Where the data folder is looked for, in this order:
  1. python prep.py --raw /path/to/data_folder
  2. the BIRDWATCH_RAW environment variable
  3. opti_data/ at the repo root (next to this folder; git-ignored)

The data folder must contain (same layout as the team Drive):
  Optimization results/Arnoud/Budget/...                 (budget MILP runs, one folder
                                                          per budget: 100K/, 1M/, …, 6698820/)
  Optimization results/Sulaiman/SBP Optimization files/  (SBP results, optional)
  Information Bird Watch use case (VITO)/data/...        (VITO settings files)

Exit code 1 when a check FAILS (the data files are still written, so the
dashboard can show what is wrong).
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime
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
NCOLS, NROWS, X0, Y0, CELL = 1157, 467, 3799900.0, 3074700.0, 200.0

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
SAME_MONEY_TOLERANCE = 0.005   # a budget within 0.5% of the SBP cost counts as "same money"


def folder_name(budget):
    """Folder of a budget run: 100K, 1M, … or the amount in full (6698820), as the optimiser names it."""
    for div, suffix in ((1_000_000, "M"), (1_000, "K")):
        if budget >= div and budget % div == 0:
            return f"{budget // div}{suffix}"
    return str(budget)


def find_budgets(budget_dir):
    """euros -> solution file: every <folder>/budget_solution_<euros>.csv in the Budget folder
    (so a new run, e.g. the one with the SBP plan's cost, shows up without code changes).
    Copies in other folders (e.g. All/) are skipped."""
    found = {0: "no_treatment_solution_solution.csv"}
    for f in sorted(budget_dir.glob("*/budget_solution_*.csv")):
        m = re.fullmatch(r"budget_solution_(\d+)\.csv", f.name)
        if m and f.parent.name == folder_name(int(m.group(1))):
            found[int(m.group(1))] = f"{f.parent.name}/{f.name}"
    return dict(sorted(found.items()))
BITS = np.array([1 << i for i in range(len(SPECIES))], dtype=np.uint16)
HS_DIR = (Path("Information Bird Watch use case (VITO)") / "data"
          / "Habitat suitability values for different treatment options - BE_FL")


def species_mask(df):
    """Pack the 8 binary species columns into one uint8 bitmask."""
    return (df[SPECIES].to_numpy(dtype=np.uint16) @ BITS).astype(np.uint8)


def unpack(mask):
    """uint8 bitmasks -> (n, 8) boolean array, one column per species."""
    return (np.asarray(mask, dtype=np.uint8)[:, None] & BITS.astype(np.uint8)[None, :]) > 0


def box_stats(x):
    """Boxplot numbers (whiskers at 1.5 x IQR) and the share of cells at or above 0.66."""
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = x[x >= q1 - 1.5 * iqr].min(), x[x <= q3 + 1.5 * iqr].max()
    r = lambda v: round(float(v), 4)
    return {"q1": r(q1), "median": r(med), "q3": r(q3), "lo": r(lo), "hi": r(hi),
            "n": int(len(x)), "above": r((x >= 0.66).mean())}


def hs_boxes(hs, code):
    """HS scores of the cells that get a measure in one plan: today vs. with the plan."""
    idx = np.flatnonzero(code > 0)
    if len(idx) == 0:
        return None
    return {sp: {"before": box_stats(hs[0, idx, k].astype(float)),
                 "after": box_stats(hs[code[idx], idx, k].astype(float))}
            for k, sp in enumerate(SPECIES)}


MAX_DETERIORATION = 0.05   # relative, confirmed by VITO (Axel-Jan, company meeting 26 Oct)


def deterioration(hs, code):
    """Check VITO's deterioration rule for one plan, per species.

    Rule (confirmed by VITO): a cell that is suitable today (HS >= 0.66) may not lose
    more than 5% of its score (relative: 0.80 may drop to 0.76). Falling below 0.66
    is allowed as long as the drop stays within 5%.
    Returns counts per species: drops > 5% that cross below 0.66, drops > 5% that stay
    suitable, and drops below 0.66 that stay within the 5% rule (allowed).
    """
    cells_idx = np.arange(hs.shape[1])
    before = hs[0].astype(float)
    after = hs[code, cells_idx].astype(float)
    was = before >= 0.66
    over = was & (after < before * (1 - MAX_DETERIORATION) - 1e-9)
    below = was & (after < 0.66)
    to_dict = lambda m: {sp: int(m[:, k].sum()) for k, sp in enumerate(SPECIES)}
    return {"over5_lost": to_dict(over & below), "over5_kept": to_dict(over & ~below),
            "within5_lost": to_dict(below & ~over)}


def label(budget):
    if budget == 0:
        return "Baseline"
    if budget % 1_000:                      # not a round amount, e.g. the SBP cost
        return f"€{budget:,.0f}"
    return f"€{budget / 1e6:g}M" if budget >= 1e6 else f"€{budget / 1e3:g}K"


def eur(v):
    return f"€{v:,.0f}"


def clean(v):
    """JSON-friendly scalar: NaN -> None, numpy -> Python."""
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(float(v)) else float(v)
    return v


# --------------------------------------------------------------- consistency checks
# Every check is recorded (not just asserted), so all of them run and the dashboard
# can list them. PASS = holds. FAIL = two files disagree, the numbers on screen may be
# wrong. WARN = allowed, but worth discussing. INFO = for the record.
CHECKS = []


def check(name, ok, detail="", level="FAIL"):
    status = "PASS" if bool(ok) else level
    # the detail explains a problem, so a passed check keeps none (avoids confusing text)
    CHECKS.append({"check": name, "status": status, "detail": "" if status == "PASS" else str(detail)})
    if status != "PASS":
        print(f"  [{status}] {name}: {detail}")
    return bool(ok)


def note(name, detail):
    CHECKS.append({"check": name, "status": "INFO", "detail": str(detail)})


USED = []   # input files whose numbers end up in the dashboard (fingerprinted)


def used(path):
    if path not in USED:
        USED.append(path)
    return path


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def binary_masks(tb, pos_of, n):
    """VITO's binary table (Raster_id, Species, one 0/1 column per treatment) ->
    (n, 8 treatments) array of species bitmasks, plus coverage and duplicates."""
    tb = tb[tb.Species.isin(SPECIES)]
    dup = int(tb.duplicated(["Raster_id", "Species"]).sum())
    tb = tb.drop_duplicates(["Raster_id", "Species"])
    p = pos_of.reindex(tb.Raster_id).to_numpy()
    ok = ~np.isnan(p)
    p = p[ok].astype(np.int64)
    bit = tb.Species.map({s: 1 << i for i, s in enumerate(SPECIES)}).to_numpy()[ok]
    masks = np.zeros((n, len(TREATMENTS)), np.uint8)
    for j, t in enumerate(TREATMENTS):
        v = (tb[t].to_numpy()[ok] > 0) * bit
        masks[:, j] = np.bincount(p, weights=v, minlength=n).astype(np.uint8)
    covered = np.bincount(p, minlength=n) == len(SPECIES)
    return masks, covered, dup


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
    base = pd.read_csv(used(budget_dir / "no_treatment_solution_continuous.csv"))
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

    n = len(cells)
    hs = base[SPECIES].to_numpy(dtype=float)
    check("Baseline: one row per cell, ids on the 200 m grid",
          cells.raster_id.is_unique and ((rid >= 0) & (rid < NCOLS * NROWS)).all(),
          f"{n:,} cells")
    check("Baseline: scores between 0 and 1",
          not np.isnan(hs).any() and hs.min() >= 0 and hs.max() <= 1,
          f"min {np.nanmin(hs):.3f}, max {np.nanmax(hs):.3f}, {int(np.isnan(hs).sum()):,} missing")
    check("Baseline: continuous file holds scores, not only 0/1", not np.isin(hs, [0, 1]).all())
    pos_of = pd.Series(np.arange(n), index=cells.raster_id.to_numpy())
    base_mask_arr = cells.base_mask.to_numpy()

    # --- SBP zone membership --------------------------------------------------
    print("SBP zones…")
    sheets = pd.read_excel(used(sbp_xlsx), sheet_name=None, engine="openpyxl")
    zone_cols = {"L_limosa": "zone_godwit", "S_turtur": "zone_turtledove",
                 "E_citrinella": "zone_arable"}
    for sheet, col in zone_cols.items():
        z = sheets[sheet][["Raster_id", "Zone"]].drop_duplicates("Raster_id")
        check(f"VITO zones ({sheet}): every zone cell is a known cell",
              z.Raster_id.isin(cells.raster_id).all(),
              f"{int((~z.Raster_id.isin(cells.raster_id)).sum()):,} unknown ids")
        cells = cells.merge(z.rename(columns={"Raster_id": "raster_id", "Zone": col}),
                            on="raster_id", how="left")
        cells[col] = cells[col].fillna(0).astype(np.int8)
    targets = {
        "godwit": sheets["L_limosa_targets"].to_dict("records"),
        "turtledove": sheets["S_turtur_targets"].to_dict("records"),
        "arable": sheets["E_citrinella_targets"].to_dict("records"),
    }
    rates = sheets["source_treatment"].iloc[:, :4].dropna().to_dict("records")
    td_ids = set(cells.raster_id[cells.zone_turtledove > 0])

    # --- VITO's binary table: suitability of every cell under every treatment ---
    bin_mask = None
    tb_path = budget_dir / "Treatments_bin.csv"
    if tb_path.exists():
        print("binary suitability table…")
        tb = pd.read_csv(used(tb_path))
        missing = [t for t in TREATMENTS if t not in tb.columns]
        if check("Treatments_bin: one column per treatment", not missing, ", ".join(missing)):
            bin_mask, covered, dup = binary_masks(tb, pos_of, n)
            check("Treatments_bin: all 8 species for every cell", covered.all(),
                  f"{int((~covered).sum()):,} cells incomplete")
            check("Treatments_bin: no duplicate cell × species rows", dup == 0, f"{dup:,} duplicates")
            same = bin_mask[:, 0] == base_mask_arr
            check("Treatments_bin 'no_treatment' = today's suitability (HS ≥ 0.66)", same.all(),
                  f"{int((~same).sum()):,} cells differ")
        del tb
    else:
        note("Treatments_bin.csv", "not found: suitability of treated cells cannot be verified")

    # --- VITO's habitat-suitability scores (for the boxplots) ----------------
    # The score of a cell under a plan is VITO's score for the treatment it gets.
    hs = None
    hs_files = {t: raw / HS_DIR / f"HS50_parameter_values_Updated_AllCells_{t}.csv"
                for t in TREATMENTS}
    if all(f.exists() for f in hs_files.values()):
        print("habitat-suitability scores…")
        hs = np.full((len(TREATMENTS), n, len(SPECIES)), np.nan, dtype=np.float32)
        bin_diff = 0
        for j, t in enumerate(TREATMENTS):
            h = pd.read_csv(used(hs_files[t]))
            rid_h = pd.to_numeric(h.Source_Location.astype(str).str.replace("Source", "", regex=False),
                                  errors="coerce")
            ph = pos_of.reindex(rid_h).to_numpy()
            ok = ~np.isnan(ph)
            vals = h.loc[ok, SPECIES].to_numpy(dtype=float)
            hs[j, ph[ok].astype(np.int64)] = vals
            if bin_mask is not None:   # same 0.66 cut as Treatments_bin? (float64, before rounding)
                m = ((vals >= 0.66).astype(np.uint16) @ BITS).astype(np.uint8)
                bin_diff += int((m != bin_mask[ph[ok].astype(np.int64), j]).sum())
        incomplete = int(np.isnan(hs).any(axis=(0, 2)).sum())
        check("VITO HS files: a score for every cell and treatment", incomplete == 0,
              f"{incomplete:,} cells incomplete")
        d = float(np.nanmax(np.abs(hs[0] - base[SPECIES].to_numpy(dtype=np.float32))))
        check("Baseline continuous file = VITO's HS (no treatment)", d < 1e-4,
              f"largest difference {d:.6f}", level="WARN")
        if bin_mask is not None:
            check("Treatments_bin = VITO's HS ≥ 0.66, for every treatment", bin_diff == 0,
                  f"{bin_diff:,} cell × treatment combinations differ, so the boxplots (scores) "
                  "and the pair counts (Treatments_bin) may not match", level="WARN")
    else:
        note("VITO HS files", "not found: the boxplots in the Species tab are not available")
    boxes = {}   # plan -> species -> before/after box statistics

    # --- Budget solutions (store only treated cells) --------------------------
    summary_rows, sol_parts = [], []
    tcode = {t: i for i, t in enumerate(TREATMENTS)}
    for budget, rel in find_budgets(budget_dir).items():
        lab = label(budget)
        print(f"budget {budget:,}…")
        path = budget_dir / rel
        df = pd.read_csv(used(path))

        # structure
        p = pos_of.reindex(df.Raster_id).to_numpy()
        known = ~np.isnan(p)
        check(f"{lab}: every cell exactly once",
              len(df) == n and df.Raster_id.is_unique and known.all(),
              f"{len(df):,} rows for {n:,} cells, {int((~known).sum()):,} unknown ids, "
              f"{int(df.Raster_id.duplicated().sum()):,} repeated")
        bad = sorted(set(df.treatment.astype(str)) - set(TREATMENTS))
        check(f"{lab}: treatment names valid", not bad, ", ".join(bad))
        tcf = df.treatment.map(tcode).to_numpy(dtype=float)
        okc = known & ~np.isnan(tcf)
        code_arr = np.zeros(n, np.int64)          # treatment of every cell in this plan
        code_arr[p[okc].astype(np.int64)] = tcf[okc].astype(np.int64)
        if hs is not None and budget > 0:
            boxes[budget] = hs_boxes(hs, code_arr)
        vals = pd.unique(df[SPECIES].to_numpy().ravel())
        check(f"{lab}: species columns are 0/1", set(vals.tolist()) <= {0, 1},
              f"values found: {sorted(vals.tolist())[:6]}")

        # money
        df["mask"] = species_mask(df)
        untreated = (df.treatment == "no_treatment").to_numpy()
        check(f"{lab}: untreated cells cost nothing", (df.cost[untreated] == 0).all(),
              f"{int((df.cost[untreated] != 0).sum()):,} untreated cells with a cost")
        check(f"{lab}: no negative costs", (df.cost >= 0).all())
        spent = float(df.cost.sum())
        if budget > 0:
            check(f"{lab}: spending within the budget", spent <= budget + 1,
                  f"spent {eur(spent)} of {eur(budget)}")

        # suitability
        u = untreated & known
        keep = df["mask"].to_numpy()[u] == base_mask_arr[p[u].astype(np.int64)]
        check(f"{lab}: untreated cells keep today's suitability", keep.all(),
              f"{int((~keep).sum()):,} cells differ")
        if bin_mask is not None:
            tc = df.treatment.map(tcode).to_numpy(dtype=float)
            v = known & ~np.isnan(tc)
            exp = bin_mask[p[v].astype(np.int64), tc[v].astype(np.int64)]
            same = exp == df["mask"].to_numpy()[v]
            check(f"{lab}: suitability = Treatments_bin for the chosen treatment", same.all(),
                  f"{int((~same).sum()):,} cells differ")
        det = deterioration(hs, code_arr) if (hs is not None and budget > 0) else None
        if det is not None:
            n_over = sum(det["over5_lost"].values()) + sum(det["over5_kept"].values())
            check(f"{lab}: 5% deterioration rule respected (relative, confirmed by VITO)",
                  n_over == 0, f"{n_over:,} cell × species pairs drop more than 5%")
        if budget > 0:
            cont = sorted(path.parent.glob("*continuous*.csv"))
            if cont:   # not used by the dashboard; only a quick look at the first rows
                c = pd.read_csv(cont[0], nrows=5000)
                cv = c[[s for s in SPECIES if s in c.columns]].to_numpy()
                scores = check(f"{lab}: continuous file holds scores, not only 0/1",
                               not np.isin(cv, [0, 1]).all(),
                               f"{cont[0].name} has only 0/1 in its first {len(c):,} rows: "
                               "the binary solution was probably written by mistake", level="WARN")
                if scores and hs is not None and "Raster_id" in c.columns:
                    pc = pos_of.reindex(c.Raster_id).to_numpy()
                    okp = ~np.isnan(pc)
                    pcs = pc[okp].astype(np.int64)
                    ks = [SPECIES.index(sp) for sp in SPECIES if sp in c.columns]
                    dd = float(np.nanmax(np.abs(hs[code_arr[pcs], pcs][:, ks] - cv[okp])))
                    check(f"{lab}: continuous file = VITO's HS for the chosen treatment", dd < 1e-4,
                          f"largest difference {dd:.4f} in the first {int(okp.sum()):,} rows",
                          level="WARN")

        tr = df[~untreated & known & df.treatment.isin(TREATMENTS).to_numpy()]  # bad rows: FAIL above
        sol_parts.append(pd.DataFrame({
            "budget": np.int64(budget),
            "raster_id": tr.Raster_id.astype(np.int32),
            "treatment": tr.treatment.map(tcode).astype(np.int8),
            "cost": tr.cost.astype(np.float32),
            "mask": tr["mask"].astype(np.uint8),
        }))
        in_td = df.Raster_id.isin(td_ids)
        pairs = int(df[SPECIES].to_numpy().sum())
        n_hr = int(((df.treatment == "hedge_removal") & in_td).sum())   # shown in the SBP tab

        summary_rows.append({
            "budget": budget,
            "label": lab,
            "spent": spent,
            "pairs": pairs,
            "cells_treated": int((~untreated).sum()),
            "per_species": {sp: int(df[sp].sum()) for sp in SPECIES},
            "per_treatment": {t: int((df.treatment == t).sum()) for t in TREATMENTS},
            "hedge_removal_in_turtledove_zone": n_hr,
            "deterioration": det,
        })

    runs = sorted(summary_rows, key=lambda r: r["budget"])
    drops = [f"{label(b['budget'])} ({b['pairs']:,}) < {label(a['budget'])} ({a['pairs']:,})"
             for a, b in zip(runs, runs[1:]) if b["pairs"] < a["pairs"]]
    check("Budget runs: more money never gives fewer pairs", not drops,
          "; ".join(drops) + " — a run is not optimal or files are mixed up", level="WARN")

    # --- SBP scenario (Sulaiman's relaxed min-cost solution) --------------------
    # Stored like a budget run, under the sentinel budget -1.
    sbp_dir = next((raw / "Optimization results" / "Sulaiman").glob("SBP Optimization files*"),
                   None)
    same_money = None
    if sbp_dir is not None and bin_mask is None:
        note("SBP scenario", "skipped: Treatments_bin.csv is needed to score the SBP plan")
    elif sbp_dir is not None:
        print("SBP scenario…")
        sol = pd.read_csv(used(sbp_dir / "sbp_relaxed_solution.csv"))
        sbp_cells = set(cells.raster_id[(cells.zone_godwit > 0) | (cells.zone_turtledove > 0)
                                        | (cells.zone_arable > 0)])
        sol_ids = set(sol.Raster_id)
        check("SBP: plan covers exactly VITO's zone cells", sol_ids == sbp_cells,
              f"{len(sol_ids - sbp_cells):,} extra, {len(sbp_cells - sol_ids):,} missing")
        check("SBP: every cell once", sol.Raster_id.is_unique,
              f"{int(sol.Raster_id.duplicated().sum()):,} repeated")
        bad = sorted(set(sol.Treatment.astype(str)) - set(TREATMENTS))
        check("SBP: treatment names valid", not bad, ", ".join(bad))
        check("SBP: untreated cells cost nothing",
              (sol.Subsidy_Cost[sol.Treatment == "no_treatment"] == 0).all())
        sol = sol[sol.Raster_id.isin(cells.raster_id) & sol.Treatment.isin(TREATMENTS)]
        sol = sol.drop_duplicates("Raster_id").set_index("Raster_id")

        # Suitability of the chosen treatment, for all 8 species, from the same
        # binary table the budget runs were built from.
        pos = pos_of.loc[sol.index].to_numpy()
        sol["mask"] = bin_mask[pos, sol.Treatment.map(tcode).to_numpy()]
        if hs is not None:
            code_sbp = np.zeros(n, np.int64)
            code_sbp[pos] = sol.Treatment.map(tcode).to_numpy()
            boxes[-1] = hs_boxes(hs, code_sbp)
        wide = pd.DataFrame(unpack(sol["mask"]).astype(int), index=sol.index, columns=SPECIES)
        # Check against Sulaiman's own per-species outcome (4 SBP species).
        comp = pd.read_csv(used(sbp_dir / "sbp_suitability_comparison.csv"))
        piv = comp.pivot(index="Raster_id", columns="Species", values="Optimized_Suitable")
        cols = [c for c in piv.columns if c in SPECIES]
        common = piv.index.intersection(wide.index)
        mismatch = int((wide.loc[common, cols].to_numpy()
                        != piv.loc[common, cols].astype(int).to_numpy()).sum())
        check("SBP: suitability = Sulaiman's own result", mismatch == 0 and len(common) == len(piv),
              f"{mismatch:,} values differ, {len(piv) - len(common):,} cells not in the plan")
        cost = sol.Subsidy_Cost  # admin fee excluded (VITO: modelling penalty only)
        note("SBP: subsidy cost", f"{eur(cost.sum())} (admin fees of "
             f"{eur(sol.Total_Cost.sum() - cost.sum())} not counted, as agreed with VITO)")

        target_results = pd.read_csv(used(sbp_dir / "sbp_relaxed_target_results.csv"))
        if {"Target_Met", "Shortage_Cells"} <= set(target_results.columns):
            met = target_results.Target_Met.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
            check("SBP: Target_Met agrees with Shortage_Cells",
                  (met == (target_results.Shortage_Cells <= 0)).all())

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
        full = base_mask_arr.copy()
        full[pos] = sol["mask"].to_numpy()
        bits = unpack(full)

        # Zone targets: recount today / required / achieved from the cells, the way the
        # dashboard's SBP tab does, and compare with Sulaiman's own files.
        tg_path = sbp_dir / "sbp_targets.csv"
        need = {"Zone", "Species_or_Group", "Target_Type", "Target_Value", "Number_of_Cells",
                "Baseline_Suitable_Cells", "Required_Suitable_Cells"}
        if tg_path.exists() and need <= set(pd.read_csv(tg_path, nrows=0).columns):
            tg = pd.read_csv(used(tg_path))
            today, k = unpack(base_mask_arr), {s: i for i, s in enumerate(SPECIES)}
            godwit_mult = {int(t["Zone"]): float(t["area_increase"]) for t in targets["godwit"]}
            app_mult = {23: 1.5, 22: 0.085}   # constants in app.py's SBP tab
            diffs, mult_diffs = [], []
            for r in tg.to_dict("records"):
                z, grp = int(r["Zone"]), r["Species_or_Group"]
                if grp == "Limosa_limosa":
                    inz, sp = cells.zone_godwit.to_numpy() == z, [k["Limosa_limosa"]]
                    ours = godwit_mult.get(z)
                elif grp == "Streptopelia_turtur":
                    inz, sp = cells.zone_turtledove.to_numpy() > 0, [k["Streptopelia_turtur"]]
                    ours = app_mult[23]
                else:
                    inz, sp = cells.zone_arable.to_numpy() > 0, [k["Alauda_arvensis"], k["Emberiza_citrinella"]]
                    ours = app_mult[22]
                size = int(inz.sum())
                base_n = int(today[inz][:, sp].all(axis=1).sum())
                ach = int(bits[inz][:, sp].all(axis=1).sum())
                req = int(np.ceil(r["Target_Value"] * (size if r["Target_Type"] == "joint_proportion"
                                                       else base_n) - 1e-9))
                got = target_results[(target_results.get("Zone") == z)]
                got_ach = int(got.Achieved_Suitable_Cells.iloc[0]) if (
                    len(got) and "Achieved_Suitable_Cells" in got) else ach
                for what, a, b in (("cells", size, r["Number_of_Cells"]),
                                   ("today", base_n, r["Baseline_Suitable_Cells"]),
                                   ("required", req, r["Required_Suitable_Cells"]),
                                   ("achieved", ach, got_ach)):
                    if a != int(b):
                        diffs.append(f"zone {z} {what}: dashboard {a:,} vs Sulaiman {int(b):,}")
                if ours is None or abs(ours - float(r["Target_Value"])) > 1e-9:
                    mult_diffs.append(f"zone {z}: dashboard {ours} vs Sulaiman {r['Target_Value']}")
            check("SBP zone targets: today / required / achieved recounted = Sulaiman's files",
                  not diffs, "; ".join(diffs[:6]) + (" …" if len(diffs) > 6 else ""))
            check("SBP zone targets: multipliers used by the dashboard = Sulaiman's",
                  not mult_diffs, "; ".join(mult_diffs))
        else:
            note("SBP zone targets", "sbp_targets.csv not found or in another format: not compared")

        # Deterioration: VITO confirmed the budget scenario's rule (max 5% relative drop for
        # cells suitable today; falling below 0.66 is allowed within that). VITO's SBP
        # settings leave max_deterioration empty, so for SBP this is a WARN to discuss.
        det_sbp = None
        if hs is not None:
            det_sbp = deterioration(hs, code_sbp)
            o_lost, o_kept, w_lost = (sum(det_sbp[k].values())
                                      for k in ("over5_lost", "over5_kept", "within5_lost"))
            per_sp = {s: det_sbp["over5_lost"][s] + det_sbp["over5_kept"][s] for s in SPECIES}
            check("SBP: 5% deterioration rule respected (budget scenario's rule; "
                  "SBP settings set no limit)", o_lost + o_kept == 0,
                  f"{o_lost + o_kept:,} cell × species pairs drop more than 5% "
                  f"({o_lost:,} fall below 0.66, {o_kept:,} stay suitable): "
                  + ", ".join(f"{COMMON[s]} {k:,}" for s, k in per_sp.items() if k)
                  + f". Another {w_lost:,} fall below 0.66 within the 5% rule (allowed).",
                  level="WARN")
        else:
            lost = (unpack(base_mask_arr[pos]) & ~unpack(sol["mask"])).sum(axis=0)
            check("SBP: no cell loses suitability for any species", lost.sum() == 0,
                  "VITO HS files not found, so the 5% rule can't be checked: "
                  + ", ".join(f"{COMMON[s]} {k:,}" for s, k in zip(SPECIES, lost) if k),
                  level="WARN")
        in_td = sol.index.isin(td_ids)
        n_hr = int(((sol.Treatment == "hedge_removal") & in_td).sum())   # shown in the SBP tab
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
            "hedge_removal_in_turtledove_zone": n_hr,
            "deterioration": det_sbp,
            "target_results": target_results.to_dict("records"),
        })
        # Same money: the budget run whose budget equals the SBP plan's cost (within 0.5%)
        near = [r for r in summary_rows if r["budget"] > 0 and
                abs(r["budget"] - cost.sum()) <= max(1.0, SAME_MONEY_TOLERANCE * cost.sum())]
        if near:
            pick = min(near, key=lambda r: abs(r["budget"] - cost.sum()))
            pick["same_money_as_sbp"] = True
            same_money = pick["budget"]
    else:
        print("SBP results not found - skipping the SBP scenario")

    # --- fingerprints and output ---------------------------------------------
    print("fingerprints…")
    files = [{"file": str(f.relative_to(raw)) if f.is_relative_to(raw) else str(f),
              "size_mb": round(f.stat().st_size / 1e6, 2), "md5": md5(f)} for f in USED]

    pd.concat(sol_parts).to_parquet(OUT / "solutions.parquet", index=False)
    cells.to_parquet(OUT / "cells.parquet", index=False)
    (OUT / "summary.json").write_text(json.dumps({
        "species": SPECIES, "common_names": COMMON, "treatments": TREATMENTS,
        "budgets": summary_rows, "sbp_targets": targets, "rates": rates,
        "same_money_budget": same_money,
        "n_cells": int(len(cells)),
        "prepared_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "raw_folder": raw.name,
        "checks": CHECKS, "files": files,
        "hs_boxes": {str(k): v for k, v in boxes.items()},
    }, indent=1, default=clean))
    for f in OUT.iterdir():
        print(f"  {f.name}: {f.stat().st_size / 1e6:.1f} MB")

    status = pd.Series([c["status"] for c in CHECKS]).value_counts()
    print(f"\n{len(CHECKS)} checks: {status.get('PASS', 0)} pass, {status.get('FAIL', 0)} fail, "
          f"{status.get('WARN', 0)} warn, {status.get('INFO', 0)} info")
    if status.get("FAIL", 0):
        print("Some result files disagree (FAIL above). The dashboard shows a red banner "
              "until they are fixed: fix the files, not the dashboard.")
        sys.exit(1)


if __name__ == "__main__":
    main()
