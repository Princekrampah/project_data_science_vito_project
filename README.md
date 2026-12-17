# BirdWatch optimiser: private dashboard With Authentication System

Streamlit app with a deck.gl (JavaScript) map showing the BirdWatch optimisation
results for Flanders: the **budget scenario** (Arnoud's 7 MILP runs) and the
**SBP scenario** (Sulaiman's minimum-cost plan).
Team BirdWatch (UHasselt) × Ecolibrium; data © VITO / BirdWatch consortium.

> **Private data. Only code goes to GitHub.** The VITO data and everything
> generated from it (`data/`) must never be committed. Before pushing, check
> with `git status` that no data files are listed.

## 1. Get the data (not in this repo)

Download the project data folder from the team Drive and either:

- put it at the repo root as **`opti_data/`** (already git-ignored), so the layout is

  ```
  Ecolibrium-VITO-Project/
  ├─ birdwatch-dashboard/      ← this folder
  └─ opti_data/                ← the data from the Drive
     ├─ Optimization results/
     │  ├─ Arnoud/Budget/…                    (budget MILP runs)
     │  └─ Sulaiman/SBP Optimization files/   (SBP results; optional)
     └─ Information Bird Watch use case (VITO)/data/…   (VITO settings and habitat-suitability files)
  ```

- or keep it anywhere and point `prep.py` to it with `--raw /path/to/folder`
  or the `BIRDWATCH_RAW` environment variable.

If the folder is missing or incomplete, `prep.py` stops and lists what it
expected.

## 2. Install and run

Requires Python 3.11 or newer. Run these from inside `birdwatch-dashboard/`.

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                # then set your own login in .env
python prep.py                      # raw CSVs -> small files in data/, plus the data checks
streamlit run app.py                # opens http://localhost:8501
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python prep.py
streamlit run app.py
```

With the data elsewhere: `python prep.py --raw "D:\BirdWatch\opti_data"`.
Re-run `prep.py` whenever the results in the data folder change.

Stop the app with **Ctrl + C** in the terminal.

On Windows use `copy .env.example .env` for the login step.

### Login

The app asks for a username and password before showing anything. They are
read from `.env` (git-ignored, never commit it):

```
DASHBOARD_USERNAME=admin
DASHBOARD_PASSWORD=change-me
```

If either is missing, the app refuses to start. Restart the app after changing them.

## How cells get coordinates

`Raster_id` is the `Id` (= FID) of VITO's `fishnet_Parcels_Flanders_points.shp`.
That's a 200 m grid, 1157 columns × 467 rows, in EPSG:3035, numbered row by
row from the south-west corner:

```
x = 3799900 + 200 · (Raster_id mod 1157)
y = 3074700 + 200 · floor(Raster_id / 1157)
```

This was checked against the shapefile: all 275,918 cells match, and the
parcel counts are identical.

## What's in the demo

A **Scenario** switch at the top chooses between:

- **Budget scenario:** 7 MILP runs (€100K–€100M) maximising suitable cell × bird
  pairs for 8 birds across Flanders.
- **SBP scenario:** reach every SBP zone target at minimum cost (relaxed model,
  €6,698,819.48 in subsidies, 3,777 treated cells). `prep.py` checks that its
  cells match VITO's zones and that the suitability values match Sulaiman's
  file exactly.

**Same money as SBP.** `prep.py` reads every budget folder in `Arnoud/Budget/`
(`100K/`, `1M/`, …), so a new run shows up without code changes. The run with the
SBP plan's cost (`6698820/`, made with the Python optimiser: `python run.py --budget SBP`)
is marked when its budget is within 0.5% of the SBP subsidy cost. It shows on the
Budget slider as "€6.7M · same money as SBP", as a dashed line from the SBP ◆ in
*Budget vs. habitat*, and side by side with the SBP plan at the top of the
*SBP targets & checks* tab.

| Tab | Shows |
|---|---|
| Map | Where measures go (true 200 m size over the untreated farmland) · habitat gained or lost per species · today's suitability; the Bird species and Area filters live here |
| Budget vs. habitat | The 7 budget runs, the return per extra €1M, and the SBP plan as a ◆ at its cost |
| Species | Suitable cells today vs. with the selected plan, for each of the 8 birds · boxplots of the habitat-suitability scores in the cells that get a measure (today vs. with the plan) |
| Measures | Cells and € per measure, subsidy rates |
| SBP targets & checks | Required vs. achieved per zone: the SBP plan next to a budget plan (chosen with the Budget slider, or in the SBP scenario with the slider in this tab), plus rule checks (hedge removal in turtle-dove zones; habitat lost) |
| Data & checks | Every consistency check `prep.py` ran (PASS / FAIL / WARN / INFO), results per plan, and the fingerprint of every input file |

## Data & checks

`prep.py` checks the result files while it reads them, and the dashboard lists the
outcome in the **Data & checks** tab. If any check FAILS, every page shows a red
banner and `prep.py` exits with code 1 (the data files are still written).

| Status | Meaning |
|---|---|
| FAIL | Two files disagree, so a number on screen may be wrong. Fix the files, not the dashboard. |
| WARN | Allowed, but worth discussing (e.g. a continuous result file that holds only 0/1). |
| INFO | For the record (e.g. the SBP subsidy cost without admin fees). |

What is checked, per budget run: every cell appears exactly once; treatment names are
valid; species columns are 0/1; untreated cells cost nothing; no negative costs; spending
stays within the budget; untreated cells keep today's suitability; the suitability of every
cell equals `Treatments_bin.csv` for the treatment it got; the matching `*continuous*.csv`
holds scores and not 0/1 and equals VITO's score for the treatment each cell got; more money
never gives fewer pairs. For the baseline and VITO's
tables: ids on the 200 m grid, scores between 0 and 1, `Treatments_bin` complete and equal
to today's suitability for `no_treatment`, zone cells known; VITO's HS files complete, the
baseline continuous file equal to them, and `Treatments_bin` equal to HS ≥ 0.66 for every treatment
(so the boxplots and the pair counts agree). For the SBP plan: it covers
exactly VITO's zone cells, matches Sulaiman's own suitability file, `Target_Met` agrees
with `Shortage_Cells`, and the zone targets the SBP tab shows (today / required / achieved,
and the multipliers it uses) recount to the same numbers as `sbp_targets.csv` and
`sbp_relaxed_target_results.csv`.

**Fingerprints.** The tab shows an MD5 fingerprint of every input file. If two of us see
different numbers, compare these first: a different fingerprint means a different file.

## Possible issues (double check)

- Fixed (15 Nov): `25M/` and `100M/budget_solution_continuous_*.csv` used to
  contain 0/1 values instead of scores (cause:
  `demo_optimization/results_Budget_optimization.R` wrote `budget_solution`
  into them). Arnoud re-exported them; all 7 budgets now pass the
  continuous-file checks in `prep.py`, which still flags this as a WARN if it
  happens again. If you see that WARN, download the 25M and 100M files from the
  Drive again. The dashboard uses the binary files for its numbers.
- The SBP plan removes hedges in 136 cells inside the turtle-dove zone (D5.2 says
  that isn't allowed). After the last meeting with Axel-Jan the team agreed to
  drop this as a check in `prep.py`; the SBP tab still shows the count.
- Deterioration rule (confirmed by VITO): a cell suitable today may lose at most
  5% of its score, **relative** (0.80 may drop to 0.76), and may fall below 0.66
  within that. The budget plans respect it (checked in `prep.py`). The SBP plan
  breaks it in 519 cell × species pairs, mostly tree sparrow (381 fall below
  0.66, 138 stay suitable but drop more than 5%), plus 42 drops below 0.66 that
  are allowed. VITO's SBP settings set no deterioration limit, so whether the
  rule applies to SBP is still to confirm.
- Godwit zones 6 and 9 can't reach their targets with this data and one measure
  per cell, but VITO reports reaching all SBP targets for about €10M. How is
  still to be clarified with VITO.
- On the map, the farmland background is drawn as one circle per 1 km block,
  which shows as overlapping circles when zoomed in.
- `.streamlit/config.toml` makes the app listen on `localhost` only. A hosted
  deployment may need its own settings.
