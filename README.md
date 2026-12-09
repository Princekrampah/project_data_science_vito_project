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
     └─ Information Bird Watch use case (VITO)/data/…   (VITO settings files)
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
python prep.py                      # ~10 s: raw CSVs -> small files in data/
cp .env.example .env                # then set your own login in .env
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

On Windows use `copy .env.example .env` for the login step.

### Login

The app asks for a username and password before showing anything. They are
read from `.env` (git-ignored, never commit it):

```
DASHBOARD_USERNAME=admin
DASHBOARD_PASSWORD=change-me
```

If either is missing, the app refuses to start. Restart the app after changing them.

With the data elsewhere: `python prep.py --raw "D:\BirdWatch\opti_data"`.
Re-run `prep.py` whenever the results in the data folder change.

Stop the app with **Ctrl + C** in the terminal.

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

| Tab | Shows |
|---|---|
| Map | Where measures go (true 200 m size over the untreated farmland) · habitat gained per species · today's suitability |
| Budget vs. habitat | The 7 budget runs, the return per extra €1M, and the SBP plan as a ◆ at its cost |
| Species | Suitable cells today vs. with the selected plan, for each of the 8 birds |
| Measures | Cells and € per measure, subsidy rates |
| SBP targets & checks | Required vs. achieved per zone: the SBP plan next to the budget plan chosen with the Budget slider, plus rule checks (hedge removal in turtle-dove zones; habitat lost) |

## Possible issues (double check)

- `25M/` and `100M/budget_solution_continuous_*.csv` contain 0/1 values instead
  of scores. Cause: `demo_optimization/results_Budget_optimization.R` writes
  `budget_solution` instead of `budget_solution_continuous` into those files.
  The dashboard only uses the binary files.
- The SBP plan removes hedges in 136 cells inside the turtle-dove zone (D5.2 says
  that isn't allowed), and tree sparrow loses 219 suitable cells (the SBP model
  has no deterioration rule).
- On the map, the farmland background is drawn as one circle per 1 km block,
  which shows as overlapping circles when zoomed in.
- `.streamlit/config.toml` makes the app listen on `localhost` only. A hosted
  deployment may need its own settings.
