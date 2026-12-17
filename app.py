"""BirdWatch habitat optimiser, private demo dashboard.

Run locally only:   .venv/bin/streamlit run app.py
Data: VITO / BirdWatch consortium. Not for publication without permission.
"""

import hmac
import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from dotenv import load_dotenv

DATA = Path(__file__).resolve().parent / "data"
N_COLS = 1157  # fishnet columns (see prep.py)

# Colour roles (reference palette, light mode). Treatment map uses only the
# first three categorical slots, which pass the all-pairs CVD check; everything
# else folds into a neutral "Other".
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
NEUTRAL, CONTEXT = "#8a8985", "#d9d7d0"
# Map only: "Other measures" in dark charcoal, differs from the blue/orange/aqua
# treatment colours by lightness, so it stays distinct for colour-blind viewers too.
OTHER = "#3b3a36"
# Map only: farmland with no treatment, drawn as the 1 km background in the measures
# view. A light warm sand that stands out from the grey basemap but stays behind the dots.
FARMLAND = "#d9c58f"
GAIN, LOSS = "#2a78d6", "#e34948"  # diverging pair: blue <-> red
TREAT_COLOR = {"Fauna_grassland_3": BLUE, "hedge_removal": ORANGE, "Fauna_edge": AQUA}
TREAT_LABEL = {
    "no_treatment": "No treatment", "Fauna_grassland_3": "Fauna grassland",
    "hedge_removal": "Hedge removal", "Fauna_edge": "Fauna edge",
    "Fauna_food_crop_crop_rotation": "Food crop rotation",
    "Fauna_arable_land": "Fauna arable land", "Hedge": "Hedge planting",
    "Farm_pond": "Farm pond",
}

st.set_page_config(page_title="BirdWatch optimiser", page_icon="🐦", layout="wide")


# --------------------------------------------------------------------------- auth
# Credentials come from .env next to app.py (DASHBOARD_USERNAME / DASHBOARD_PASSWORD).
load_dotenv(Path(__file__).resolve().parent / ".env")


def require_login():
    user = os.getenv("DASHBOARD_USERNAME", "")
    pw = os.getenv("DASHBOARD_PASSWORD", "")
    if not user or not pw:
        st.error("Login is not configured: set DASHBOARD_USERNAME and DASHBOARD_PASSWORD in .env.")
        st.stop()
    if st.session_state.get("authenticated"):
        return user
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        st.title("🐦 BirdWatch optimiser")
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            ok = st.form_submit_button("Log in", use_container_width=True)
        if ok:
            # compare both fields with constant-time checks (no short-circuit)
            good_u = hmac.compare_digest(u.encode(), user.encode())
            good_p = hmac.compare_digest(p.encode(), pw.encode())
            if good_u & good_p:
                st.session_state.authenticated = True
                st.rerun()
            st.error("Incorrect username or password.")
    st.stop()


CURRENT_USER = require_login()


# --------------------------------------------------------------------------- data
@st.cache_data
def load():
    cells = pd.read_parquet(DATA / "cells.parquet")
    sols = pd.read_parquet(DATA / "solutions.parquet")
    meta = json.loads((DATA / "summary.json").read_text())
    return cells, sols, meta


@st.cache_data
def state_for(budget: int):
    """Per-cell treatment code and species bitmask under the chosen budget."""
    cells, sols, _ = load()
    s = sols[sols.budget == budget].set_index("raster_id")
    df = cells[["raster_id", "lon", "lat", "base_mask",
                "zone_godwit", "zone_turtledove", "zone_arable"]].copy()
    df["treatment"] = df.raster_id.map(s.treatment).fillna(0).astype(np.int8)
    df["mask"] = df.raster_id.map(s["mask"]).fillna(df.base_mask).astype(np.uint8)
    df["cost"] = df.raster_id.map(s.cost).fillna(0.0)
    return df


@st.cache_data
def context_grid():
    """Flanders silhouette: agricultural cells aggregated to a 1 km grid."""
    cells, _, _ = load()
    key = (cells.raster_id // N_COLS // 5) * 10_000 + (cells.raster_id % N_COLS) // 5
    return cells.groupby(key)[["lon", "lat"]].mean().reset_index(drop=True)


@st.cache_data
def hs_grid(species: str):
    cells, _, _ = load()
    key = (cells.raster_id // N_COLS // 5) * 10_000 + (cells.raster_id % N_COLS) // 5
    g = cells.groupby(key).agg(lon=("lon", "mean"), lat=("lat", "mean"),
                               hs=(f"hs_{species}", "mean"))
    return g.reset_index(drop=True)


def hex_rgb(h, a=255):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [a]


def euro(v):
    return f"€{v/1e6:,.1f}M" if v >= 1e6 else f"€{v/1e3:,.0f}K"


def plan_name(b):
    """Budget as shown on the sliders: the SBP-cost budget says so."""
    return f"{euro(b)} · same money as SBP" if b == SAME else euro(b)


cells, sols, meta = load()
SPECIES, COMMON, TREATMENTS = meta["species"], meta["common_names"], meta["treatments"]
SUMMARY = {b["budget"]: b for b in meta["budgets"]}
BASE = SUMMARY[0]
BUDGET_OPTS = [b for b in SUMMARY if b > 0]
HAS_SBP = -1 in SUMMARY  # SBP min-cost plan, stored under budget key -1 by prep.py
# The budget run with the same money as the SBP plan (prep.py marks it; None if there is none).
SAME = meta.get("same_money_budget") if HAS_SBP else None
# Budgets above this are not realistic for Flanders; shown only to see the trend.
REALISTIC_UP_TO = 25_000_000
NOT_REALISTIC = ("Budgets above €25M are not realistic for Flanders. They are shown only to "
                 "see the trend: more money keeps adding habitat, but less and less per euro.")
CHECKS = pd.DataFrame(meta.get("checks", []), columns=["check", "status", "detail"])
N_FAIL = int((CHECKS.status == "FAIL").sum())
N_WARN = int((CHECKS.status == "WARN").sum())
SHORT = {s: n.replace("European ", "").replace("Eurasian ", "").replace("Common ", "")
         .replace("Northern ", "").capitalize() for s, n in COMMON.items()}

# ------------------------------------------------------------------------ header
title_col, user_col = st.columns([5, 1], vertical_alignment="center")
title_col.markdown("#### BirdWatch · Farmland bird habitat optimiser : Flanders")
with user_col:
    with st.popover(f"👤 {CURRENT_USER}", use_container_width=True):
        st.caption(f"Signed in as **{CURRENT_USER}**")
        if st.button("Log out", use_container_width=True):
            st.session_state.authenticated = False
            st.rerun()
st.markdown(
    "<span style='color:#52514e'>Which farmland measures should go where to improve "
    "habitat for farmland birds, and what does it cost? "
    "200 m × 200 m cells, suitable when habitat-suitability ≥ 0.66.</span>",
    unsafe_allow_html=True,
)
st.caption("🔒 Private demo · data: VITO / BirdWatch consortium · "
           "MILP results, team BirdWatch – UHasselt × Ecolibrium")
if N_FAIL:
    st.error(f"**{N_FAIL} data check{'s' if N_FAIL > 1 else ''} failed:** some result files "
             "disagree with each other, so numbers below may be wrong. "
             "See the **Data & checks** tab.", icon="🚨")

SCEN_BUDGET = "Budget scenario: most habitat for a fixed budget (all Flanders, 8 birds)"
SCEN_SBP = "SBP scenario: reach every zone target at minimum cost (SBP zones, 4 birds)"
scenario = st.radio("Scenario", [SCEN_BUDGET, SCEN_SBP] if HAS_SBP else [SCEN_BUDGET],
                    horizontal=True)
is_sbp = scenario == SCEN_SBP

# Each control sits where it has an effect: the Budget slider at the top only in the budget
# scenario (in the SBP scenario a comparison slider appears in the SBP tab instead), and Bird
# species / Area inside the Map tab, the only tab they change. Both budget sliders share one
# remembered value, so switching scenario keeps the chosen budget.
if st.session_state.get("budget_sel") not in BUDGET_OPTS:   # first visit, or other budgets
    st.session_state.budget_sel = (10_000_000 if 10_000_000 in BUDGET_OPTS
                                   else BUDGET_OPTS[len(BUDGET_OPTS) // 2])


def budget_slider(where, label, key, help=None):
    """Budget picker that keeps its value when it is hidden and shown again."""
    if SAME and help is None:
        help = (f"{euro(SAME)} · same money as SBP: this budget run got exactly what the SBP "
                f"plan costs (€{SUMMARY[-1]['spent']:,.0f} in subsidies), so the two plans can be "
                "compared at the same cost (SBP tab).")
    return where.select_slider(
        label, options=BUDGET_OPTS, value=st.session_state.budget_sel, format_func=plan_name,
        key=key, help=help,
        on_change=lambda: st.session_state.update(budget_sel=st.session_state[key]))


if is_sbp:
    budget = st.session_state.budget_sel    # only for the comparison in the SBP tab
else:
    f1, _ = st.columns([2.2, 2.8])
    budget = budget_slider(f1, "Budget", "budget_top")
    if budget > REALISTIC_UP_TO:
        f1.caption("⚠️ " + NOT_REALISTIC)

plan = -1 if is_sbp else budget            # key into SUMMARY / solutions
PLAN = "the SBP plan" if is_sbp else f"the {euro(budget)} plan"
cur = SUMMARY[plan]
gain = cur["pairs"] - BASE["pairs"]
best = max(SPECIES, key=lambda s: cur["per_species"][s] / max(BASE["per_species"][s], 1))

k1, k2, k3, k4 = st.columns(4)
if is_sbp:
    k1.metric("Cost of the SBP plan", euro(cur["spent"]),
              f"subsidies only · +{euro(cur['spent_incl_admin'] - cur['spent'])} admin fees "
              "not counted", delta_color="off", delta_arrow="off")
else:
    k1.metric("Budget spent", euro(cur["spent"]), f"of {euro(budget)} available",
              delta_color="off", delta_arrow="off")
k2.metric("Suitable cell × bird pairs", f"{cur['pairs']:,}",
          f"+{gain:,} (+{gain / BASE['pairs']:.0%}) vs. today")
k3.metric("Cells receiving a measure", f"{cur['cells_treated']:,}",
          f"{cur['cells_treated'] / meta['n_cells']:.1%} of farmland cells",
          delta_color="off", delta_arrow="off")
k4.metric("Biggest relative winner", SHORT[best],
          f"+{cur['per_species'][best] / BASE['per_species'][best] - 1:.0%} suitable cells",
          help=COMMON[best] + " (" + best.replace("_", " ") + ")")

if is_sbp:
    st.caption("The SBP plan only treats cells inside the SBP focus zones. The numbers above "
               "and the species totals count all of Flanders (cells outside the zones keep "
               "today's suitability), so they compare directly with the budget runs.")

# Number axes: Streamlit's chart theme forces SI/exponent labels, so format explicitly.
THOUSANDS = "format(datum.value, ',')"

tab_map, tab_curve, tab_sp, tab_tr, tab_sbp, tab_data = st.tabs(
    ["🗺️ Map", "📈 Budget vs. habitat", "🐦 Species", "🌾 Measures", "🎯 SBP targets & checks",
     "🧾 Data & checks"])

# ---------------------------------------------------------------------------- map
with tab_map:
    v1, v2, v3 = st.columns([2.6, 1.2, 1.2])
    view_mode = v1.radio(
        "Show", ["Where the measures go", "Habitat gained or lost", "Habitat suitability today"],
        horizontal=True)
    # The measures view covers all birds, so it shows "All birds" instead of one species;
    # the chosen bird is remembered for when a habitat view is opened again.
    if "species_sel" not in st.session_state:
        st.session_state.species_sel = SPECIES[5]
    if view_mode.startswith("Where"):
        v2.selectbox("Bird species", ["All birds"], disabled=True, key="species_all",
                     help="This view shows the measures for all birds. Pick one bird in the "
                          "two habitat views.")
        species = st.session_state.species_sel
    else:
        species = v2.selectbox(
            "Bird species", SPECIES, index=SPECIES.index(st.session_state.species_sel),
            format_func=lambda s: COMMON[s], key="species_pick",
            on_change=lambda: st.session_state.update(species_sel=st.session_state.species_pick))
    area = v3.selectbox("Area", ["All Flanders", "All SBP zones", "Godwit SBP zones (1–9)",
                                 "Turtle dove SBP zone", "Arable birds SBP zone"],
                        index=1 if is_sbp else 0)
    st_df = state_for(plan)
    zone_filter = {
        "All Flanders": np.ones(len(st_df), bool),
        "All SBP zones": ((st_df.zone_godwit > 0) | (st_df.zone_turtledove > 0)
                          | (st_df.zone_arable > 0)).to_numpy(),
        "Godwit SBP zones (1–9)": st_df.zone_godwit.to_numpy() > 0,
        "Turtle dove SBP zone": st_df.zone_turtledove.to_numpy() > 0,
        "Arable birds SBP zone": st_df.zone_arable.to_numpy() > 0,
    }[area]

    measures_view = view_mode.startswith("Where")
    # Background = all farmland (1 km blocks, no extra data). In the measures view it
    # stands for the cells that get no treatment, so it gets a visible colour.
    layers = [pdk.Layer("ScatterplotLayer", context_grid(), get_position=["lon", "lat"],
                        get_radius=500,
                        get_fill_color=(hex_rgb(FARMLAND, 150) if measures_view
                                        else hex_rgb(CONTEXT, 110)),
                        pickable=False)]
    if area != "All Flanders":
        z = st_df[zone_filter]
        layers.append(pdk.Layer("ScatterplotLayer", z[["lon", "lat"]],
                                get_position=["lon", "lat"], get_radius=100,
                                get_fill_color=hex_rgb("#b9b7ae", 120)))
    legend = []

    if view_mode.startswith("Where"):
        t = st_df[(st_df.treatment > 0) & zone_filter].copy()
        t["name"] = t.treatment.map(lambda i: TREAT_LABEL[TREATMENTS[i]])
        t["color"] = t.treatment.map(
            lambda i: hex_rgb(TREAT_COLOR.get(TREATMENTS[i], OTHER), 230))
        t["cost_txt"] = t.cost.map(lambda v: f"€{v:,.0f}")
        layers.append(pdk.Layer(
            "ScatterplotLayer", t[["lon", "lat", "name", "color", "cost_txt", "raster_id"]],
            # True size: radius 100 m = one 200 m cell. No minimum on-screen size,
            # which used to blow each cell up ~50x when zoomed out over Flanders.
            get_position=["lon", "lat"], get_radius=100,
            get_fill_color="color", pickable=True))
        tooltip = {"html": "<b>{name}</b><br/>cell {raster_id}<br/>cost {cost_txt}"}
        legend = [("No treatment (farmland)", FARMLAND)] + \
                 [(TREAT_LABEL[k], c) for k, c in TREAT_COLOR.items()] + \
                 [("Other measures", OTHER)]
        n_area = int(zone_filter.sum())
        caption = (f"{len(t):,} cells treated in this area in {PLAN}; the other "
                   f"{n_area - len(t):,} farmland cells ({(n_area - len(t)) / n_area:.0%}) "
                   "get no treatment.")
    elif view_mode.startswith("Habitat gained"):
        bit = 1 << SPECIES.index(species)
        before = (st_df.base_mask.to_numpy() & bit) > 0
        after = (st_df["mask"].to_numpy() & bit) > 0
        g = st_df[(after & ~before) & zone_filter].assign(kind="Became suitable")
        l = st_df[(before & ~after) & zone_filter].assign(kind="Lost suitability")
        kept = st_df[(before & after) & zone_filter]
        layers.append(pdk.Layer("ScatterplotLayer", kept[["lon", "lat"]],
                                get_position=["lon", "lat"], get_radius=100,
                                get_fill_color=hex_rgb("#86b6ef", 150)))
        for d, col in ((g, GAIN), (l, LOSS)):
            if len(d):
                layers.append(pdk.Layer(
                    "ScatterplotLayer", d[["lon", "lat", "kind", "raster_id"]],
                    get_position=["lon", "lat"], get_radius=120, radius_min_pixels=1.5,
                    get_fill_color=hex_rgb(col, 235), pickable=True))
        tooltip = {"html": "<b>{kind}</b><br/>cell {raster_id}"}
        legend = [("Became suitable", GAIN), ("Already suitable", "#86b6ef"),
                  ("Lost suitability", LOSS)]
        caption = (f"{COMMON[species]}: {len(g):,} cells gained, {len(l):,} lost, "
                   f"{len(kept):,} already suitable in this area.")
    else:
        h = hs_grid(species)
        ramp = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
        h["color"] = pd.cut(h.hs, [0, .2, .4, .55, .66, 1.01], labels=False,
                            include_lowest=True).map(lambda i: hex_rgb(ramp[int(i)], 220))
        h["hs_txt"] = h.hs.map(lambda v: f"{v:.2f}")
        layers.append(pdk.Layer("ScatterplotLayer", h, get_position=["lon", "lat"],
                                get_radius=520, get_fill_color="color", pickable=True))
        tooltip = {"html": "mean suitability (1 km): <b>{hs_txt}</b>"}
        legend = [("< 0.20", ramp[0]), ("0.20–0.40", ramp[1]), ("0.40–0.55", ramp[2]),
                  ("0.55–0.66", ramp[3]), ("≥ 0.66 suitable", ramp[4])]
        caption = f"Average no-treatment suitability per 1 km block for {COMMON[species]}."

    st.pydeck_chart(pdk.Deck(
        layers=layers, tooltip=tooltip, map_style=None,
        initial_view_state=pdk.ViewState(latitude=51.05, longitude=4.25, zoom=7.6)),
        height=560)
    st.markdown(" &nbsp; ".join(
        f"<span style='display:inline-block;width:10px;height:10px;border-radius:50%;"
        f"background:{c};margin-right:4px'></span><span style='color:#52514e'>{n}</span>"
        for n, c in legend), unsafe_allow_html=True)
    st.caption(caption)

# -------------------------------------------------------------- budget vs habitat
with tab_curve:
    curve = pd.DataFrame([{"budget": b, "Budget": euro(b), "spent": SUMMARY[b]["spent"],
                           "gain": SUMMARY[b]["pairs"] - BASE["pairs"],
                           "selected": b == budget and not is_sbp} for b in BUDGET_OPTS])
    curve["pct"] = curve.gain / BASE["pairs"]
    base_ch = alt.Chart(curve).encode(
        x=alt.X("budget:Q", scale=alt.Scale(type="log"), title="Budget (€, log scale)",
                axis=alt.Axis(values=[b for b in BUDGET_OPTS if b != SAME],
                      labelExpr="datum.value >= 1e6 ? '€' + datum.value/1e6 + 'M' : '€' + datum.value/1e3 + 'K'",
                      grid=False)),
        y=alt.Y("gain:Q", title="Extra suitable cell × bird pairs",
                axis=alt.Axis(labelExpr=THOUSANDS, gridColor="#ecebe7")),
        tooltip=[alt.Tooltip("Budget:N"), alt.Tooltip("gain:Q", title="Extra pairs", format=","),
                 alt.Tooltip("pct:Q", title="vs. today", format="+.0%")])
    chart = (base_ch.mark_line(color=BLUE, strokeWidth=2)
             + base_ch.mark_circle(color=BLUE, size=70, opacity=1)
             + base_ch.transform_filter("datum.selected").mark_circle(
                 size=220, color=BLUE, stroke="#fcfcfb", strokeWidth=2)
             + base_ch.transform_filter("datum.selected").mark_text(
                 dy=-16, color="#0b0b0b", fontWeight=600).encode(
                 text=alt.Text("pct:Q", format="+.0%")))
    if HAS_SBP:
        s = SUMMARY[-1]
        sbp_pt = pd.DataFrame([{"budget": s["spent"], "Budget": f"SBP plan ({euro(s['spent'])})",
                                "gain": s["pairs"] - BASE["pairs"],
                                "pct": (s["pairs"] - BASE["pairs"]) / BASE["pairs"]}])
        sbp_ch = alt.Chart(sbp_pt).encode(
            x="budget:Q", y="gain:Q",
            tooltip=[alt.Tooltip("Budget:N", title="Plan"),
                     alt.Tooltip("gain:Q", title="Extra pairs (8 birds)", format=","),
                     alt.Tooltip("pct:Q", title="vs. today", format="+.1%")])
        chart = (chart
                 + sbp_ch.mark_point(shape="diamond", filled=True, color=ORANGE,
                                     size=260 if is_sbp else 140, stroke="#fcfcfb",
                                     strokeWidth=2, opacity=1)
                 + sbp_ch.mark_text(dx=12, dy=-12, align="left", color="#0b0b0b",
                                    fontWeight=600 if is_sbp else 400).encode(
                     text="Budget:N"))
        if SAME:
            # Same money, two plans: a dashed line from the SBP diamond up to the budget run.
            gs = SUMMARY[SAME]["pairs"] - BASE["pairs"]
            link = pd.DataFrame([{"x": SAME, "y": s["pairs"] - BASE["pairs"], "y2": gs,
                                  "txt": f"same money: +{gs - (s['pairs'] - BASE['pairs']):,} pairs"}])
            lc = alt.Chart(link)
            chart = (lc.mark_rule(strokeDash=[4, 3], color=NEUTRAL).encode(x="x:Q", y="y:Q", y2="y2")
                     + chart
                     + lc.mark_text(dx=-8, dy=-14, align="right", color=NEUTRAL, fontSize=11).encode(
                         x="x:Q", y="y2:Q", text="txt:N"))
    c1, c2 = st.columns([3, 2])
    c1.markdown("**More money buys more habitat, at a falling rate**")
    c1.altair_chart(chart.properties(height=340), width="stretch")

    curve["prev"] = [0] + BUDGET_OPTS[:-1]
    curve["per_m"] = curve.gain.diff().fillna(curve.gain) / ((curve.budget - curve.prev) / 1e6)
    curve["step"] = [f"{euro(p) if p else '€0'} → {euro(b)}" for p, b in zip(curve.prev, curve.budget)]
    bars = alt.Chart(curve).mark_bar(color=BLUE, cornerRadiusEnd=4, height=18).encode(
        y=alt.Y("step:N", sort=None, title=None),
        x=alt.X("per_m:Q", title="Extra pairs per additional €1M",
                axis=alt.Axis(labelExpr=THOUSANDS, gridColor="#ecebe7")),
        tooltip=[alt.Tooltip("step:N", title="Step"),
                 alt.Tooltip("per_m:Q", title="Pairs per €1M", format=",.0f")])
    c2.markdown("**Return on each extra euro**")
    c2.altair_chart(bars.properties(height=340), width="stretch")
    st.caption("Each blue point is a separate budget-scenario MILP run. The first "
               "€100K returns ~48,000 extra pairs per €1M; beyond €50M it drops to ~1,900. "
               + NOT_REALISTIC)
    if HAS_SBP:
        s = SUMMARY[-1]
        g_sbp = s["pairs"] - BASE["pairs"]
        if SAME:
            g_same = SUMMARY[SAME]["pairs"] - BASE["pairs"]
            st.caption(f"◆ The SBP plan costs {euro(s['spent'])} and adds {g_sbp:,} pairs over the "
                       f"8 birds; the budget run with the same money adds {g_same:,} "
                       f"({g_same / max(g_sbp, 1):.1f}× as many; dashed line). The SBP plan is not "
                       "trying to maximise habitat: it spends its money where the zone targets "
                       "require it, mostly for the godwit.")
        else:
            g5 = SUMMARY[5_000_000]["pairs"] - BASE["pairs"]
            st.caption(f"◆ The SBP plan costs {euro(s['spent'])} and adds {g_sbp:,} pairs over the "
                       f"8 birds, far below the curve (a €5M budget plan adds {g5:,}). It is not "
                       "trying to maximise habitat: it spends its money where the zone targets "
                       "require it, mostly for the godwit.")

# ------------------------------------------------------------------------ species
with tab_sp:
    sp = pd.DataFrame([{"Species": COMMON[s], "Latin": s.replace("_", " "),
                        "Today": BASE["per_species"][s], "With plan": cur["per_species"][s]}
                       for s in SPECIES])
    sp["Change"] = sp["With plan"] / sp["Today"] - 1
    sp = sp.sort_values("Change", ascending=False)
    long = sp.melt(["Species", "Latin", "Change"], ["Today", "With plan"],
                   var_name="Situation", value_name="Suitable cells")
    ch = alt.Chart(long).mark_bar(cornerRadiusEnd=4, height=11).encode(
        y=alt.Y("Species:N", sort=list(sp.Species), title=None,
                axis=alt.Axis(labelLimit=220)),
        yOffset=alt.YOffset("Situation:N", sort=["Today", "With plan"]),
        x=alt.X("Suitable cells:Q", title="Suitable 200 m cells (HS ≥ 0.66)",
                axis=alt.Axis(labelExpr=THOUSANDS, gridColor="#ecebe7")),
        color=alt.Color("Situation:N", scale=alt.Scale(domain=["Today", "With plan"],
                                                       range=[NEUTRAL, BLUE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Species", "Latin", "Situation",
                 alt.Tooltip("Suitable cells:Q", format=","),
                 alt.Tooltip("Change:Q", title="Change", format="+.0%")])
    labels = alt.Chart(sp).mark_text(align="left", dx=6, color="#52514e").encode(
        y=alt.Y("Species:N", sort=list(sp.Species)), x="With plan:Q",
        text=alt.Text("Change:Q", format="+.0%"))
    # One chart at a time: the counts, or how the scores move in the treated cells.
    sp_view = st.radio("Show", ["Suitable cells per species", "Scores in the treated cells"],
                       horizontal=True, key="sp_view")
    if sp_view.startswith("Suitable"):
        st.markdown(f"**Suitable cells per species: today vs. {PLAN}**")
        st.altair_chart((ch + labels).properties(height=420), width="stretch")
        with st.expander("Table view"):
            st.dataframe(sp.style.format({"Today": "{:,}", "With plan": "{:,}",
                                          "Change": "{:+.1%}"}),
                         hide_index=True, width="stretch")
    else:
        # Only treated cells: over all cells the two boxes would look the same, because
        # most cells are left untouched. No whiskers: they span almost 0-1 for every bird
        # and only add noise; the question is how much of each box ends up above 0.66.
        st.markdown(f"**Habitat-suitability scores in the treated cells: today vs. {PLAN}**")
        all_boxes = meta.get("hs_boxes") or {}
        boxes = all_boxes.get(str(plan))
        if not all_boxes:
            st.info("This view needs VITO's habitat-suitability files in the data folder: "
                    "add them and re-run `python prep.py`.")
        elif not boxes:
            st.info(f"No cells receive a measure in {PLAN}.")
        else:
            order = list(sp.Species)
            bx = pd.DataFrame([{"Species": COMMON[s], "Situation": situ, **boxes[s][key]}
                               for s in SPECIES
                               for situ, key in (("Today", "before"), ("With plan", "after"))])
            share = pd.DataFrame([{"Species": COMMON[s], "x": 1.03,
                                   "txt": f"{boxes[s]['before']['above']:.0%} → "
                                          f"{boxes[s]['after']['above']:.0%}"}
                                  for s in SPECIES])
            x_scale = alt.Scale(domain=[0, 1.2], nice=False)
            x_axis = alt.Axis(values=[0, 0.2, 0.4, 0.6, 0.66, 0.8, 1.0], gridColor="#ecebe7",
                              labelExpr="datum.value == 0.66 ? '0.66' : format(datum.value, '.1f')")
            y_enc = alt.Y("Species:N", sort=order, title=None, axis=alt.Axis(labelLimit=220))
            scale_c = alt.Scale(domain=["Today", "With plan"], range=[NEUTRAL, BLUE])
            suitable = alt.Chart(pd.DataFrame({"a": [0.66], "b": [1.0]})).mark_rect(
                color=BLUE, opacity=0.08).encode(
                x=alt.X("a:Q", scale=x_scale, axis=x_axis, title="Habitat suitability (HS)"),
                x2="b:Q")
            base_b = alt.Chart(bx).encode(
                y=y_enc, yOffset=alt.YOffset("Situation:N", sort=["Today", "With plan"]),
                tooltip=["Species", "Situation",
                         alt.Tooltip("median:Q", title="Median", format=".2f"),
                         alt.Tooltip("q1:Q", title="25%", format=".2f"),
                         alt.Tooltip("q3:Q", title="75%", format=".2f"),
                         alt.Tooltip("above:Q", title="Suitable (≥ 0.66)", format=".0%"),
                         alt.Tooltip("n:Q", title="Treated cells", format=",")])
            box = base_b.mark_bar(height=10, cornerRadius=3).encode(
                x=alt.X("q1:Q", scale=x_scale), x2="q3:Q",
                color=alt.Color("Situation:N", scale=scale_c,
                                legend=alt.Legend(orient="top", title=None)))
            median = base_b.mark_tick(color="#fcfcfb", thickness=2, size=10).encode(
                x=alt.X("median:Q", scale=x_scale))
            right = alt.Chart(share).mark_text(align="left", color="#52514e", fontSize=12).encode(
                y=y_enc, x=alt.X("x:Q", scale=x_scale), text="txt:N")
            head = alt.Chart(pd.DataFrame({"x": [1.03], "t": ["suitable"]})).mark_text(
                align="left", color="#52514e", fontSize=11, fontStyle="italic", dy=-8).encode(
                x=alt.X("x:Q", scale=x_scale), y=alt.value(0), text="t:N")
            st.altair_chart((suitable + box + median + right + head).properties(height=380),
                            width="stretch")
            n_tr = boxes[SPECIES[0]]["before"]["n"]
            st.caption(f"Only the {n_tr:,} cells that receive a measure in {PLAN}. Each box "
                       "holds the middle half of these cells, the white tick is the median. "
                       "The shaded area is suitable habitat (HS ≥ 0.66): the optimiser only "
                       "counts cells that end up there. On the right: the share of these cells "
                       "that is suitable, today → with the plan.")

# --------------------------------------------------------------------- treatments
with tab_tr:
    st_df = state_for(plan)
    spend = st_df[st_df.treatment > 0].groupby("treatment").cost.sum()
    tr = pd.DataFrame([{"Measure": TREAT_LABEL[t], "Cells": cur["per_treatment"][t],
                        "Spend": float(spend.get(i, 0.0))}
                       for i, t in enumerate(TREATMENTS) if t != "no_treatment"])
    tr = tr.sort_values("Cells", ascending=False)
    tr["Share of spend"] = tr.Spend / max(tr.Spend.sum(), 1)
    a, b = st.columns(2)
    for col, field, title in ((a, "Cells", "Cells per measure"),
                              (b, "Spend", "Budget spent per measure (€)")):
        col.markdown(f"**{title}**")
        col.altair_chart(alt.Chart(tr).mark_bar(color=BLUE, cornerRadiusEnd=4, height=16).encode(
            y=alt.Y("Measure:N", sort=list(tr.Measure), title=None),
            x=alt.X(f"{field}:Q", title=None,
                    axis=alt.Axis(labelExpr=THOUSANDS, gridColor="#ecebe7")),
            tooltip=["Measure", alt.Tooltip("Cells:Q", format=","),
                     alt.Tooltip("Spend:Q", format=",.0f"),
                     alt.Tooltip("Share of spend:Q", format=".1%")]).properties(height=260),
            width="stretch")
    rates = pd.DataFrame(meta["rates"]).rename(columns={
        "SourceTreatment_Type": "Measure", "COST_Subsidy": "Subsidy rate",
        "COST_measure": "Per"})
    rates["Measure"] = rates.Measure.map(TREAT_LABEL)
    rates["Subsidy rate"] = [f"€{float(v):,.2f} / m" if p == "length" else f"€{float(v):,.0f} / ha"
                             for v, p in zip(rates["Subsidy rate"], rates.Per)]
    rates = rates[rates.Measure != "No treatment"]
    st.caption("Fauna grassland is chosen most because it is cheap (€599/ha) and lifts "
               "several species at once. Subsidy rates from VITO's settings file:")
    st.dataframe(rates[["Measure", "Subsidy rate"]], hide_index=True)

# ------------------------------------------------------------------ SBP & checks
def same_money_table(targets_tbl, achieved):
    """Same money, two plans: the SBP plan next to the budget run with its cost."""
    s, b = SUMMARY[-1], SUMMARY[SAME]
    zone_cells = int(((cells.zone_godwit > 0) | (cells.zone_turtledove > 0)
                      | (cells.zone_arable > 0)).sum())
    met_s = sum(bool(r["Target_Met"]) for r in s["target_results"])
    met_b = int((np.array(achieved(state_for(SAME))) >= targets_tbl.Required.to_numpy()).sum())

    def gain(r):
        g = r["pairs"] - BASE["pairs"]
        return f"{r['pairs']:,} ({g:+,} · {g / BASE['pairs']:+.1%})"

    def losers(r):
        lost = [(sp, r["per_species"][sp] - BASE["per_species"][sp]) for sp in SPECIES]
        lost = [f"{SHORT[sp]} {v:,}" for sp, v in lost if v < 0]
        return ", ".join(lost) if lost else "none"

    col_s, col_b = "SBP plan", f"Budget plan, same money ({euro(SAME)})"
    rows = [
        ("Money spent (subsidies)", f"€{s['spent']:,.0f}", f"€{b['spent']:,.0f}"),
        ("Where it may be spent", f"{zone_cells:,} cells in the SBP focus zones",
         f"all {meta['n_cells']:,} farmland cells in Flanders"),
        ("What it aims for", "every zone target (4 birds), at the lowest cost",
         "the most suitable cell × bird pairs (8 birds)"),
        ("Cells receiving a measure", f"{s['cells_treated']:,}", f"{b['cells_treated']:,}"),
        ("Suitable cell × bird pairs (vs. today)", gain(s), gain(b)),
        ("SBP zone targets met", f"{met_s} of {len(targets_tbl)}", f"{met_b} of {len(targets_tbl)}"),
        ("Birds that lose suitable cells", losers(s), losers(b)),
    ]
    st.markdown("**Same money, two plans**")
    st.caption(f"The budget run below got exactly the money the SBP plan costs "
               f"(€{s['spent']:,.0f}, admin fees not counted), but may spend it anywhere and "
               "for all 8 birds. The difference shows what the SBP's zone targets cost in "
               "habitat elsewhere, and what the budget plan gives up in the zones.")
    st.dataframe(pd.DataFrame(rows, columns=["", col_s, col_b]), hide_index=True,
                 width="stretch")
    sp_rows = []
    for sp in SPECIES:
        t, a, c = (BASE["per_species"][sp], s["per_species"][sp], b["per_species"][sp])
        sp_rows.append({"Bird": COMMON[sp], "Today": f"{t:,}",
                        col_s: f"{a:,} ({a / t - 1:+.0%})", col_b: f"{c:,} ({c / t - 1:+.0%})"})
    st.markdown("**Suitable cells per bird, same money**")
    st.dataframe(pd.DataFrame(sp_rows), hide_index=True, width="stretch")


with tab_sbp:
    top = st.container()      # filled below, once the zone targets are counted
    if is_sbp:
        c1, _ = st.columns([2.2, 2.8])
        cmp_budget = budget_slider(c1, "Also compare with the budget plan of" if SAME
                                   else "Compare the SBP plan with the budget plan of",
                                   "budget_cmp")
        how = "Use the slider above to compare with another budget plan."
    else:
        cmp_budget = budget
        how = "Use the Budget slider at the top to compare with another budget."
    gb, tb = 1 << SPECIES.index("Limosa_limosa"), 1 << SPECIES.index("Streptopelia_turtur")
    sk, yh = 1 << SPECIES.index("Alauda_arvensis"), 1 << SPECIES.index("Emberiza_citrinella")

    def achieved(df):
        """Suitable cells per SBP target under one plan (same order as the targets)."""
        out = []
        for t in meta["sbp_targets"]["godwit"]:
            z = df[df.zone_godwit == t["Zone"]]
            out.append(int(((z["mask"] & gb) > 0).sum()))
        z = df[df.zone_turtledove > 0]
        out.append(int(((z["mask"] & tb) > 0).sum()))
        z = df[df.zone_arable > 0]
        out.append(int((((z["mask"] & sk) > 0) & ((z["mask"] & yh) > 0)).sum()))
        return out

    base_df = state_for(BUDGET_OPTS[0]).assign(mask=lambda d: d.base_mask)
    rows = []
    for t in meta["sbp_targets"]["godwit"]:
        rows.append(("Black-tailed godwit", t["Zone"], t["area_increase"], "× today"))
    rows += [("European turtle dove", 23, 1.5, "× today"),
             ("Skylark + yellowhammer (both)", 22, 0.085, "of zone cells")]
    tbl = pd.DataFrame(rows, columns=["Programme", "Zone", "Rule", "Rule type"])
    zone_sizes = [int((base_df.zone_godwit == t["Zone"]).sum())
                  for t in meta["sbp_targets"]["godwit"]] + \
                 [int((base_df.zone_turtledove > 0).sum()), int((base_df.zone_arable > 0).sum())]
    tbl["Today"] = achieved(base_df)
    tbl["Required"] = [int(np.ceil(today * r)) if typ == "× today" else int(np.ceil(r * n))
                       for today, r, typ, n in zip(tbl.Today, tbl.Rule, tbl["Rule type"],
                                                   zone_sizes)]
    cols = ["Today", "Required"]
    # The SBP plan is always shown; the budget column follows the Budget slider above.
    if HAS_SBP:
        sbp_col = f"SBP plan ({euro(SUMMARY[-1]['spent'])})"
        tbl[sbp_col] = achieved(state_for(-1))
        cols.append(sbp_col)
    if SAME and SAME != cmp_budget:
        same_col = f"{euro(SAME)} budget plan (same money)"
        tbl[same_col] = achieved(state_for(SAME))
        cols.append(same_col)
    bud_col = f"{euro(cmp_budget)} budget plan" + (" (same money)" if cmp_budget == SAME else "")
    tbl[bud_col] = achieved(state_for(cmp_budget))
    cols.append(bud_col)
    show = tbl[["Programme", "Zone"] + cols].copy()
    for c in cols[2:]:
        show[c] = [f"{'✅' if v >= r else '❌'} {v:,}" for v, r in zip(tbl[c], tbl.Required)]

    met = int((tbl[bud_col] >= tbl.Required).sum())
    if SAME:
        with top:
            same_money_table(tbl, achieved)
    st.markdown(f"**SBP zone targets: the SBP plan vs. the {euro(cmp_budget)} budget plan**")
    st.caption("Targets from VITO's SBP settings, confirmed in the VITO Q&A: godwit and "
               "turtle dove = today's suitable cells × multiplier; arable birds = 8.5% of zone "
               "cells suitable for both species. ✅ target met · ❌ short. The SBP plan is "
               "built to reach these targets; the budget plans are not. "
               f"**{how}**")
    st.markdown(f"The {euro(cmp_budget)} budget plan meets **{met} of {len(tbl)}** targets.")
    st.dataframe(show.style.format({"Today": "{:,}", "Required": "{:,}"}),
                 hide_index=True, width="stretch", height=36 * (len(show) + 1) + 4)
    if HAS_SBP:
        s = SUMMARY[-1]
        short = [r for r in s["target_results"] if not r["Target_Met"]]
        st.info(
            f"**SBP plan:** {euro(s['spent'])} in subsidies, {s['cells_treated']:,} treated "
            f"cells. Every target is met except "
            + ", ".join(f"godwit zone {r['Zone']} (short by {r['Shortage_Cells']} cells)"
                        for r in short)
            + ". With this data and one measure per cell, those two cannot be reached even "
              "with the best treatment in every cell, so the model was relaxed for them only: "
              "first minimise their shortage, then the cost. VITO reports reaching all SBP "
              "targets for about €10M, so how VITO reached these two zones is still being "
              "clarified. (Results checked against VITO's zone data.)", icon="🎯")

    n_hr = cur["hedge_removal_in_turtledove_zone"]
    if n_hr:
        st.warning(
            f"**Double check:** {PLAN} "
            f"removes hedges in **{n_hr:,} cells** inside the turtle-dove SBP focus area. "
            "VITO's D5.2 scenario description says hedgerows cannot be removed there. "
            "To discuss: add this as a constraint (set those options to 0 in `ub`).",
            icon="⚠️")
    if is_sbp:
        det = cur.get("deterioration")
        if det:
            # VITO's confirmed rule (budget scenario): a cell suitable today may lose at most
            # 5% of its score (relative); falling below 0.66 within that is allowed.
            over = {sp: det["over5_lost"][sp] + det["over5_kept"][sp] for sp in SPECIES}
            n_lost = sum(det["over5_lost"].values())
            n_kept = sum(det["over5_kept"].values())
            n_ok = sum(det["within5_lost"].values())
            if n_lost + n_kept:
                st.warning(
                    "**Double check deterioration:** VITO confirmed that a cell suitable today "
                    "may lose at most **5% of its score (relative)**, and may fall below 0.66 "
                    f"within that. The SBP plan breaks this in **{n_lost + n_kept:,} "
                    f"cell × species pairs** ({n_lost:,} fall below 0.66, {n_kept:,} stay "
                    "suitable but drop more than 5%): "
                    + ", ".join(f"{COMMON[sp]} {v:,}" for sp, v in
                                sorted(over.items(), key=lambda kv: -kv[1]) if v)
                    + f". Another {n_ok:,} fall below 0.66 within the 5% rule, which is "
                    "allowed. The budget plans respect this rule. VITO's SBP settings set no "
                    "deterioration limit, so whether it applies to the SBP scenario is still "
                    "to confirm with VITO.", icon="⚠️")
        else:  # older data without continuous scores: fall back to the simple count
            lost = {sp: cur["per_species"][sp] - BASE["per_species"][sp] for sp in SPECIES}
            losers = {sp: v for sp, v in lost.items() if v < 0}
            if losers:
                st.warning(
                    "**Double check habitat lost:** the SBP model has no 'no deterioration' "
                    "rule, so some species lose suitable cells: "
                    + ", ".join(f"{COMMON[sp]} {v:,}" for sp, v in losers.items())
                    + ". The budget model allows at most a 5% drop (relative, confirmed by "
                    "VITO). Re-run `python prep.py` with VITO's HS files for the full check.",
                    icon="⚠️")

# ----------------------------------------------------------------- data & checks
def _check_label(b):
    """Plan label as prep.py writes it at the start of a check name (e.g. '€10M')."""
    return SUMMARY[b].get("label") or (f"€{b / 1e6:g}M" if b >= 1e6 else f"€{b / 1e3:g}K")


with tab_data:
    st.markdown("**Can we trust these numbers?**")
    st.caption("`prep.py` checks that the result files agree with each other and with VITO's "
               "tables before anything is shown. ❌ FAIL = two files disagree, so a number on "
               "screen may be wrong: fix the files, not the dashboard. ⚠️ WARN = allowed, but "
               "worth discussing. ℹ️ INFO = for the record.")
    if CHECKS.empty:
        st.info("No check results in this data: re-run `python prep.py`.")
    else:
        n_pass = int((CHECKS.status == "PASS").sum())
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Checks passed", f"{n_pass} of {len(CHECKS)}")
        d2.metric("Failed", N_FAIL)
        d3.metric("Warnings", N_WARN)
        d4.metric("Data prepared", meta.get("prepared_at", "–"),
                  meta.get("raw_folder", ""), delta_color="off", delta_arrow="off")
        t1, t2 = st.columns(2)
        # fixed label: a label that changes with the plan would reset the toggle
        only_plan = t1.toggle(
            "Only the selected plan", value=False,
            help="Shows the checks of the plan chosen above (Budget slider, or the SBP "
                 "scenario), plus the general checks that apply to every plan.")
        show_all = t2.toggle("Show passed checks too", value=False)
        st.caption("This list covers all result files, every budget and every species. Switch "
                   f"on 'Only the selected plan' to focus on {PLAN}. To see where one bird "
                   "gains or loses habitat, use the Map tab ('Habitat gained or lost').")
        chk = CHECKS if show_all else CHECKS[CHECKS.status != "PASS"]
        if only_plan:
            name = chk.check
            per_plan = name.str.startswith("€") | name.str.startswith("SBP")
            mine = name.str.startswith("SBP") if is_sbp else name.str.startswith(
                _check_label(budget) + ":")
            chk = chk[~per_plan | mine]
        chk = chk.assign(order=chk.status.map({"FAIL": 0, "WARN": 1, "INFO": 2, "PASS": 3}))
        chk = chk.sort_values("order", kind="stable")
        if chk.empty:
            st.success(f"No open issues for {PLAN}." if only_plan
                       else f"All {len(CHECKS)} checks passed.")
        else:
            icon = {"FAIL": "❌ FAIL", "WARN": "⚠️ WARN", "INFO": "ℹ️ INFO", "PASS": "✅ PASS"}
            # st.table wraps long details (st.dataframe would cut them off)
            st.table(chk.assign(status=chk.status.map(icon))[["status", "check", "detail"]]
                     .rename(columns=str.capitalize).set_index("Status"))

    st.markdown("**Results per plan**")
    plans = [b for b in sorted(SUMMARY) if b > 0] + ([-1] if HAS_SBP else [])
    runs = []
    for b in plans:
        r = SUMMARY[b]
        runs.append({
            "Plan": "SBP plan" if b == -1 else f"{euro(b)} budget"
                    + (" (same money as SBP)" if b == SAME else ""),
            "Spent": f"€{r['spent']:,.0f}",
            "Budget used": f"{r['spent'] / b:.0%}" if b > 0 else "–",
            "Cells treated": f"{r['cells_treated']:,}",
            "Suitable pairs": f"{r['pairs']:,}",
        })
    st.dataframe(pd.DataFrame(runs), hide_index=True, width="stretch")

    st.markdown("**Input files and their fingerprints**")
    files = pd.DataFrame(meta.get("files", []), columns=["file", "size_mb", "md5"])
    if not files.empty:
        files["md5"] = files.md5.str[:12]
        st.dataframe(files.rename(columns={"file": "File", "size_mb": "Size (MB)",
                                           "md5": "Fingerprint (MD5, first 12)"}),
                     hide_index=True, width="stretch")
    st.caption("A fingerprint changes if even one byte of the file changes. If two of us see "
               "different numbers, compare this table first: a different fingerprint means a "
               "different input file, for example an older download from the Drive.")
