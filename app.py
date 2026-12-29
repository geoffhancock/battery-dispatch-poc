"""Streamlit UI for the battery dispatch solver.

Run:  pixi run streamlit run app.py

Upload a CSV with a price signal (LMP) and a carbon signal (CO2 MOER, or a
pre-combined MOER+MBER), pick the columns, set battery parameters, and compare a
price-only "baseline" dispatch against a carbon-aware co-optimized dispatch. The
headline output is the realized marginal abatement cost ($/tonne CO2).
"""

import io
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dam_rt import cycle_cost_for_target, cycles_per_day, solve_dam_rt
from dispatch_core import (
    MASS_PER_TONNE,
    SolveFailedError,
    abatement_frontier,
    evaluate,
    evaluate_actual,
    infer_dt_hours,
    parse_timestamps,
    run_comparison,
    signal_alignment,
    solve_chunked,
    solve_dispatch,
    solve_for_target,
    split_emissions_by_interval,
)
from run_settings import read_run_file

# WattTime brand palette (see BRAND.md).
BG = "#ffffff"               # chart bg matches the white main page (sidebar is gray)
ZERO_COLOR = "#f6f6f6"       # diverging midpoint for dispatch carpets
BASELINE_COLOR = "#434343"   # grey = Model A (price-optimized)
CARBON_COLOR = "#83c341"     # green = Model B (price + CO2)
MOER_COLOR = "#e08b66"       # gas orange for the MOER line (deliberate non-fuel choice)
ACTUAL_COLOR = "#2b6cb0"     # blue = Actual (metered) dispatch (readable blue; not in brand palette)
PRICE_COLOR = "#000000"
LOSS_COLOR = "#e08b66"       # CO2 induced by round-trip losses
TIMING_COLOR = "#83c341"     # CO2 avoided by charge/discharge timing
NET_COLOR = "#000000"
# The monthly CO2 breakdown needs periods long relative to storage duration, or energy
# held across a month boundary is misread as a loss. Below this span, skip it.
MIN_MONTHLY_DAYS = 45
MAX_INTERVALS = 200_000
# Solver bounds: the negative-price guard adds one binary per negative interval, so
# proving exact optimality on long 5-min data is what explodes. The tolerance matters
# because abatement cost is a small difference between two solves: at 1% the solver
# error can exceed that difference and even flip its sign. Measured: 0.1% takes no
# longer than 1%, while 0.01% is ~10x slower on month-long chunks with many negative
# prices but adds only a second or two on a week.
MIP_GAP = 0.001
MIP_GAP_SHORT = 0.0001
SHORT_HORIZON_INTERVALS = 2_500       # a week of 5-minute data is 2,016
SOLVE_TIME_LIMIT = 30  # seconds per solve (chunks measure well under 1s)

# Long horizons are solved in overlapping chunks. Solver memory scales with interval
# count -- a full 5-minute year peaks near 1.2 GB unchunked, versus ~295 MB at these
# settings, and runs faster besides. Expressed in days and converted with dt so the
# same thresholds work for hourly and 5-minute data.
CHUNK_THRESHOLD_INTERVALS = 15_000
CHUNK_DAYS = 30
CHUNK_OVERLAP_DAYS = 5
# One solve at a time: Streamlit serves every viewer from one process, so concurrent
# solves would stack their peaks in the same address space.
_SOLVE_LOCK = threading.Lock()

# Scenario naming (see the "Model A / Model B" key under Results).
A_BRIEF, B_BRIEF, CMAX_BRIEF, ACT_BRIEF = (
    "A: Price Optimized", "B: Price+CO2", "C: CO2 only", "Actual Dispatch")
PF_BRIEF = "Price only, perfect foresight"
A_SIG, B_SIG, C_SIG = "A: LMP", "B: LMP+CO2", "C: CO2 MOER"

# Ways to specify how hard Model B leans on carbon. All resolve to the same $/tonne
# lambda; the latter two are solved for. See dispatch_core.TARGET_KINDS.
MODE_MARGINAL = "Marginal abatement cost ($/tonne)"
MODE_AVERAGE = "Average abatement cost ($/tonne)"
MODE_PCT = "Net revenue foregone (%)"

# How Models A and B are dispatched. Model C is always perfect foresight.
METHOD_PF = "Perfect foresight"
METHOD_RULE = "Day-ahead plan + real-time dispatch"
# Default cycle cost by method, $/MWh discharged. Each is a round number near the cost at
# which that method cycles about as often as real CAISO and ERCOT batteries did in 2025-26.
# Perfect foresight needs more, because it finds more spreads worth cycling for.
DEFAULT_CYCLE_COST = {METHOD_PF: 15.0, METHOD_RULE: 10.0}
CYCLE_BY_COST = "Cycle cost ($/MWh)"
CYCLE_BY_TARGET = "Target cycles per day"
CYCLE_BY_COLUMN = "Match the dispatch column"
NO_DAM = "(none)"

st.set_page_config(page_title="Battery Dispatch Solver", page_icon="🔋", layout="wide")


@st.cache_data
def load_sample():
    return pd.read_csv("sample_signals_week.csv")


@st.cache_data(show_spinner=False, max_entries=24, ttl=1800)
def cached_solve(signal, **kw):
    """Cache one solve keyed on the signal array + params. run_comparison /
    abatement_frontier are called UNCACHED (their assembly is cheap) with this as
    solve_fn, so the progress bar can be driven from the main thread while the
    heavy solves stay cached across reruns.

    Long horizons are chunked here rather than inside the callers, so every path --
    comparison, frontier, target search -- inherits it from one place. Bounded
    entries keep the cache from growing without limit on a small host.
    """
    n = len(signal)
    with _SOLVE_LOCK:
        if n <= CHUNK_THRESHOLD_INTERVALS:
            return solve_dispatch(signal, **kw)
        per_day = 24.0 / kw["dt"]
        return solve_chunked(
            signal,
            chunk_intervals=max(1, int(round(CHUNK_DAYS * per_day))),
            overlap_intervals=max(0, int(round(CHUNK_OVERLAP_DAYS * per_day))),
            **kw,
        )


@st.cache_data(show_spinner=False, max_entries=48, ttl=1800)
def cached_rule(signal, price, dam_price, timestamps, **kw):
    """Cache one day-ahead plan + real-time dispatch run. See dam_rt.solve_dam_rt."""
    with _SOLVE_LOCK:
        return solve_dam_rt(signal, price=price, dam_price=dam_price,
                            timestamps=timestamps, **kw)


def safe_stem(name, fallback="input"):
    """Filename-safe stem of an uploaded file, used to name the export after it.

    The download travels, so tying its name to the data that produced it is the
    cheapest provenance there is. Anything outside [A-Za-z0-9._-] is collapsed so
    the result is safe as a Content-Disposition filename on any platform.
    """
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(str(name)).stem).strip("._-")
    return stem[:60] or fallback


def guess_col(cols, *keywords):
    """Return the index of the first column whose name contains any keyword."""
    lower = [c.lower() for c in cols]
    for kw in keywords:
        for i, c in enumerate(lower):
            if kw in c:
                return i
    return 0


def guess_timestamp_col(cols):
    """Index of the likely timestamp column, or None: exactly "timestamp", else the
    first one starting with "period_start" (e.g. period_start_utc). Case-insensitive."""
    lower = [str(c).strip().lower() for c in cols]
    if "timestamp" in lower:
        return lower.index("timestamp")
    return next((i for i, c in enumerate(lower) if c.startswith("period_start")), None)




st.title("🔋 Battery Dispatch Solver")
st.caption(
    "Price-taking battery. Compares a price-only baseline "
    "against a carbon-aware co-optimized dispatch. Open-source lightweight "
    "alternative to more complex dispatch solvers for the single-service "
    "(energy-arbitrage) case."
)
with st.expander("About this MVP — assumptions"):
    st.markdown(
        "- **Perfect foresight (default).** The optimizer sees the entire uploaded signal "
        "and dispatches optimally against it, so every result is an **upper bound** "
        "(ceiling) on what a real controller with imperfect forecasts would capture.\n"
        "- **Day-ahead plan + real-time dispatch (optional).** Day-ahead prices set what "
        "stored energy is worth; the battery then acts on each real-time price as it "
        "arrives, without seeing later ones. Needs both price columns.\n"
        "- **Intended inputs:** historical actuals — real-time LMP for price, historical "
        "CO2 MOER (or a pre-combined MOER+MBER) for carbon. The tool is signal-agnostic, "
        "so any $/MWh price and any mass/MWh carbon column will work.\n"
        "- **Energy arbitrage only** — no ancillary services, no capacity."
    )

# --------------------------------------------------------------------------- #
# Data input
# --------------------------------------------------------------------------- #
st.subheader("1. Signal data")
col_a, col_b = st.columns([3, 1])
with col_a:
    uploaded = st.file_uploader("Upload a CSV (timestamp + price + carbon columns)", type="csv")
with col_b:
    use_demo = st.button("Load synthetic demo", width="stretch")

df = None
file_settings = {}      # optional "# key: value" lines at the top of the file
source_name = "input"
if uploaded is not None:
    df, file_settings, _problems = read_run_file(uploaded.getvalue())
    if file_settings:
        st.info("Settings read from the file (change any of them in the sidebar): "
                + ", ".join(f"{k} = {v}" for k, v in file_settings.items()))
    if _problems:
        st.warning("These settings in the file could not be used, so the defaults apply: "
                   + ", ".join(_problems))
    source_name = safe_stem(uploaded.name)
elif use_demo or st.session_state.get("_demo_loaded"):
    df = load_sample()
    source_name = "synthetic_demo"
    st.session_state["_demo_loaded"] = True
    st.info("Loaded the synthetic demo week (168 hourly intervals).")

if df is None:
    st.stop()

if len(df) > MAX_INTERVALS:
    st.error(f"{len(df):,} intervals exceeds the {MAX_INTERVALS:,} cap for this hosted MVP.")
    st.stop()

solver_gap = MIP_GAP_SHORT if len(df) <= SHORT_HORIZON_INTERVALS else MIP_GAP

cols = list(df.columns)
ts_guess = guess_timestamp_col(cols)
_absent = [f"{k} = {file_settings.pop(k)}"
           for k in ("price_column", "day_ahead_price_column", "carbon_column")
           if k in file_settings and file_settings[k] not in cols]
if _absent:
    st.warning("The file names columns it does not contain: " + ", ".join(_absent))


def pick_col(setting, *keywords):
    """Index of the column named in the file's settings, else the best guess."""
    return cols.index(file_settings[setting]) if setting in file_settings else guess_col(cols, *keywords)


c1, c2, c3 = st.columns(3)
with c1:
    ts_choice = st.selectbox("Timestamp column", ["(none / set interval manually)"] + cols,
                             index=0 if ts_guess is None else ts_guess + 1)
with c2:
    price_col = st.selectbox(
        "Price column ($/MWh)", cols, index=pick_col("price_column", "rtm", "lmp", "price"),
        help="Day-ahead and real-time are both valid dispatch signals — pick the one "
             "matching the strategy you're modeling. A day-ahead column clears hourly, "
             "so at sub-hourly resolution it steps rather than varies.")
with c3:
    carbon_col = st.selectbox("Carbon column", cols, index=pick_col("carbon_column", "moer", "carbon", "co2"))

dam_options = [NO_DAM] + [c for c in cols if c != price_col]
dam_col = st.selectbox(
    "Day-ahead price column ($/MWh, optional)", dam_options,
    index=dam_options.index(file_settings["day_ahead_price_column"])
    if file_settings.get("day_ahead_price_column") in dam_options
    else next((i for i, c in enumerate(dam_options)
                if i and any(k in str(c).lower() for k in ("dam", "day_ahead", "day-ahead"))), 0),
    help="Only used by the day-ahead plan + real-time dispatch method. The price column "
         "above must then be real-time; all revenue is settled on it.")

actual_col = st.selectbox(
    "Actual or proxy dispatch column — net MW, + = discharge (optional)",
    ["(none)"] + cols,
    index=next((i + 1 for i, c in enumerate(cols)
                if any(k in c.lower() for k in ("dispatch", "actual", "metered"))), 0),
    help="A metered/real net-dispatch series. Adds real revenue/CO2 to the comparison "
         "table and a real pattern to the carpet plots.",
)
proxy_mwh = None
if actual_col != "(none)" and st.checkbox(
        "This dispatch is from a different battery (proxy)", value=False,
        help="For a project that is not operating yet. The proxy's MW are scaled by energy "
             "capacity, which keeps its cycles per day. It should be in the same market."):
    proxy_mwh = st.number_input("Proxy battery's usable energy (MWh)", value=400.0,
                                min_value=0.01)
    ACT_BRIEF = "Proxy Dispatch (scaled)"

# Interval length
is_utc = False
irregular_concern = False  # only the "likely missing data" case feeds the data-quality note
if ts_choice != "(none / set interval manually)":
    ts, is_utc = parse_timestamps(df[ts_choice])
    dt_hours, n_irr, max_gap_h = infer_dt_hours(ts.values)
    st.caption(f"Inferred interval: **{dt_hours * 60:.1f} min** ({dt_hours:.4f} h) "
               f"from the median timestamp gap.")
    if is_utc:
        st.warning("This column is in **UTC**, so carpets and the x-axis will be in UTC hours — "
                   "rarely what you want for hour-of-day patterns. Upload local (or offset) "
                   "timestamps to get local-time plots.")
    if n_irr:
        # DST transitions in naive local time produce ~1-2 ~1-hour gaps/year -- benign.
        if n_irr <= 4 and max_gap_h <= 3.0:
            st.caption(f"{n_irr} irregular interval(s) (largest {max_gap_h * 60:.0f} min) — "
                       "consistent with daylight-saving transitions. The solver treats rows in "
                       "order at a uniform step, so the effect is negligible.")
        else:
            irregular_concern = True
            st.warning(f"{n_irr} irregular interval(s) ({100 * n_irr / (len(ts) - 1):.1f}% of rows; "
                       f"largest {max_gap_h * 60:.0f} min). The solver assumes a uniform step and "
                       "treats rows in order — this many gaps may indicate missing data.")
else:
    ts = pd.RangeIndex(len(df))
    dt_hours = st.number_input("Interval length (hours)", value=1.0, min_value=1e-3, step=0.25)

# Coerce to numeric (stray text -> NaN) and handle gaps: real LMP/MOER exports
# routinely have missing intervals, and the solver needs a gap-free finite series.
price_raw = pd.to_numeric(df[price_col], errors="coerce").to_numpy(dtype=float)
carbon_raw = pd.to_numeric(df[carbon_col], errors="coerce").to_numpy(dtype=float)
n_bad_p = int(np.sum(~np.isfinite(price_raw)))
n_bad_c = int(np.sum(~np.isfinite(carbon_raw)))
dam_raw = (None if dam_col == NO_DAM
           else pd.to_numeric(df[dam_col], errors="coerce").to_numpy(dtype=float))

if n_bad_p or n_bad_c:
    st.warning(f"Missing/non-numeric values found: **{n_bad_p}** in '{price_col}', "
               f"**{n_bad_c}** in '{carbon_col}'. The solver needs a gap-free series.")
    fix = st.radio("Handle them by:",
                   ["Linear-interpolate gaps", "Stop (I'll fix the file)"], horizontal=True)
    if fix.startswith("Stop"):
        st.stop()
    price = pd.Series(price_raw).interpolate(limit_direction="both").bfill().ffill().to_numpy()
    carbon = pd.Series(carbon_raw).interpolate(limit_direction="both").bfill().ffill().to_numpy()
    if not (np.all(np.isfinite(price)) and np.all(np.isfinite(carbon))):
        st.error("A selected column is entirely empty after coercion — pick a numeric column.")
        st.stop()
    st.caption(f"Filled {n_bad_p + n_bad_c} value(s) by linear interpolation.")
else:
    price, carbon = price_raw, carbon_raw

# Optional metered dispatch series (net MW, + = discharge).
actual_net = None
if actual_col != "(none)":
    actual_net = pd.to_numeric(df[actual_col], errors="coerce").to_numpy(dtype=float)
    n_bad_a = int(np.sum(~np.isfinite(actual_net)))
    if n_bad_a:
        actual_net = np.nan_to_num(actual_net, nan=0.0)
        st.caption(f"Actual dispatch: filled {n_bad_a} missing value(s) with 0 MW.")

# --------------------------------------------------------------------------- #
# Parameters (sidebar)
# --------------------------------------------------------------------------- #
has_ts = ts_choice != "(none / set interval manually)"
# Why the day-ahead method cannot run on this file, or None if it can.
rule_blocker = (
    "choose a day-ahead price column" if dam_raw is None
    else f"'{dam_col}' has {int(np.sum(~np.isfinite(dam_raw))):,} missing value(s)"
    if not np.isfinite(dam_raw).all()
    else "choose a timestamp column" if not has_ts
    else "timestamps must be local time, not UTC" if is_utc
    else "intervals must be one hour or shorter" if dt_hours > 1
    else None)
st.sidebar.header("Dispatch method")
method = st.sidebar.radio(
    "Dispatch Models A and B with", [METHOD_PF, METHOD_RULE],
    index=int(file_settings.get("dispatch_method") == "dam_rt" and rule_blocker is None),
    disabled=rule_blocker is not None, label_visibility="collapsed",
    help="Perfect foresight knows every future price: the most any battery could earn. "
         "Day-ahead plan + real-time dispatch only knows published day-ahead prices and "
         "the current real-time price and CO2 signal, so it is closer to real operation.")
if rule_blocker is not None:
    method = METHOD_PF
    st.sidebar.caption(f"To use **{METHOD_RULE}**: {rule_blocker}.")
use_rule = method == METHOD_RULE
if use_rule:
    st.sidebar.caption("Model C (CO2 only) stays perfect foresight, as the best possible "
                       "CO2 outcome.")

st.sidebar.header("Battery")
_chg = file_settings.get("power_mw", 100.0)
_dis = file_settings.get("power_discharge_mw", _chg)
_mwh = file_settings.get("energy_mwh", 400.0)
asymmetric = st.sidebar.checkbox("Different charge vs discharge power", value=_dis != _chg)
if asymmetric:
    power_mw = st.sidebar.number_input("Max charge power (MW)", value=_chg, min_value=0.01)
    power_discharge_mw = st.sidebar.number_input("Max discharge power (MW)", value=_dis, min_value=0.01)
else:
    power_mw = st.sidebar.number_input("Power (MW)", value=_chg, min_value=0.01)
    power_discharge_mw = None
energy_mwh = st.sidebar.number_input("Usable energy (MWh)", value=_mwh, min_value=0.01)
rte_pct = st.sidebar.slider("Round-trip efficiency (%)", 50.0, 100.0,
                            round(100 * file_settings.get("rte", 0.85), 1), step=0.5, format="%g")
soc_init_pct = st.sidebar.slider(
    "Initial SOC (% of energy)", 0.0, 100.0,
    round(100 * file_settings["soc_init_mwh"] / _mwh, 1) if "soc_init_mwh" in file_settings else 50.0,
    step=1.0, format="%g",
    help="Where the battery starts. Keep 'Force final SOC = initial SOC' on when "
         "this is above zero, or the run books revenue for the starting charge "
         "without ever having paid for it.")
soc_min_pct = st.sidebar.slider("Minimum SOC (% of energy)", 0.0, 100.0,
                                round(100 * file_settings.get("soc_min_mwh", 0.0) / _mwh, 1),
                                step=1.0, format="%g")
terminal_soc = st.sidebar.checkbox(
    "Force final SOC = initial SOC", value=file_settings.get("terminal_soc_locked", True),
    help="Prevents value inflation from draining the battery over the horizon. "
         "Measured on a year of CAISO data starting half full, turning this off "
         "overstates revenue by about 0.12% -- the starting charge gets sold and "
         "never bought. Starting empty there is nothing to inflate and it makes "
         "no difference.")
cycle_target = None
cycle_mode = CYCLE_BY_COST
if use_rule:
    cycle_mode = st.sidebar.radio(
        "Set cycling by",
        [CYCLE_BY_COST, CYCLE_BY_TARGET] + ([CYCLE_BY_COLUMN] if actual_net is not None else []),
        index=int("cycle_target_per_day" in file_settings),
        help="A target is met by finding the cycle cost at which Model A cycles that often. "
             "That cost also stands in for ancillary services, outages and forecast error, "
             "so do not read it as battery wear.")
if cycle_mode == CYCLE_BY_COST:
    # A cost in the file belongs to the file's method, so the other method keeps its default.
    _file_method = file_settings.get("dispatch_method")
    _cost = DEFAULT_CYCLE_COST[method]
    if _file_method is None or (_file_method == "dam_rt") == use_rule:
        _cost = file_settings.get("cycle_cost_per_mwh", _cost)
    cycle_cost = st.sidebar.number_input(
        "Cycle cost ($/MWh discharged)", value=_cost, min_value=0.0,
        step=1.0, key=f"cycle_cost_{method}_{source_name}_{_cost:g}",   # one field per method and file
        help="Throughput penalty. 0 = off (may over-cycle). The default makes the battery "
             "cycle about as often as real ones, so it covers more than wear."
             + ("" if use_rule else
                " Under perfect foresight a higher cost keeps only the best cycles, which "
                "can overstate the CO2 avoided by timing."))
elif cycle_mode == CYCLE_BY_TARGET:
    cycle_target = st.sidebar.number_input(
        "Target cycles per day (Model A)", value=file_settings.get("cycle_target_per_day", 0.75), min_value=0.05, max_value=5.0, step=0.05,
        help="Full cycles per day, averaged over the whole file. The 0.75 default is near "
             "the average of ERCOT batteries in January to October 2026 (NP3-965-ER).")
else:
    cycle_target = cycles_per_day(np.maximum(actual_net, 0.0), dt_hours,
                                  proxy_mwh or energy_mwh)
    st.sidebar.caption(f"'{actual_col}' averages **{cycle_target:.2f}** cycles per day.")
if proxy_mwh is not None:
    actual_net = actual_net * energy_mwh / proxy_mwh

st.sidebar.header("Carbon")
carbon_units = st.sidebar.selectbox("Carbon signal units", list(MASS_PER_TONNE.keys()),
                                    index=list(MASS_PER_TONNE).index(
                                        file_settings.get("carbon_units", "lbs/MWh")))
target_mode = st.sidebar.radio(
    "Set carbon aggressiveness by",
    [MODE_MARGINAL, MODE_AVERAGE, MODE_PCT],
    help="Three ways to say the same thing. Marginal cost is what the optimizer pays for "
         "the LAST tonne and is applied directly. The other two describe the outcome you "
         "want and are solved for, which costs extra solves.",
)
if target_mode == MODE_MARGINAL:
    carbon_price = st.sidebar.number_input(
        "Marginal abatement cost ($/tonne CO2)", value=file_settings.get("carbon_price_per_tonne", 50.0), min_value=0.0, step=5.0,
        help="What you are willing to pay for the most expensive tonne. Every tonne "
             "cheaper than this is abated too, so the average cost comes out lower.")
    target_value_in, target_kind = None, None
elif target_mode == MODE_AVERAGE:
    target_value_in = st.sidebar.number_input(
        "Average abatement cost ($/tonne CO2)", value=25.0, min_value=0.0, step=5.0,
        help="Total net revenue foregone divided by total tonnes abated -- the headline "
             "number. Solved for by searching over marginal cost.")
    carbon_price, target_kind = None, "average_cost"
else:
    target_value_in = st.sidebar.number_input(
        "Net revenue foregone (% of max)", value=5.0, min_value=0.0, max_value=100.0, step=1.0,
        help="How much of the price-only revenue, after cycle cost, you will give up. Bounded and monotone, "
             "so this is the most reliable of the three targets to hit.")
    carbon_price, target_kind = None, "pct_revenue_foregone"

st.sidebar.header("Analysis")
compute_curve = st.sidebar.checkbox(
    "Compute abatement curve", value=True,
    help="Section 4 runs extra solves (one per curve point) to trace revenue vs CO2. "
         "Uncheck to skip it for much faster runs on large datasets.")
n_points = st.sidebar.slider("Abatement-curve points", 4, 12, 10,
                             help="Carbon prices swept for the abatement curve. "
                                  "More points = smoother curve but more solves.")

soc_init = energy_mwh * soc_init_pct / 100.0
soc_min = energy_mwh * soc_min_pct / 100.0
if soc_init < soc_min:
    st.sidebar.error("Initial SOC is below minimum SOC.")
    st.stop()

# --------------------------------------------------------------------------- #
# Solve
# --------------------------------------------------------------------------- #
# Latch the run state: st.button is True only on the click's rerun, so any later
# widget interaction (e.g. a carpet radio) would otherwise re-hide the results.
if st.button("Run dispatch", type="primary"):
    st.session_state["has_run"] = True
if not st.session_state.get("has_run"):
    st.info("Set parameters in the sidebar and click **Run dispatch**.")
    st.stop()

# If the user specified an outcome rather than a marginal cost, find the carbon price
# that delivers it before running the three-scenario comparison.
#
# Inverting a target needs a carbon-price sweep, and the tradeoff curve IS that sweep,
# so it is computed ONCE here and handed to both. Running them separately would repeat
# nearly every solve: both sweeps are lam_max*linspace(0,1,n)**skew, which for
# different n share only their endpoints, so the cache cannot bridge them.
frontier = None
target_sol = None
battery_kw = dict(
    power_mw=power_mw, power_discharge_mw=power_discharge_mw, energy_mwh=energy_mwh,
    rte=rte_pct / 100.0, soc_init=soc_init, soc_min=soc_min, terminal_soc=terminal_soc,
)


def solve_ab(signal, **kw):
    """Solve Models A and B with the chosen dispatch method."""
    if not use_rule:
        return cached_solve(signal, **kw)
    return cached_rule(signal, price, dam_raw, ts, dt=kw["dt"], cycle_cost=kw["cycle_cost"],
                       **battery_kw)


if cycle_target is not None:
    if cycle_target <= 0:
        st.error(f"'{actual_col}' never discharges, so there is no cycling to match.")
        st.stop()
    with st.spinner("Finding the cycle cost for your target…"):
        cycle_cost, _cyc, _hit = cycle_cost_for_target(
            lambda cost: solve_ab(price, dt=dt_hours, cycle_cost=cost), cycle_target,
            dt=dt_hours, energy_mwh=energy_mwh)
    if _hit:
        st.success(f"Model A averages **{_cyc:.2f} cycles per day** at an effective cycle cost "
                   f"of **\\${cycle_cost:,.2f}/MWh** (target {cycle_target:.2f}).")
    else:
        st.warning(f"**Could not reach {cycle_target:.2f} cycles per day.** The closest is "
                   f"{_cyc:.2f}, at a cycle cost of \\${cycle_cost:,.2f}/MWh.")

sweep_kw = dict(
    power_mw=power_mw, power_discharge_mw=power_discharge_mw,
    energy_mwh=energy_mwh, rte=rte_pct / 100.0, carbon_units=carbon_units,
    soc_init=soc_init, soc_min=soc_min, cycle_cost=cycle_cost,
    terminal_soc=terminal_soc, mip_gap=solver_gap, time_limit=SOLVE_TIME_LIMIT,
    solve_fn=solve_ab,
)
if target_kind is not None:
    # With the curve switched off the sweep is still required, just coarser: it only
    # has to bracket the target, not draw smoothly.
    sweep_n = n_points if compute_curve else 6
    _f_prog = st.progress(0.0, text="Sweeping carbon prices…")
    try:
        frontier = abatement_frontier(
            price, carbon, dt_hours, n_points=sweep_n, **sweep_kw,
            _progress=lambda f, m: _f_prog.progress(min(f, 1.0), text=m),
        )
    except SolveFailedError as exc:
        _f_prog.empty()
        st.error(f"Solver failed: {exc}.")
        st.stop()
    _f_prog.empty()

    _t_prog = st.progress(0.0, text="Solving for your target…")
    try:
        target_sol = solve_for_target(
            price, carbon, dt_hours, target=target_value_in, target_kind=target_kind,
            frontier=frontier, **sweep_kw,
            _progress=lambda f, m: _t_prog.progress(min(f, 1.0), text=m),
        )
    except SolveFailedError as exc:
        _t_prog.empty()
        st.error(f"Solver failed: {exc}.")
        st.stop()
    _t_prog.empty()
    carbon_price = target_sol.carbon_price
    unit = "$/tonne" if target_kind == "average_cost" else "%"
    if target_sol.reached:
        st.success(
            f"Hit your target of {target_sol.target:,.1f} {unit} at a **marginal "
            f"abatement cost of ${carbon_price:,.0f}/tonne** "
            f"(achieved {target_sol.achieved:,.1f} {unit}, {target_sol.n_solves} solves)."
        )
    else:
        reach = (f"Achievable range is {target_sol.reachable_min:,.1f} to "
                 f"{target_sol.reachable_max:,.1f} {unit}."
                 if np.isfinite(target_sol.reachable_min) else "")
        st.warning(
            f"**Could not hit {target_sol.target:,.1f} {unit}.** {target_sol.note} {reach} "
            f"Showing the closest operating point instead: marginal abatement cost "
            f"${carbon_price:,.0f}/tonne, achieving "
            + ("no measurable abatement" if not np.isfinite(target_sol.achieved)
               else f"{target_sol.achieved:,.1f} {unit}") + "."
        )

_run_prog = st.progress(0.0, text="Solving dispatch…")
comp = run_comparison(
    price, carbon, dt_hours,
    power_mw=power_mw, power_discharge_mw=power_discharge_mw,
    energy_mwh=energy_mwh, rte=rte_pct / 100.0,
    carbon_price_per_tonne=carbon_price, carbon_units=carbon_units,
    soc_init=soc_init, soc_min=soc_min, cycle_cost=cycle_cost, terminal_soc=terminal_soc,
    mip_gap=solver_gap, time_limit=SOLVE_TIME_LIMIT, solve_fn=solve_ab,
    carbon_max_solve_fn=cached_solve,
    _progress=lambda f, m: _run_prog.progress(min(f, 1.0), text=m),
)
_run_prog.empty()

if not (comp.baseline.success and comp.carbon_aware.success):
    st.error(f"Solver failed. Baseline: {comp.baseline.status}. "
             f"Carbon-aware: {comp.carbon_aware.status}.")
    st.stop()
# In the day-ahead method, perfect foresight is the ceiling Model A is measured against.
pf_metrics = None
if use_rule:
    with st.spinner("Solving the perfect-foresight ceiling…"):
        _pf = cached_solve(price, dt=dt_hours, cycle_cost=cycle_cost, guard_simultaneous=True,
                           mip_gap=solver_gap, time_limit=SOLVE_TIME_LIMIT, **battery_kw)
    if _pf.success:
        pf_metrics = evaluate(_pf, price, comp.carbon_tonnes_per_mwh, dt_hours, energy_mwh,
                              cycle_cost)
    else:
        st.warning("The perfect-foresight ceiling did not solve, so it is left out and '% of "
                   f"max net revenue capture' is relative to Model A. Solver message: {_pf.status}.")
# Model C is only a reference, so A and B are still worth showing without it.
c_solved = comp.carbon_max.success
if not c_solved:
    st.warning(f"**{CMAX_BRIEF} did not solve**, so it is left out below and '% of max CO2 "
               f"capture' is unavailable. Models A and B are unaffected. "
               f"Solver message: {comp.carbon_max.status}.")

# --------------------------------------------------------------------------- #
# Headline
# --------------------------------------------------------------------------- #
st.subheader("2. Result")
st.caption(
    "**Model A (Baseline):** revenue-optimized on the LMP signal  ·  "
    "**Model B (Intervention):** carbon-aware, optimized on LMP + CO2  ·  "
    "**Model C (CO2 only):** optimal carbon outcome, for reference  ·  "
    f"**{ACT_BRIEF}:** "
    + ("another battery's dispatch, scaled to this one's energy" if proxy_mwh is not None
       else "metered series (if provided)")
)
if use_rule:
    st.caption(
        f"Models A and B use **{METHOD_RULE.lower()}**: they plan on '{dam_col}' and act on "
        "each real-time price as it arrives. Model B also acts on the current CO2 signal and "
        "plans on its average for that hour over the previous 7 days. Model C and the "
        "price-only ceiling use perfect foresight.")
# --------------------------------------------------------------------------- #
# Comparison table (scenarios as columns, metrics as rows)
# --------------------------------------------------------------------------- #
bm, cm, cmx = comp.baseline_metrics, comp.carbon_aware_metrics, comp.carbon_max_metrics
LOSS_ROW = "Induced by round-trip losses (tonnes CO2)"
TIMING_ROW = "Charge/discharge timing, negative = avoided (tonnes CO2)"
LOST_MWH_ROW = "Round-trip losses (MWh)"
NETREV_ROW = "Net revenue after cycle cost (&#36;)"
REVCAP_ROW = "% of max net revenue capture"   # denominator = max_rev (revenue-optimal)
CO2CAP_ROW = "% of max CO2 capture"       # denominator = Model C (carbon-optimal)
# (metric label, attribute, format) -- format gives 0 dp except cycles at 1 dp.
# &#36; = literal "$" (avoids Streamlit rendering $...$ as LaTeX inside the table HTML).
metric_specs = [
    ("Revenue from arbitrage (&#36;)", "revenue", "&#36;{:,.0f}"),
    ("Emissions change, negative = avoided (tonnes CO2)", "net_emissions_tonnes", "{:,.0f}"),
    ("Equivalent full cycles", "equiv_cycles", "{:,.1f}"),
    ("MWh discharged", "mwh_discharged", "{:,.0f}"),
    ("Simultaneous charge+discharge intervals", "simultaneous_intervals", "{:,.0f}"),
]
scenarios = [(A_BRIEF, bm), (B_BRIEF, cm)] + ([(CMAX_BRIEF, cmx)] if c_solved else [])
if pf_metrics is not None:
    scenarios.append((PF_BRIEF, pf_metrics))
if actual_net is not None:
    am = evaluate_actual(actual_net, price, carbon, dt_hours, energy_mwh, carbon_units,
                         cycle_cost=cycle_cost)
    scenarios.append((ACT_BRIEF, am))

max_av = comp.max_avoided_tonnes            # Model C avoids the most CO2
# Most a price-only battery can earn, net of cycle cost: Model A itself under perfect foresight.
max_rev = (pf_metrics or bm).net_revenue


def _co2_cap(m):
    return "n/a" if not c_solved or abs(max_av) < 1e-9 else f"{100 * (-m.net_emissions_tonnes) / max_av:,.0f}%"


def _rev_cap(m):
    return "n/a" if abs(max_rev) < 1e-9 else f"{100 * m.net_revenue / max_rev:,.0f}%"


names = [name for (name, _, _) in metric_specs]
# Pair each headline metric with its capture %: revenue -> % of max revenue,
# emissions -> % of max CO2.
row_index = [names[0], NETREV_ROW, REVCAP_ROW, names[1], LOSS_ROW, TIMING_ROW, CO2CAP_ROW,
             *names[2:4], LOST_MWH_ROW, *names[4:]]


def _tonnes(v):
    return "n/a" if np.isnan(v) else f"{v:,.0f}"


data = {}
for label, m in scenarios:
    col = {name: fmt.format(getattr(m, attr)) for (name, attr, fmt) in metric_specs}
    col[NETREV_ROW] = f"&#36;{m.net_revenue:,.0f}"
    col[REVCAP_ROW] = _rev_cap(m)
    col[CO2CAP_ROW] = _co2_cap(m)
    col[LOSS_ROW] = _tonnes(m.loss_emissions_tonnes)
    col[TIMING_ROW] = _tonnes(m.timing_emissions_tonnes)
    col[LOST_MWH_ROW] = _tonnes(m.mwh_charged - m.mwh_discharged)
    data[label] = col
table = pd.DataFrame(data).reindex(row_index)
table.columns.name = "Dispatch Scenario"
green_cols = [B_BRIEF]                          # highlight the intervention (Model B)
# itemization, cycles, MWh, simultaneous -> normal-weight labels
unbold = [LOSS_ROW, TIMING_ROW, LOST_MWH_ROW] + names[2:]
styler = (
    table.style
    .set_properties(subset=green_cols, **{"background-color": "#d1e49f"})
    .map_index(lambda v: "background-color: #d1e49f" if v in green_cols else "", axis="columns")
    .map_index(lambda v: "font-weight: normal" if v in unbold else "", axis="index")
    .set_table_styles([
        {"selector": "thead th", "props": [("text-align", "center"), ("padding", "6px 12px")]},
        {"selector": "tbody th", "props": [("text-align", "left"), ("padding", "6px 12px")]},
        {"selector": "td", "props": [("text-align", "center"), ("padding", "6px 12px")]},
    ])
)
st.markdown(styler.to_html(), unsafe_allow_html=True)

if abs(max_av) < 1e-9:
    st.caption("Model C avoids ~0 CO2 (carbon price is 0, or MOER varies too little to beat "
               "round-trip losses), so '% of max CO2 capture' is undefined.")

# B-vs-A highlights box (custom HTML so the light-green wash renders reliably; &#36; = literal
# "$" to avoid LaTeX; title= gives hover tooltips like st.metric's help).
ac = comp.abatement_cost_per_tonne
base_rev = comp.baseline_metrics.net_revenue
rev_pct = (100 * comp.revenue_foregone / base_rev) if abs(base_rev) > 1e-9 else float("nan")
ac_str = "N/A" if np.isnan(ac) else f"&#36;{ac:,.0f} / tonne"
co2_str = f"{comp.tonnes_abated:,.1f} tonnes"
rev_str = (f"&#36;{comp.revenue_foregone:,.0f}"
           + ("" if np.isnan(rev_pct) else f" ({rev_pct:.1f}%)"))


def _stat(label, value, tip):
    return (f"<div title='{tip}' style='flex:1; min-width:150px;'>"
            f"<div style='color:#434343; font-size:0.8rem;'>{label}</div>"
            f"<div style='font-size:1.7rem; font-weight:600; color:#000;'>{value}</div></div>")


marg_str = f"&#36;{carbon_price:,.0f} / tonne"
st.markdown(
    "<div style='background-color:#d1e49f; border:1px solid #83c341; border-radius:8px; "
    "padding:14px 18px; margin:10px 0;'>"
    "<div style='font-weight:700; margin-bottom:10px;'>Model B (Price+CO2) vs Model A "
    f"(Price-optimized) — modeled, {method[0].lower() + method[1:]}</div>"
    "<div style='display:flex; gap:28px; flex-wrap:wrap;'>"
    + _stat("Marginal abatement cost", marg_str,
            "What the optimizer pays for the last and most expensive tonne abated.")
    + _stat("Average abatement cost", ac_str,
            "Total net revenue foregone divided by total tonnes abated, across all abatement.")
    + _stat("CO2 abated", co2_str, "Model A net emissions minus Model B net emissions.")
    + _stat("Net revenue foregone (%)", rev_str,
            "Model A minus Model B revenue, both after cycle cost; percent is of Model A.")
    + "</div></div>",
    unsafe_allow_html=True,
)
st.caption(
    "**Marginal** is the cost of the last tonne; **average** is the cost across every "
    "tonne abated. Average sits below marginal because the cheaper tonnes are abated "
    "too — the two are not meant to match. Quote the average when reporting what "
    "carbon-aware operation cost; quote the marginal when comparing against a carbon "
    "price, an internal price on carbon, or the cost of buying abatement elsewhere."
)

# --------------------------------------------------------------------------- #
# CO2 itemization: round-trip losses vs charge/discharge timing
# --------------------------------------------------------------------------- #
def co2_split_figure(labels, loss, timing, title):
    """Losses and timing as bars either side of zero, with the net as a dot."""
    loss, timing = np.asarray(loss, dtype=float), np.asarray(timing, dtype=float)
    net = loss + timing
    # Badly timed dispatch makes this term positive, when "avoided" would be false.
    timing_name = ("Charge/discharge timing (below zero = avoided)" if np.any(timing > 0)
                   else "Avoided by charge/discharge timing")
    f = go.Figure()
    for name, vals, color in [("Induced by round-trip losses", loss, LOSS_COLOR),
                              (timing_name, timing, TIMING_COLOR)]:
        f.add_trace(go.Bar(x=labels, y=vals, name=name, marker_color=color, width=0.56,
                           text=[_tonnes(v) for v in vals], textposition="outside",
                           cliponaxis=False, textangle=0,
                           textfont=dict(color="#000000"),
                           hovertemplate="%{y:,.1f} t"))
    f.add_trace(go.Scatter(x=labels, y=net, name="Net", mode="markers",
                           marker=dict(size=13, color=NET_COLOR, line=dict(color=BG, width=2)),
                           hovertemplate="%{y:,.1f} t"))
    f.update_layout(barmode="relative", height=420, plot_bgcolor=BG, paper_bgcolor=BG,
                    title=title, hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
                    margin=dict(t=90, b=40))
    f.update_xaxes(type="category")
    # Headroom so the value labels outside the bars clear the legend and the x labels.
    hi = float(np.nanmax(np.maximum(loss, 0) + np.maximum(timing, 0), initial=0.0))
    lo = float(np.nanmin(np.minimum(loss, 0) + np.minimum(timing, 0), initial=0.0))
    pad = 0.12 * ((hi - lo) or 1.0)
    f.update_yaxes(title=dict(text="CO2 impact<br><sup>tonnes (below zero = avoided)</sup>",
                              standoff=16),
                   automargin=True, range=[lo - pad, hi + pad],
                   tickformat=",", gridcolor="#dcdcdc",
                   zeroline=True, zerolinecolor="#7a7a7a", zerolinewidth=2)
    return f


st.markdown("**Where the CO2 impact comes from**")
st.plotly_chart(
    co2_split_figure(
        [f"{label}<br>net {_tonnes(m.net_emissions_tonnes)} t" for label, m in scenarios],
        [m.loss_emissions_tonnes for _, m in scenarios],
        [m.timing_emissions_tonnes for _, m in scenarios],
        "CO2 induced by losses vs avoided by timing"),
    width="stretch")
st.caption(
    "**Losses** = charge-weighted MOER x (MWh charged - MWh discharged). "
    "**Timing** = (charge-weighted MOER - discharge-weighted MOER) x MWh discharged. "
    "The two sum to the net. A battery avoids CO2 overall only when timing outweighs losses."
)

# A missing losses bar has two very different causes; say which one applies.
for label, m in scenarios:
    if m.mwh_charged < 1e-3:
        st.info(f"**{label}** has no bars because the battery never charged. The carbon value "
                "of shifting energy, at the chosen abatement cost, does not cover the cycle "
                "cost and round-trip losses." if label != ACT_BRIEF else
                f"**{label}** has no bars because the series contains no charging.")
    elif round(m.loss_emissions_tonnes) == 0 and m.mwh_charged - m.mwh_discharged >= 1:
        charge_moer = (m.loss_emissions_tonnes / (m.mwh_charged - m.mwh_discharged)
                       * MASS_PER_TONNE[carbon_units])
        st.info(f"**{label}** shows no CO2 from losses because it charged when MOER was at or "
                f"near zero (average {charge_moer:,.0f} {carbon_units}). It still lost "
                f"{m.mwh_charged - m.mwh_discharged:,.0f} MWh round trip, but that energy "
                "carried almost no CO2.")

# Per-interval split for every dispatch, by calendar month when the data is long enough.
# The monthly chart and the CSV columns both come from here, so they always agree.
split_by_month = (ts_choice != "(none / set interval manually)"
                  and len(ts) * dt_hours / 24 >= MIN_MONTHLY_DAYS)
month = ts.dt.strftime("%Y-%m").to_numpy() if split_by_month else None
split_inputs = {
    "baseline": (A_BRIEF, comp.baseline.charge_mw, comp.baseline.discharge_mw),
    "carbon_aware": (B_BRIEF, comp.carbon_aware.charge_mw, comp.carbon_aware.discharge_mw),
    "carbon_max": (CMAX_BRIEF, comp.carbon_max.charge_mw, comp.carbon_max.discharge_mw),
}
if actual_net is not None:
    split_inputs["actual"] = (ACT_BRIEF, np.maximum(-actual_net, 0.0),
                              np.maximum(actual_net, 0.0))
co2_split = {
    key: split_emissions_by_interval(chg, dis, comp.carbon_tonnes_per_mwh, dt_hours, month)
    for key, (_, chg, dis) in split_inputs.items()}

if split_by_month:
    split_keys = [key for key in split_inputs if key != "carbon_max" or c_solved]
    split_choice = st.radio("Monthly breakdown for", split_keys, horizontal=True,
                            format_func=lambda key: split_inputs[key][0],
                            index=len(split_keys) - 1 if actual_net is not None else 0)
    loss_i, timing_i = co2_split[split_choice]
    months = sorted(set(month))
    monthly = [(np.sum(loss_i[month == k]), np.sum(timing_i[month == k])) for k in months]
    st.plotly_chart(
        co2_split_figure([pd.Timestamp(k + "-01").strftime("%b %Y") for k in months],
                         [v[0] for v in monthly], [v[1] for v in monthly],
                         f"CO2 impact by month, {split_inputs[split_choice][0]}"),
        width="stretch")
    undefined = [k for k, v in zip(months, monthly) if np.isnan(v[0])]
    if undefined:
        st.warning("No split shown for " + ", ".join(undefined)
                   + ": the battery discharged but never charged in that month.")
    st.caption("Each month uses its own average MOER and efficiency, so monthly losses and "
               "timing can sum to slightly different figures than the full-period table. The "
               "net always matches. "
               "The first and last months may be partial.")

# Data-quality tripwires
neg = int(np.sum(price < 0))
sim = bm.simultaneous_intervals + cm.simultaneous_intervals
notes = [f"{neg} negative-price interval(s) ({100 * neg / len(price):.1f}%)"]
if sim:
    notes.append(f":red[{sim} simultaneous charge+discharge interval(s) — check the guard]")
if irregular_concern:
    notes.append(":red[irregular timestamp gaps]")
st.caption("Data-quality: " + " · ".join(notes))

# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
x = ts if ts_choice != "(none / set interval manually)" else np.arange(len(df))

with st.expander("Signal chart y-axis limits (optional)"):
    st.caption("Tip: you can also drag on either y-axis in the chart to zoom, and double-click "
               "to reset. MOER (right) and LMP (left) auto-scale independently by default.")
    manual_y = st.checkbox("Set y-axis limits manually")
    if manual_y:
        yc1, yc2 = st.columns(2)
        l_lo = yc1.number_input("$/MWh axis min", value=float(np.floor(np.nanmin(price))))
        l_hi = yc1.number_input("$/MWh axis max", value=float(np.ceil(np.nanmax(price))))
        r_lo = yc2.number_input("MOER axis min", value=float(np.floor(np.nanmin(carbon))))
        r_hi = yc2.number_input("MOER axis max", value=float(np.ceil(np.nanmax(carbon))))

fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
    specs=[[{"secondary_y": True}], [{"secondary_y": False}], [{"secondary_y": False}]],
    subplot_titles=("Signal — A: LMP & B: LMP+CO2 ($/MWh, left) · MOER (lbs/MWh, right)",
                    "Net dispatch (MW, + = discharge)", "State of charge (%)"),
)
# Panel 1: A/B effective signal ($/MWh, left); MOER (lbs/MWh, right).
# One legend entry per series (legendgroup) so clicking toggles it across all panels.
fig.add_trace(go.Scatter(x=x, y=comp.price, name=A_SIG, legendgroup="A",
                         line=dict(color=BASELINE_COLOR)), row=1, col=1)
fig.add_trace(go.Scatter(x=x, y=comp.carbon_aware_signal, name=B_SIG, legendgroup="B",
                         line=dict(color=CARBON_COLOR)), row=1, col=1)
fig.add_trace(go.Scatter(x=x, y=carbon, name="MOER", legendgroup="MOER",
                         line=dict(color=MOER_COLOR, dash="dot")), row=1, col=1, secondary_y=True)
# Panel 2: net dispatch (A, B, and Actual if provided)
fig.add_trace(go.Scatter(x=x, y=comp.baseline.discharge_mw - comp.baseline.charge_mw,
                         name=A_SIG, legendgroup="A", showlegend=False,
                         line=dict(color=BASELINE_COLOR)), row=2, col=1)
fig.add_trace(go.Scatter(x=x, y=comp.carbon_aware.discharge_mw - comp.carbon_aware.charge_mw,
                         name=B_SIG, legendgroup="B", showlegend=False,
                         line=dict(color=CARBON_COLOR)), row=2, col=1)
if c_solved:
    fig.add_trace(go.Scatter(x=x, y=comp.carbon_max.discharge_mw - comp.carbon_max.charge_mw,
                             name=CMAX_BRIEF, legendgroup="C",
                             line=dict(color=MOER_COLOR)), row=2, col=1)
if actual_net is not None:
    fig.add_trace(go.Scatter(x=x, y=actual_net, name=ACT_BRIEF, legendgroup="Actual",
                             line=dict(color=ACTUAL_COLOR, dash="dash", width=2)), row=2, col=1)
# Panel 3: SOC as percent of usable energy
fig.add_trace(go.Scatter(x=x, y=comp.baseline.soc_mwh / energy_mwh * 100,
                         name=A_SIG, legendgroup="A", showlegend=False,
                         line=dict(color=BASELINE_COLOR)), row=3, col=1)
fig.add_trace(go.Scatter(x=x, y=comp.carbon_aware.soc_mwh / energy_mwh * 100,
                         name=B_SIG, legendgroup="B", showlegend=False,
                         line=dict(color=CARBON_COLOR)), row=3, col=1)
if c_solved:
    fig.add_trace(go.Scatter(x=x, y=comp.carbon_max.soc_mwh / energy_mwh * 100,
                             name=CMAX_BRIEF, legendgroup="C", showlegend=False,
                             line=dict(color=MOER_COLOR)), row=3, col=1)
fig.update_yaxes(title_text="$/MWh", row=1, col=1, secondary_y=False)
fig.update_yaxes(title_text="MOER (lbs/MWh)", row=1, col=1, secondary_y=True,
                 color=MOER_COLOR, showgrid=False)
fig.update_yaxes(title_text="MW", row=2, col=1)
fig.update_yaxes(title_text="SOC (%)", range=[0, 100], row=3, col=1)
if manual_y:
    fig.update_yaxes(range=[l_lo, l_hi], row=1, col=1, secondary_y=False)
    fig.update_yaxes(range=[r_lo, r_hi], row=1, col=1, secondary_y=True)
fig.update_layout(height=790, plot_bgcolor=BG, paper_bgcolor=BG,
                  legend=dict(orientation="h", yanchor="bottom", y=1.10,
                              xanchor="center", x=0.5),
                  margin=dict(t=100, b=40))
st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------- #
# Signal alignment
# --------------------------------------------------------------------------- #
align = signal_alignment(comp.price, comp.carbon_tonnes_per_mwh, dispatch=comp.baseline)

st.subheader("3. Signal alignment")
g1, g2 = st.columns(2)
g1.metric("LMP vs MOER alignment (Spearman)", f"{align['spearman']:+.2f}",
          help="Rank correlation of price vs carbon. Positive = cheap hours are also "
               "clean hours, so price-only dispatch incidentally abates carbon. Rank "
               "(not Pearson) because dispatch is about ordering and it resists price spikes.")
g2.metric("Alignment in used hours", "n/a" if np.isnan(align["spearman_active"])
          else f"{align['spearman_active']:+.2f}",
          help="Spearman restricted to the intervals the battery actually charges/discharges "
               "-- the alignment it experiences. Tails matter more than the whole distribution.")

# MOER bifurcates (~0 during renewable curtailment vs high on fossil margin), so a raw
# scatter just shows horizontal bands. These three views instead show whether
# low/negative prices coincide with MOER~0.
low_thresh = 0.1 * np.nanmax(carbon)
low_moer = carbon <= low_thresh
t_dens, t_bar, t_dist, t_scat, t_high = st.tabs(
    ["2D density", "Curtailment by price bucket", "MOER by price sign", "Scatter",
     "High-MOER regime"])

with t_scat:
    b0 = comp.baseline
    is_c, is_d = b0.charge_mw > 1e-6, b0.discharge_mw > 1e-6
    is_i = ~(is_c | is_d)
    sc = go.Figure()
    sc.add_trace(go.Scatter(x=price[is_i], y=carbon[is_i], mode="markers", name="Idle",
                            marker=dict(size=4, color="#cccccc", opacity=0.25)))
    sc.add_trace(go.Scatter(x=price[is_c], y=carbon[is_c], mode="markers",
                            name="A charges (cheap hrs)",
                            marker=dict(size=7, color="#aadee8", opacity=0.45)))
    sc.add_trace(go.Scatter(x=price[is_d], y=carbon[is_d], mode="markers",
                            name="A discharges (expensive hrs)",
                            marker=dict(size=7, color="#83c341", opacity=0.45)))
    sc.update_layout(height=400, plot_bgcolor=BG, paper_bgcolor=BG,
                     xaxis_title="Price ($/MWh)", yaxis_title=f"MOER ({carbon_units})",
                     legend=dict(orientation="h", y=-0.2), margin=dict(t=30, b=40),
                     title=f"Colored by what Model A does · Spearman {align['spearman']:+.2f}")
    st.plotly_chart(sc, width="stretch")
    st.caption("Each interval, colored by what Model A (price-only) does. Strong alignment puts "
               "charge points (cheap) low on the MOER axis and discharge points (expensive) high.")

with t_bar:
    edges = [-np.inf, 0, 20, 40, 60, 80, 100, np.inf]
    labels = ["<0", "0-20", "20-40", "40-60", "60-80", "80-100", ">100"]
    buckets = pd.cut(price, bins=edges, labels=labels)
    grp = pd.Series(low_moer).groupby(buckets, observed=False)
    pct = (grp.mean() * 100).reindex(labels)
    counts = grp.size().reindex(labels)
    fb = go.Figure(go.Bar(x=labels, y=pct.values, marker_color=CARBON_COLOR,
                          customdata=counts.values,
                          hovertemplate="%{x} $/MWh<br>%{y:.0f}% curtailment"
                                        "<br>%{customdata} intervals<extra></extra>"))
    fb.update_layout(height=380, plot_bgcolor=BG, paper_bgcolor=BG, margin=dict(t=30, b=40),
                     xaxis_title="Price bucket ($/MWh)",
                     yaxis_title=f"% of intervals with MOER <= {low_thresh:,.0f} {carbon_units}")
    st.plotly_chart(fb, width="stretch")
    st.caption(f"Share of intervals in each price bucket where MOER is near zero "
               f"(<= {low_thresh:,.0f} {carbon_units}, ~10% of max = renewable curtailment). "
               "A tall left bar means cheap/negative prices are when the grid is cleanest.")

with t_dens:
    ybin = float(np.nanmax(carbon)) / 25 if np.nanmax(carbon) > 0 else 50.0
    fd = go.Figure(go.Histogram2d(x=price, y=carbon, colorscale="Blues",
                                  xbins=dict(start=-20, end=100, size=5),
                                  ybins=dict(size=ybin), colorbar=dict(title="intervals")))
    fd.update_layout(height=400, plot_bgcolor=BG, paper_bgcolor=BG, margin=dict(t=30, b=40),
                     xaxis=dict(title="Price ($/MWh)", range=[-20, 100]),
                     yaxis_title=f"MOER ({carbon_units})")
    st.plotly_chart(fd, width="stretch")
    st.caption("Density of intervals in the -\\$20 to \\$100 window (where most hours sit), "
               "5 \\$/MWh bins. Look for a dense cell at low/negative price + near-zero MOER "
               "(curtailment).")

with t_dist:
    neg_mask = price < 0
    cmax = float(np.nanmax(carbon))
    xb = dict(start=0.0, end=(np.floor(cmax / 20) + 1) * 20, size=20)  # aligned 20-unit bins
    fh = go.Figure()
    fh.add_trace(go.Histogram(x=carbon[neg_mask], histnorm="probability", name="price < 0",
                              marker_color=CARBON_COLOR, opacity=0.6, xbins=xb))
    fh.add_trace(go.Histogram(x=carbon[~neg_mask], histnorm="probability", name="price >= 0",
                              marker_color=BASELINE_COLOR, opacity=0.6, xbins=xb))
    fh.update_layout(height=400, plot_bgcolor=BG, paper_bgcolor=BG, barmode="overlay",
                     margin=dict(t=30, b=40), legend=dict(orientation="h", y=1.05),
                     xaxis_title=f"MOER ({carbon_units})", yaxis_title="probability")
    st.plotly_chart(fh, width="stretch")
    st.caption("MOER distribution split by price sign (aligned 20-unit bins). A tall near-zero "
               "spike for the **price < 0** series means negative prices coincide with "
               "curtailment (MOER~0).")

with t_high:
    hi_thresh = 0.5 * np.nanmax(carbon)
    hi = carbon >= hi_thresh
    if int(hi.sum()) > 3:
        a_hi = signal_alignment(price[hi], carbon[hi])
        sh = go.Figure(go.Scatter(x=price[hi], y=carbon[hi], mode="markers",
                                  marker=dict(size=6, color=MOER_COLOR, opacity=0.4)))
        sh.update_layout(height=400, plot_bgcolor=BG, paper_bgcolor=BG, margin=dict(t=40, b=40),
                         xaxis_title="Price ($/MWh)", yaxis_title=f"MOER ({carbon_units})",
                         title=f"MOER >= {hi_thresh:,.0f} {carbon_units} only · "
                               f"Spearman {a_hi['spearman']:+.2f}, Pearson {a_hi['pearson']:+.2f}")
        st.plotly_chart(sh, width="stretch")
        st.caption("Within the fossil-margin regime (high MOER) only, does price track MOER? A "
                   "positive correlation here means that when the grid has fossil on the margin, "
                   "more expensive hours are also dirtier, in that case price-following would "
                   "avoid carbon.")
    else:
        st.caption(f"Not enough intervals with MOER >= {hi_thresh:,.0f} {carbon_units} "
                   "to show a correlation.")

# --------------------------------------------------------------------------- #
# Abatement cost curve — placeholder here; filled at the END of the script so the
# rest of the page paints first (the curve runs one extra solve per point).
# --------------------------------------------------------------------------- #
st.subheader("4. Revenue vs CO2 tradeoff")
curve_slot = st.empty()
if compute_curve and frontier is None:
    curve_slot.caption("Computing the abatement curve — the rest of the page loads first…")
elif not compute_curve:
    curve_slot.info("Abatement curve disabled — enable **Compute abatement curve** in the sidebar.")

# --------------------------------------------------------------------------- #
# Carpet plots (day x hour-of-day)
# --------------------------------------------------------------------------- #
st.subheader("5. Dispatch & signal patterns")
if not has_ts:
    st.caption("Upload data with a timestamp column to see day x hour-of-day carpet plots.")
else:
    tsi = ts  # already parsed robustly above (reuse; don't re-parse and risk a crash)

    def carpet(values):
        d = pd.DataFrame({"date": tsi.dt.normalize(), "hour": tsi.dt.hour, "v": values})
        return d.pivot_table(index="hour", columns="date", values="v", aggfunc="mean")

    base_net = comp.baseline.discharge_mw - comp.baseline.charge_mw
    ca_net = comp.carbon_aware.discharge_mw - comp.carbon_aware.charge_mw
    cmax_net = comp.carbon_max.discharge_mw - comp.carbon_max.charge_mw

    disp_opts = [A_BRIEF, B_BRIEF, CMAX_BRIEF, "Difference (B - A)"]
    disp_map = {A_BRIEF: base_net, B_BRIEF: ca_net, CMAX_BRIEF: cmax_net,
                "Difference (B - A)": ca_net - base_net}
    if not c_solved:
        disp_opts.remove(CMAX_BRIEF)
    if actual_net is not None:
        disp_opts.insert(disp_opts.index("Difference (B - A)"), ACT_BRIEF)
        disp_map[ACT_BRIEF] = actual_net
        disp_opts += ["Difference (Actual - A)", "Difference (Actual - B)"]
        disp_map["Difference (Actual - A)"] = actual_net - base_net
        disp_map["Difference (Actual - B)"] = actual_net - ca_net

    cc1, cc2 = st.columns(2)
    disp_choice = cc1.radio("Dispatch (MW, + = discharge)", disp_opts)
    sig_choice = cc2.radio("Signal", [A_SIG, B_SIG, C_SIG])

    disp_vals = disp_map[disp_choice]
    sig_vals = {A_SIG: price, B_SIG: comp.carbon_aware_signal, C_SIG: carbon}[sig_choice]

    # WattTime palette; MOER uses a deliberate clean->dirty green/yellow/coal ramp.
    disp_scale = [[0.0, "#aadee8"], [0.5, ZERO_COLOR], [1.0, "#83c341"]]  # charge->discharge
    moer_scale = [[0.0, "#83c341"], [0.5, "#fbd20b"], [1.0, "#cc4125"]]   # clean->dirty
    money_scale = [[0.0, "#dbf0f2"], [1.0, "#434343"]]

    disp_pv, sig_pv = carpet(disp_vals), carpet(sig_vals)

    # Dispatch: normalize each side to its own max so charging isn't washed out when
    # charge/discharge ranges are asymmetric (e.g. 17 vs 58 MW). Ticks/hover show true MW.
    z = disp_pv.values
    pos_max = np.nanmax(z) if np.nanmax(z) > 0 else 1e-9
    neg_max = -np.nanmin(z) if np.nanmin(z) < 0 else 1e-9
    znorm = np.where(z >= 0, z / pos_max, z / neg_max)
    disp_ticktext = [f"{-neg_max:,.0f}", f"{-neg_max / 2:,.0f}", "0",
                     f"{pos_max / 2:,.0f}", f"{pos_max:,.0f}"]

    # Signal: money color scale spans the 5th-95th percentile (same rule for both A
    # and B) so a few extreme prices don't drown the rest; MOER keeps its full ramp.
    if sig_choice == C_SIG:
        sig_scale, sig_unit, sig_zmin, sig_zmax = moer_scale, carbon_units, None, None
    else:
        sig_scale, sig_unit = money_scale, "$/MWh"
        sig_zmin = float(np.nanpercentile(sig_pv.values, 5))
        sig_zmax = float(np.nanpercentile(sig_pv.values, 95))

    cfig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                         subplot_titles=(f"Dispatch — {disp_choice}", f"Signal — {sig_choice}"))
    cfig.add_trace(go.Heatmap(z=znorm, x=disp_pv.columns.astype(str), y=disp_pv.index,
                              colorscale=disp_scale, zmin=-1, zmax=1, customdata=z,
                              colorbar=dict(title="MW", len=0.45, y=0.79,
                                            tickvals=[-1, -0.5, 0, 0.5, 1], ticktext=disp_ticktext),
                              hovertemplate="hour %{y}<br>%{x}<br>%{customdata:.1f} MW<extra></extra>"),
                   row=1, col=1)
    cfig.add_trace(go.Heatmap(z=sig_pv.values, x=sig_pv.columns.astype(str), y=sig_pv.index,
                              colorscale=sig_scale, zmin=sig_zmin, zmax=sig_zmax,
                              colorbar=dict(title=sig_unit, len=0.45, y=0.21)), row=2, col=1)
    cfig.update_layout(height=620, plot_bgcolor=BG, paper_bgcolor=BG, margin=dict(t=40, b=30))
    cfig.update_yaxes(title="hour of day", autorange="reversed")
    st.plotly_chart(cfig, width="stretch")
    st.caption("Discharge (green) vs charge (blue). The dispatch scale is normalized **per side**, "
               "so charge and discharge color intensity are not on the same MW scale — read the "
               "colorbar/hover for magnitudes. Price color spans the 5th-95th percentile so extreme "
               "intervals don't wash out the rest. Sub-hourly data is averaged into hourly cells.")

# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
out = pd.DataFrame({
    "timestamp": ts if ts_choice != "(none / set interval manually)" else np.arange(len(df)),
    "price": comp.price,
    "carbon_tonnes_per_mwh": comp.carbon_tonnes_per_mwh,
    "baseline_charge_mw": comp.baseline.charge_mw,
    "baseline_discharge_mw": comp.baseline.discharge_mw,
    "baseline_soc_mwh": comp.baseline.soc_mwh,
    "carbon_aware_charge_mw": comp.carbon_aware.charge_mw,
    "carbon_aware_discharge_mw": comp.carbon_aware.discharge_mw,
    "carbon_aware_soc_mwh": comp.carbon_aware.soc_mwh,
    "carbon_max_charge_mw": comp.carbon_max.charge_mw,
    "carbon_max_discharge_mw": comp.carbon_max.discharge_mw,
    "carbon_max_soc_mwh": comp.carbon_max.soc_mwh,
})
if actual_net is not None:
    out["actual_net_mw"] = actual_net
for _key, (_loss, _timing) in co2_split.items():
    out[f"{_key}_loss_co2_tonnes"] = _loss
    out[f"{_key}_timing_co2_tonnes"] = _timing

# Provenance as a comment header rather than repeated columns: a downloaded file
# gets forwarded, and without this nothing in it says which market or carbon price
# produced it -- and the answer moves the abatement cost by multiples, not percents.
# Read back with pd.read_csv(path, comment="#"); without that argument pandas takes
# the first '#' line as the header, so the hint is written into the file itself.
_chunked = len(comp.price) > CHUNK_THRESHOLD_INTERVALS
meta = [
    ("generated_utc", pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")),
    ("source_file", source_name),
    ("price_column", price_col),
    ("dispatch_method", method),
    ("day_ahead_price_column", dam_col if use_rule else "(not used)"),
    ("carbon_column", carbon_col),
    ("carbon_units", carbon_units),
    ("actual_dispatch_column", actual_col if actual_net is not None else "(none)"),
    ("dispatch_column_is_proxy", proxy_mwh is not None),
    ("proxy_energy_mwh", "n/a" if proxy_mwh is None else f"{proxy_mwh:g}"),
    ("intervals", len(comp.price)),
    ("interval_hours", f"{dt_hours:.8g}"),
    ("input_mode", target_mode),
    ("input_target", "n/a" if target_sol is None else f"{target_sol.target:g}"),
    ("input_target_reached", "n/a" if target_sol is None else target_sol.reached),
    ("carbon_price_per_tonne", f"{carbon_price:g}"),
    ("power_mw", f"{power_mw:g}"),
    ("power_discharge_mw", f"{power_mw if power_discharge_mw is None else power_discharge_mw:g}"),
    ("energy_mwh", f"{energy_mwh:g}"),
    ("rte", f"{rte_pct / 100.0:g}"),
    ("soc_init_mwh", f"{soc_init:g}"),
    ("soc_min_mwh", f"{soc_min:g}"),
    ("cycle_cost_per_mwh", f"{cycle_cost:g}"),
    ("cycle_target_per_day", "n/a" if cycle_target is None else f"{cycle_target:.4f}"),
    ("terminal_soc_locked", terminal_soc),
    ("chunking", f"{CHUNK_DAYS}d chunks, {CHUNK_OVERLAP_DAYS}d overlap"
                 if _chunked else "none (solved whole)"),
    ("co2_split_columns_basis", "calendar month" if split_by_month else "full period"),
    ("mip_gap", solver_gap),
    ("solve_time_limit_s", SOLVE_TIME_LIMIT),
    ("carbon_max_solved", c_solved),
    ("result_marginal_abatement_cost_per_tonne", f"{carbon_price:g}"),
    ("result_average_abatement_cost_per_tonne",
     "n/a" if np.isnan(comp.abatement_cost_per_tonne)
     else f"{comp.abatement_cost_per_tonne:.4f}"),
    ("result_baseline_cycles_per_day",
     f"{cycles_per_day(comp.baseline.discharge_mw, dt_hours, energy_mwh):.4f}"),
    ("result_perfect_foresight_net_revenue",
     "n/a" if pf_metrics is None else f"{pf_metrics.net_revenue:.2f}"),
    ("result_tonnes_abated", f"{comp.tonnes_abated:.4f}"),
    ("result_net_revenue_foregone", f"{comp.revenue_foregone:.2f}"),
]
for _key, _m in [("baseline", bm), ("carbon_aware", cm), ("carbon_max", cmx)] + (
        [("actual", am)] if actual_net is not None else []):
    meta += [
        (f"result_{_key}_full_period_net_co2_tonnes", f"{_m.net_emissions_tonnes:.4f}"),
        (f"result_{_key}_full_period_loss_co2_tonnes", f"{_m.loss_emissions_tonnes:.4f}"),
        (f"result_{_key}_full_period_timing_co2_tonnes", f"{_m.timing_emissions_tonnes:.4f}"),
    ]
header = "".join(f"# {k}: {v}\n" for k, v in meta)
header += "# read with: pandas.read_csv(path, comment='#')\n"

buf = io.StringIO()
out.to_csv(buf, index=False)
st.download_button("Download dispatch CSV", header + buf.getvalue(),
                   file_name=f"{source_name}_dispatch_results_"
                             f"{pd.Timestamp.utcnow().strftime('%Y%m%dT%H%M%SZ')}.csv",
                   mime="text/csv")
st.caption(
    ("Includes all three modelled dispatches" if c_solved else
     f"Includes the modelled dispatches ({CMAX_BRIEF} columns are blank because it did not solve)")
    + (" and the metered series" if actual_net is not None else "")
    + ", each with two CO2 columns: induced by round-trip losses, and charge/discharge "
      "timing (negative = avoided). They sum to the net, and by month to the monthly chart "
      "when one is shown"
    + f". Run parameters are written as `#` comment lines at the top — read the file "
      f"with `pandas.read_csv(path, comment='#')`."
)

# --------------------------------------------------------------------------- #
# Deferred: compute the abatement curve LAST and fill the section-4 placeholder,
# so everything above renders first. Skipped entirely if the checkbox is off.
# --------------------------------------------------------------------------- #
if compute_curve:
    with curve_slot.container():
        if frontier is not None:
            # Already paid for above, to invert the target. Nothing more to solve.
            fr = frontier
        else:
            _cur_prog = st.progress(0.0, text="Computing abatement curve…")
            try:
                fr = abatement_frontier(
                    price, carbon, dt_hours, n_points=n_points, **sweep_kw,
                    _progress=lambda f, m: _cur_prog.progress(min(f, 1.0), text=m))
            except SolveFailedError as exc:
                _cur_prog.empty()
                st.error(f"Tradeoff curve unavailable: {exc}.")
                st.stop()
            _cur_prog.empty()
        solved = fr.solved
        n_skipped = int(np.sum(~solved))
        if n_skipped and solved.any():
            st.warning(
                f"{n_skipped} of {len(solved)} curve points did not solve and are left out."
                + ("" if solved[-1] else
                   " The highest carbon price is one of them, so the most CO2 this battery "
                   "can avoid may be understated and '% of optimal CO2' overstated."))
        if not solved.any():
            st.error("Tradeoff curve unavailable: none of its points solved.")
        elif not (abs(fr.baseline_revenue) > 1e-9 and abs(fr.max_avoided_tonnes) > 1e-9):
            st.caption("Tradeoff curve unavailable: this scenario has ~zero max revenue or ~zero "
                       "avoidable CO2, so the percentages are undefined.")
        else:
            # x = REALIZED abatement cost = net revenue foregone / tonnes abated (same as the
            # headline metric). x=0 is the Model A (price-only) endpoint.
            # Failed points are dropped first: NaN > 1e-9 is False, so np.where would put
            # them at $0/tonne.
            abated, foregone = fr.tonnes_abated[solved], fr.revenue_foregone[solved]
            with np.errstate(divide="ignore", invalid="ignore"):
                realized_cost = np.where(abated > 1e-9, foregone / abated, 0.0)
            y_rev = 100 * fr.revenue[solved] / fr.baseline_revenue
            y_co2 = 100 * fr.avoided_tonnes[solved] / fr.max_avoided_tonnes
            order = np.argsort(realized_cost)
            xr, y_rev, y_co2 = realized_cost[order], y_rev[order], y_co2[order]

            fig_mac = make_subplots(specs=[[{"secondary_y": True}]])
            fig_mac.add_trace(go.Scatter(x=xr, y=y_rev, name="% of max net revenue",
                                         mode="lines+markers", line=dict(color=BASELINE_COLOR),
                                         hovertemplate="net revenue %{y:.1f}%<br>$%{x:.1f}/t<extra></extra>"),
                              secondary_y=False)
            fig_mac.add_trace(go.Scatter(x=xr, y=y_co2, name="% of optimal CO2",
                                         mode="lines+markers", line=dict(color=CARBON_COLOR),
                                         hovertemplate="CO2 %{y:.1f}%<br>$%{x:.1f}/t<extra></extra>"),
                              secondary_y=True)
            fig_mac.add_vline(x=0, line=dict(color=BASELINE_COLOR, dash="dot"),
                              annotation_text="A: LMP ($0/t)", annotation_position="top left")
            cur = comp.abatement_cost_per_tonne
            if not np.isnan(cur):
                fig_mac.add_vline(x=cur, line=dict(color=PRICE_COLOR, dash="dot"),
                                  annotation_text=f"B: LMP+CO2 (${cur:,.0f}/t)", annotation_position="top")

            allv = np.concatenate([y_rev, y_co2])
            lo = min(0.0, np.floor(np.nanmin(allv) / 25) * 25)
            hi = max(100.0, np.ceil(np.nanmax(allv) / 25) * 25)
            fig_mac.update_xaxes(
                title_text="Average abatement cost<br><sub>net revenue foregone per tonne "
                           "of CO2 abated ($/tonne)</sub>")
            fig_mac.update_yaxes(title_text="% of max net revenue", secondary_y=False, range=[lo, hi],
                                 dtick=25, color=BASELINE_COLOR,
                                 tickfont=dict(color=BASELINE_COLOR), title_font=dict(color=BASELINE_COLOR))
            fig_mac.update_yaxes(title_text="% of optimal CO2", secondary_y=True, range=[lo, hi],
                                 dtick=25, showgrid=False, color=CARBON_COLOR,
                                 tickfont=dict(color=CARBON_COLOR), title_font=dict(color=CARBON_COLOR))
            fig_mac.update_layout(height=420, plot_bgcolor=BG, paper_bgcolor=BG,
                                  legend=dict(orientation="h", y=-0.2), margin=dict(t=40, b=40))
            st.plotly_chart(fig_mac, width="stretch")
            st.caption(
                "Average abatement cost is revenue foregone (after cycle cost) / tonnes abated, across all "
                "abatement — lower than the marginal cost that produced it, because the "
                "cheaper tonnes are included. Dotted lines mark the price-optimized "
                "(\\$0/t) and price+CO2 co-optimized operating points."
            )
