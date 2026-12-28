# Battery Dispatch Solver

A lightweight, open-source, perfect-foresight battery dispatch tool — a simple
alternative to EPRI [DER-VET / StorageVET](https://www.der-vet.com/) for the
single-service arbitrage case.

You give it battery parameters (MW, MWh, round-trip efficiency) and a per-MWh
signal timeseries; it returns the optimal dispatch over that horizon. Its
distinguishing feature is **three dispatches in one run**, so you can bracket the
carbon-vs-cost tradeoff of a battery:

| | Optimized against | Answers |
|---|---|---|
| **A — Price Optimized** | price only (usually LMP, $/MWh) | most revenue achievable |
| **B — Price + CO2** | price *and* carbon, co-optimized | the carbon-aware operating point |
| **C — CO2 only** | carbon only | most CO2 avoidable, at any cost |

A and C are the two endpoints; B sits between them. Every dispatch is scored
against *both* real signals, so a carbon-aware run still reports real dollars.

The headline output is the **realized marginal abatement cost** — dollars of
arbitrage revenue foregone per tonne of CO2 abated, B against A. That number, not
the carbon price you dial in, is what tells you whether carbon-aware operation is
worth it.

The carbon signal is usually CO2 MOER (lbs/MWh), but the tool is signal-agnostic:
any $/MWh price column and any mass/MWh carbon column will work, including a
pre-combined MOER+MBER prepared upstream.

## Quick start

```bash
# With pixi (recommended on Windows):
pixi install
pixi run test        # sanity tests
pixi run streamlit run app.py --server.headless true

# Or with a plain venv:
pip install -r requirements.txt
pytest test_solver.py
streamlit run app.py --server.headless true
```

`--server.headless true` skips Streamlit's first-run email prompt, which otherwise
blocks startup when there is no interactive terminal attached. It also binds all
network interfaces, so the app is reachable from other machines on the same
network — not only `localhost`. Drop the flag if you want localhost only and have
a terminal to answer the prompt at, or create a `~/.streamlit/credentials.toml`
containing `[general]` and `email = ""` to silence the prompt permanently.

In the app: upload a CSV (or click **Load synthetic demo**), pick the timestamp /
price / carbon columns, set battery parameters and a carbon price in the sidebar,
and click **Run dispatch**.

### Input CSV format

One row per interval, with a price column and a carbon column. A timestamp column
is optional (used to infer the interval length; otherwise set it manually).
`sample_signals_week.csv` is a synthetic hourly week you can upload as a template:

```
timestamp,lmp,moer
2026-01-05 00:00:00,29.14,1041.2
2026-01-05 01:00:00,24.87,1008.6
...
```

An optional fourth column holding a **metered net-dispatch series** (net MW,
positive = discharge) can be selected in the UI. It is scored with the same
accounting as the modeled scenarios, adding an "Actual Dispatch" column to the
results table and a real-world pattern to the carpet plots.

Timestamps are parsed to a local wall clock: any UTC offset is stripped rather
than converted, so hour-of-day plots read as written. A genuinely-UTC column is
detected and flagged, because its wall clock is not local time. Missing or
non-numeric values are reported with a count and can be linear-interpolated.
Irregular intervals are quantified, and a DST-sized handful is distinguished from
the many-gaps case that usually means missing data.

## Formulation

MILP solved with HiGHS via `scipy.optimize.milp`. Per interval `t` of length `dt`
hours, with `eta = sqrt(rte)`:

```
variables : charge c_t (MW), discharge d_t (MW), soc_t (MWh)
0 <= c_t <= power_mw ; 0 <= d_t <= power_discharge_mw
soc_t = soc_{t-1} + eta*c_t*dt - d_t*dt/eta       (soc_{-1} := soc_init)
soc_min <= soc_t <= energy_mwh
optional  : soc_last = soc_init                    (terminal-SOC lock)
objective : max  sum(signal_t*(d_t - c_t)*dt)  -  cycle_cost*sum(d_t*dt)
```

Charge and discharge power limits can be set independently; leave them equal for a
symmetric battery.

### The three scenarios

All three are the *same solver* fed a different **effective signal**:

```
A: price only   : signal_t = price_t
B: price+carbon : signal_t = price_t + lambda * carbon_t
C: carbon only  : signal_t =            lambda * carbon_t

lambda [$/tonne] = carbon_price / mass_per_tonne
                   (2204.62 lb/tonne for lbs/MWh MOER; 1000 for kg/MWh)
```

Discharging displaces grid emissions (`+carbon_t*d_t`); charging causes them
(`-carbon_t*c_t`), so net avoided emissions `= carbon_t*(d_t - c_t)*dt`, symmetric
with the price term. Round-trip losses are respected automatically — the optimizer
only charges when the price/MOER differential pays for the loss.

Scenario C uses the **dollarized** carbon signal (`lambda * carbon_t`, in $/MWh)
rather than raw tonnes. This matters: a raw-tonnes signal would be
unit-incompatible with the $/MWh `cycle_cost`, and zeroing the cycle cost to
compensate would let C over-cycle and overstate how much CO2 is really avoidable.

Because the input carbon price is somewhat arbitrary (it does not map 1:1 to
revenue foregone), the tool reports the **realized** abatement cost from the two
dispatches:

```
abatement_cost = (baseline_net_revenue - carbon_aware_net_revenue)
                 / (baseline_emissions - carbon_aware_emissions)
```

Net revenue is market revenue minus `cycle_cost` times MWh discharged — the same
objective the solver uses, so changes in battery wear count toward the cost.

This is an **average** cost over all abatement achieved, so it sits below the
`carbon_price` you dialed in — that input is a *marginal* willingness to pay, and
every tonne cheaper than the marginal one is abated too. The two are not expected
to match.

### Abatement curve

Sweeping `lambda` from 0 (scenario A) upward traces the full tradeoff between
revenue and CO2. `abatement_frontier` runs one solve per sweep point and returns
cumulative tonnes abated, revenue foregone, and the marginal $/tonne between
consecutive points.

Sweep points are packed toward zero, and the range is built from 5th–95th
percentile spans of both signals so that price spikes do not stretch it. The
chart plots **realized** abatement cost on the x-axis — the same quantity as the
headline metric — against percent of maximum revenue and percent of optimal CO2.

### Simultaneous charge+discharge guard

A pure LP will run charge and discharge together to burn energy through round-trip
losses and get paid for the net import — a free dump load. Shrinking both sides
SOC-neutrally (`c -= delta`, `d -= rte*delta`) changes the objective by
`delta*dt*[signal_t*(1 - rte) + cycle_cost*rte]`, so simultaneous dispatch is
strictly suboptimal only above a threshold:

```
T = -cycle_cost * rte / (1 - rte)
```

A nonzero `cycle_cost` therefore does **not** remove the problem on its own — it
only lowers the threshold. At `rte = 0.85` and `cycle_cost = $10/MWh`, T is
-$56.67/MWh, and real negative prices reach past that. Below T the artifact is not
objective-neutral (the LP earns `|signal|*(1 - rte)*P*dt` where the physical
dispatch earns nothing), so no exact LP formulation exists in general.

The solver adds a binary on the affected intervals (`c_t <= P*z_t`,
`d_t <= P*(1-z_t)`), currently keyed on `signal_t < 0`. That is exactly right when
`cycle_cost == 0` and conservative otherwise.

Because the binaries are added per affected interval, a price series with many
negative hours is the expensive case. Scenarios B and C add a non-negative carbon
term, so they usually carry fewer binaries than A — C is typically a pure LP.

### Solver bounds

Large inputs are bounded rather than solved to proven optimality: `mip_gap`
(in the UI, 0.01% up to 2,500 intervals and 0.1% beyond) and `time_limit` (30 s per
solve). Proving optimality is what explodes — on a week of CAISO data at ~765
binaries it takes minutes, against a second or so at a 0.01% gap. A feasible incumbent is accepted when a bound
stops the solve early.

One consequence worth knowing when comparing two runs: with a nonzero gap neither
result is a proven optimum, so a *smaller* problem can report slightly more value
than a larger one that contains it. That is the gap, not an inconsistency.

The gap matters because revenue foregone is a small difference between two large
revenues. At a 1% gap the synthetic demo week reported an average abatement cost of
-$25/tonne where the tight-gap answer is +$23. On 35-day chunks of 5-minute data, 0.1%
took no longer than 1%, while 0.01% took about ten times longer where negative prices
are common, which is why the longer horizons use the looser setting.

### Long horizons: chunked solving

Solver memory scales with interval count — roughly 10 KB each, dominated by HiGHS
working memory rather than by the binaries. A full year of 5-minute data peaks near
**1.2 GB**, which will not fit a small container. Above `CHUNK_THRESHOLD_INTERVALS`
the app switches to `solve_chunked`, a receding horizon: each chunk is solved over
`chunk + overlap` intervals, only the chunk is kept, and the state of charge carries
forward. The overlap is what makes it nearly free — without it the optimizer drains
the battery at every boundary, having no reason to hold energy it will never sell.

This trades perfect foresight over the horizon for perfect foresight within each
chunk. Measured on CAISO 2025 (105,120 intervals, 10 MW / 40 MWh, 30-day chunks
with 5 days of overlap): peak **319 MB instead of 1,188 MB**, revenue within
**0.004%**, and average abatement cost identical to the cent.

Memory is the whole justification — do not expect a speed benefit. Repeated timings
of identical configurations on one machine varied by 28–128% run to run (one case
gave both 22.8 s and 51.9 s), which is larger than any difference between chunked
and unchunked. Branch-and-bound under a gap and a time limit is sensitive to
whatever else the host is doing, so wall-clock here is not a stable quantity to
optimize against.

The terminal-SOC lock belongs to the whole horizon, not to a chunk: the last chunk
starts at whatever SOC it inherited and must still land on the SOC the run began
at. That is what `terminal_soc_value` on `solve_dispatch` is for. Locking every
chunk to its own start instead is 17x less accurate (−0.087% against −0.005%) and
buys nothing.

The lock matters whenever the battery starts with charge. On a year of CAISO data
beginning half full, dropping it overstates revenue by 0.12% — the starting 20 MWh
is sold and never bought. Beginning empty there is nothing to inflate and the
constraint changes neither the dispatch nor the runtime.

`chunk_intervals` is also the limited-lookahead knob from the roadmap below. Large
chunks approximate perfect foresight; one day with no overlap is a day-ahead
self-schedule, the performance *floor* rather than the ceiling.

## Module layout

| File | Purpose |
|------|---------|
| `dispatch_core.py` | Solver + accounting. No I/O or Streamlit — importable and testable on its own. |
| `app.py` | Streamlit UI. |
| `test_solver.py` | Sanity tests (`pixi run test`, or `python test_solver.py` for a standalone run + performance smoke test). |
| `sample_signals_week.csv` | Synthetic hourly week for the demo/upload. |
| `test_data/` | Real market weeks used by the tests (see below). |

### Test data

`test_data/` holds one week per region (2,016 five-minute intervals, ~77 KB each)
of real RTM LMP, DAM LMP and CO2 MOER, as `timestamp,lmp_rtm,lmp_dam,moer`.

**Either price column is a valid dispatch signal.** Transacting day-ahead only,
real-time only, or a mix of both are all real ways to operate a battery, so pick
whichever column matches the strategy being modeled. DAM clears hourly, so at
5-minute resolution it is a step function — twelve identical intervals per hour,
which means many tied objective coefficients and, on a negative hour, twelve
consecutive intervals entering the guard at once.

The choice is not cosmetic. Over these same weeks, day-ahead-only revenue ranges
from 24% of real-time-only (NYISO, whose RTM week contains a $2,382 scarcity spike
that DAM never sees) to 118% (ERCOT, where the day-ahead market is simply the
better one for a perfect-foresight battery). CAISO's average abatement cost is
$12.76/tonne against RTM and $3.85/tonne against DAM — a 3.3x difference in the
headline metric from the price column alone.

The weeks were picked to contain what synthetic signals do not:

| Fixture | Negative RTM | Zero MOER | Longest negative run |
|---|---|---|---|
| `CAISO_PALMSPRINGS_week.csv` | 38.0% | 43.4% | 11.0 h |
| `ERCOT_EASTTX_week.csv` | 17.1% | 17.3% | 21.6 h |
| `SRP_week.csv` | 36.6% | 35.2% | 11.0 h |
| `NYISO_WEST_week.csv` | 0% | 0% | — (RTM peaks at $2,382) |

Zero MOER is renewable curtailment on the margin — charging then induces no
emissions — and is concentrated in spring midday hours in the solar-heavy regions.
It is signal, not missing data.

These weeks are what makes the simultaneous-charge guard testable. Unguarded, the
LP finds the dump load on all three negative-price weeks and overstates revenue by
1.5–2.3%; NYISO has no negative intervals, so the guard adds no binaries there.

Tests also run against full-year (105,120-interval) versions of the same signals
when the source drive happens to be mapped, and skip cleanly when it is not.

Key functions in `dispatch_core.py`:

| Function | Returns |
|---|---|
| `solve_dispatch` | `DispatchResult` — one MILP solve against one effective signal |
| `solve_chunked` | `DispatchResult` — a long horizon as overlapping chunks; drop-in for `solve_dispatch` |
| `run_comparison` | `Comparison` — scenarios A, B and C plus the realized abatement cost |
| `evaluate` | `Metrics` — scores any dispatch against the real price and carbon signals |
| `evaluate_actual` | `Metrics` for a metered net-MW series, using identical accounting |
| `abatement_frontier` | `Frontier` — the carbon-price sweep |
| `default_carbon_prices` | a sweep range inferred from the signals |
| `signal_alignment` | Spearman / Pearson price-vs-carbon correlation, overall and over active intervals only |
| `parse_timestamps` | `(naive_series, is_utc)` — offsets stripped to local wall clock |
| `infer_dt_hours` | `(dt_hours, n_irregular, max_gap_hours)` |

`run_comparison` and `abatement_frontier` both accept a `solve_fn`, which is the
seam the UI uses to inject a cached solver, and a `_progress` callback.

## Downloaded results

The export carries all three modelled dispatches (and the metered series, when one
was supplied), with the run's parameters written as `#` comment lines above the
header row:

```
# generated_utc: 2026-09-17T18:22:04Z
# source_file: CAISO_PALMSPRINGS_week
# price_column: lmp_rtm
# carbon_units: lbs/MWh
# carbon_price_per_tonne: 50
# power_mw: 10
# energy_mwh: 40
# rte: 0.85
...
# result_marginal_abatement_cost_per_tonne: 50
# result_average_abatement_cost_per_tonne: 12.4771
# read with: pandas.read_csv(path, comment='#')
timestamp,price,carbon_tonnes_per_mwh,baseline_charge_mw,...
```

```python
df = pandas.read_csv(path, comment="#")     # without comment='#' the first
                                            # '#' line is taken as the header
```

Provenance is a header rather than repeated columns because a result file gets
forwarded, and nothing else in it says which market or carbon price produced it —
and that answer moves the abatement cost by multiples. Repeating the ~18 parameters
on every row would add 17.7 MB to a full-year export to convey 466 bytes; as a
header it costs about 800 bytes once.

The file is named after the data that produced it —
`<source>_dispatch_results_<UTC timestamp>.csv` — so a folder of exports from
different inputs stays legible without opening any of them.

## Known simplifications (vs StorageVET)

Perfect foresight; price-taker (dispatch does not move the price); single service
(no ancillary/capacity stacking); symmetric efficiency split (`eta = sqrt(rte)` on
both charge and discharge); throughput penalty only (no SOC-dependent degradation,
calendar aging, or auxiliary load); no separate import/export tariffs. Rows are
treated as uniform, in-order steps, so irregular intervals are not re-timed.

### Validating against StorageVET

Run one matched scenario through both tools — same MW/MWh/RTE, price signal only
(`carbon_price = 0`), no extra services, terminal SOC locked. Dispatch and total
value should agree closely; any divergence points to a StorageVET default this
model omits.

## Deploying

Free options: [Streamlit Community Cloud](https://share.streamlit.io) or Hugging
Face Spaces (push the repo, point at `app.py`). Community Cloud deploys from a
private repo and private apps take a viewer email allowlist, which is the simplest
way to share with a named set of people.

The defaults are already sized for a ~1 GB container, from measurement rather than
guesswork:

| Setting | Value | Why |
|---|---|---|
| `MAX_INTERVALS` | 200,000 | ~2 years of 5-minute data. Safe because long horizons are chunked |
| `CHUNK_THRESHOLD_INTERVALS` | 15,000 | Above this, chunk. Below, one solve is cheap |
| `CHUNK_DAYS` / `CHUNK_OVERLAP_DAYS` | 30 / 5 | 319 MB peak for a full 5-minute year |
| `SOLVE_TIME_LIMIT` | 30 s | Chunks solve in well under a second |
| Abatement-curve points | 4–12 | Each point is a full solve across every chunk |
| `cached_solve` cache | `max_entries=24, ttl=1800` | Bounds retained dispatch arrays |
| `server.maxUploadSize` | 20 MB | See below |
| `_SOLVE_LOCK` | one solve at a time | See below |

Two of those are less obvious:

- **The upload limit matters because the row cap is checked too late.** `app.py`
  tests `len(df) > MAX_INTERVALS` only *after* pandas has parsed the upload, so an
  oversized file exhausts memory before the cap can apply. The real defence is
  `server.maxUploadSize` in `.streamlit/config.toml`.
- **Solves are serialized.** Streamlit serves every viewer from one process, so
  concurrent solves would stack their peaks in the same address space. Queueing is
  a far better failure mode than an out-of-memory restart that drops every session.

Also pin exact versions (`==`) in `requirements.txt` so rebuilds cannot break —
already done.

## Roadmap

**This MVP** is the perfect-foresight **ceiling**: dispatch optimally against
historical actuals (real-time LMP + historical MOER). Planned next:

Two independent things separate this from real operation, and they are worth
keeping apart:

- **Horizon** — how far ahead the optimizer plans.
- **Information** — whether it knows actual future prices or only a forecast.

Shortening the horizon while keeping information perfect gives a *tighter ceiling*,
not a floor. It is already available: `solve_chunked`'s `chunk_intervals` is that
knob. Measured on the CAISO and NYISO week fixtures against a full-week optimum:

| Lookahead | CAISO | NYISO |
|---|---|---|
| 1 day + 6h overlap | +0.03% | 0.00% |
| 1 day, no overlap | −3.27% | −0.04% |
| 12 hours, no overlap | −12.29% | −39.91% |

So horizon is nearly free provided the optimizer can see a little past its
commitment window — and a day-ahead scheduler submitting at noon can. The value a
real operator loses is therefore almost entirely about **information**, which is the
axis still untouched.

1. **Dispatch on a forecast, settle on actuals** — the one that matters. The seam
   already exists: `solve_dispatch` optimizes whichever signal it is given and
   `evaluate` scores against another, so plan and settle are decoupled. The blocker
   is data, not code — paired DA-vs-RT LMP (present in the same files this tool is
   used with) and MOER forecast vintages against actual MOER.
2. **A true floor** — a naive policy such as a fixed daily schedule or a simple
   price threshold, to bracket the ceiling from below. Nothing perfect-foresight can
   serve as a floor, however short its horizon.
3. **Per-project settlement mode** — DA self-schedule / DA+RT-settled deviations /
   RT-only, selectable per project.

Also deferred: WattTime MOER API fetch (per-user auth); separate MOER/MBER columns;
batch/portfolio comparison across projects.

Deliberately **not** pursuing two solver refinements that look attractive on paper.
Recording them so they are not rediscovered and re-proposed:

- **Narrowing the guard from `signal < 0` to `signal < T`.** It does cut binaries
  sharply (a CAISO year at `cycle_cost = $20` goes from 12,603 to 16), but binaries
  are not the cost. That same year solves in 9.8 s with all 12,603, against 8.6 s
  for a NYISO year with 205 — a 61x difference in binary count for no measurable
  time. The LP relaxation is already nearly integral, so branch-and-bound
  terminates almost at once. Peak memory tracks interval count, not binaries, so
  there is nothing to win there either. And at `cycle_cost = 0`,
  `T = 0` and the narrowed guard is identical to the current one.
- **Solving the LP first and accepting it when `simultaneous_intervals == 0`,**
  which would be a valid proof of MILP optimality. The LP is not reliably faster:
  on a CAISO year it was 1.1x (9.32 s against 9.81 s), and on a NYISO year it ran
  600 s and returned nothing where the MILP took 8.6 s.

Chunking retired the premise behind both. No solve now exceeds about 10,000
intervals however large the upload, and one of those takes 0.54 s with 1,883
binaries. Revisit only if the interval cap changes by an order of magnitude.
