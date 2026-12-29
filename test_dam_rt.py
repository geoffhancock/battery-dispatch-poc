"""Tests for the day-ahead plan + real-time dispatch method (dam_rt) and its app wiring.

Run with:  pixi run test
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dam_rt import cycle_cost_for_target, cycles_per_day, solve_dam_rt
from dispatch_core import evaluate, run_comparison, solve_dispatch

HERE = Path(__file__).parent
WEEKS = sorted((HERE / "test_data").glob("*_week.csv"))
DT = 1 / 12
BATTERY = dict(power_mw=100.0, energy_mwh=400.0, rte=0.85, soc_init=200.0, soc_min=0.0)


def week(name="ERCOT_EASTTX"):
    d = pd.read_csv(HERE / "test_data" / f"{name}_week.csv", parse_dates=["timestamp"])
    return d.timestamp, d.lmp_rtm.to_numpy(float), d.lmp_dam.to_numpy(float), d.moer.to_numpy(float)


def rule(ts, rtm, dam, signal=None, **kw):
    args = {**BATTERY, "cycle_cost": 10.0, **kw}
    return solve_dam_rt(rtm if signal is None else signal, price=rtm, dam_price=dam,
                        timestamps=ts, dt=kw.pop("dt", DT), **{k: v for k, v in args.items() if k != "dt"})


@pytest.mark.parametrize("path", WEEKS, ids=lambda p: p.stem)
@pytest.mark.parametrize("kw", [{}, dict(soc_min=40.0), dict(power_discharge_mw=50.0),
                                dict(energy_mwh=150.0, soc_init=30.0), dict(soc_init=0.0)])
def test_physically_feasible_and_returns_to_start(path, kw):
    ts, rtm, dam, _ = week(path.stem.replace("_week", ""))
    r = rule(ts, rtm, dam, **kw)
    p = {**BATTERY, **kw}
    eta = np.sqrt(p["rte"])
    assert r.success and not np.any((r.charge_mw > 0) & (r.discharge_mw > 0))
    assert r.charge_mw.min() >= 0 and r.charge_mw.max() <= p["power_mw"] + 1e-6
    assert r.discharge_mw.min() >= 0
    assert r.discharge_mw.max() <= p.get("power_discharge_mw", p["power_mw"]) + 1e-6
    assert r.soc_mwh.min() >= p["soc_min"] - 1e-6 and r.soc_mwh.max() <= p["energy_mwh"] + 1e-6
    rebuilt = p["soc_init"] + np.cumsum(r.charge_mw * eta - r.discharge_mw / eta) * DT
    np.testing.assert_allclose(rebuilt, r.soc_mwh, atol=1e-6)
    assert r.soc_mwh[-1] == pytest.approx(p["soc_init"], abs=1e-6)


@pytest.mark.parametrize("path", WEEKS, ids=lambda p: p.stem)
def test_never_beats_perfect_foresight(path):
    ts, rtm, dam, _ = week(path.stem.replace("_week", ""))
    r = rule(ts, rtm, dam)
    best = solve_dispatch(rtm, dt=DT, cycle_cost=10.0, mip_gap=1e-4, time_limit=30, **BATTERY)
    assert r.objective <= best.objective * (1 + 1e-3)
    assert r.objective > 0


@pytest.mark.parametrize("carbon_value", [0.0, 0.03])
def test_future_real_time_data_cannot_change_past_dispatch(carbon_value):
    ts, rtm, dam, moer = week()
    k = 4 * 288 + 100                                   # partway through a day
    rtm2, moer2 = rtm.copy(), moer.copy()
    rtm2[k:] = rtm[k:][::-1] * 3 + 50
    moer2[k:] = moer[k:][::-1] * 0.1
    a = rule(ts, rtm, dam, signal=rtm + carbon_value * moer)
    b = rule(ts, rtm2, dam, signal=rtm2 + carbon_value * moer2)
    np.testing.assert_array_equal(a.charge_mw[:k], b.charge_mw[:k])
    np.testing.assert_array_equal(a.discharge_mw[:k], b.discharge_mw[:k])
    assert not np.array_equal(a.soc_mwh[k:], b.soc_mwh[k:])


def test_tomorrows_day_ahead_prices_are_unused_until_published():
    ts, rtm, dam, _ = week()
    day = ts.dt.normalize()
    target = day.unique()[4]
    changed = np.where(day == target, -50.0, dam)     # nothing to save energy for
    a, b = rule(ts, rtm, dam), rule(ts, rtm, changed)
    before = (ts < target - pd.Timedelta(hours=10)).to_numpy()     # 2 pm the day before
    np.testing.assert_array_equal(a.soc_mwh[before], b.soc_mwh[before])
    after = ~before & (ts < target).to_numpy()
    assert not np.array_equal(a.soc_mwh[after], b.soc_mwh[after])


def test_constant_carbon_does_not_stop_the_battery():
    # Carbon that never varies carries no timing information. It should trim cycling (losses
    # now cost more) but not halt it, which is what planning on price alone would do.
    ts, rtm, dam, _ = week()
    plain = cycles_per_day(rule(ts, rtm, dam).discharge_mw, DT, 400)
    flat = cycles_per_day(rule(ts, rtm, dam, signal=rtm + 25.0).discharge_mw, DT, 400)
    assert 0.6 * plain < flat <= plain * 1.05


def test_carbon_signal_cuts_emissions():
    ts, rtm, dam, moer = week()
    co2 = moer / 2204.6226
    a = evaluate(rule(ts, rtm, dam), rtm, co2, DT, 400, 10)
    b = evaluate(rule(ts, rtm, dam, signal=rtm + 100 * co2), rtm, co2, DT, 400, 10)
    assert b.net_emissions_tonnes < a.net_emissions_tonnes


def test_daylight_saving_days_and_hourly_data():
    for start in ("2026-03-07", "2026-10-31"):
        utc = pd.date_range(start, periods=4 * 288, freq="5min", tz="America/Chicago")
        ts = pd.Series(utc.tz_localize(None))
        h = ts.dt.hour.to_numpy()
        dam = 30 + 25 * np.sin((h - 10) / 24 * 2 * np.pi)
        r = rule(ts, dam + 1, dam)
        assert r.discharge_mw.sum() > 0 and r.soc_mwh[-1] == pytest.approx(200, abs=1e-6)
    ts = pd.Series(pd.date_range("2026-01-01", periods=96, freq="h"))
    dam = 30 + 25 * np.sin((ts.dt.hour.to_numpy() - 10) / 24 * 2 * np.pi)
    assert rule(ts, dam, dam, dt=1.0).soc_mwh[-1] == pytest.approx(200, abs=1e-6)


def test_bad_inputs_are_rejected():
    ts, rtm, dam, _ = week()
    gap = dam.copy()
    gap[5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        rule(ts, rtm, gap)
    with pytest.raises(ValueError, match="time order"):
        rule(ts[::-1], rtm, dam)
    with pytest.raises(ValueError, match="same length"):
        rule(ts, rtm, dam[:-1])


def test_cycle_target():
    ts, rtm, dam, _ = week()
    at = lambda c: rule(ts, rtm, dam, cycle_cost=c)
    free = cycles_per_day(at(0.0).discharge_mw, DT, 400)
    cost, got, hit = cycle_cost_for_target(at, 0.6 * free, dt=DT, energy_mwh=400, tol=0.03)
    assert cost > 0 and got == cycles_per_day(at(cost).discharge_mw, DT, 400)
    assert hit == (abs(got - 0.6 * free) <= 0.03)
    assert cycle_cost_for_target(at, 5 * free, dt=DT, energy_mwh=400) == (0.0, free, False)


def test_carbon_max_can_use_its_own_solver():
    seen = {"ab": 0, "c": 0}

    def count(key):
        def solve(signal, **kw):
            seen[key] += 1
            return solve_dispatch(signal, **kw)
        return solve
    t = np.arange(48)
    run_comparison(30 + 20 * np.sin(t / 4), 900 + 100 * np.cos(t / 4), 1.0, power_mw=10, energy_mwh=40,
                   rte=0.85, carbon_price_per_tonne=50, solve_fn=count("ab"),
                   carbon_max_solve_fn=count("c"))
    assert seen == {"ab": 2, "c": 1}


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
METHOD = "Day-ahead plan + real-time dispatch"


def app_with(frame):
    from streamlit.testing.v1 import AppTest
    here = os.getcwd()
    os.chdir(HERE)
    try:
        at = AppTest.from_file("app.py", default_timeout=120)
        at.session_state["_demo_loaded"] = True
        import streamlit as st
        st.cache_data.clear()
        from unittest import mock
        with mock.patch("pandas.read_csv", return_value=frame):
            yield at
    finally:
        os.chdir(here)


def frame(proxy=False):
    ts, rtm, dam, moer = week()
    d = pd.DataFrame({"timestamp": ts, "lmp_dam": dam, "lmp_rtm": rtm, "moer": moer})
    if proxy:
        d["actual_dispatch_mw"] = np.select([ts.dt.hour.isin([2, 3]), ts.dt.hour.isin([18, 19])],
                                            [-59.0, 50.0], 0.0)
    return d


def radio(at, label):
    return next(r for r in at.radio if r.label == label)


def text(at):
    return " ".join(str(e.value) for k in ("markdown", "caption", "success", "warning", "error")
                    for e in getattr(at, k))


def click_run(at):
    next(b for b in at.button if b.label == "Run dispatch").click()
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_runs_the_method_and_shows_the_ceiling():
    for at in app_with(frame()):
        at.run()
        assert next(s for s in at.selectbox if s.label.startswith("Price column")).value == "lmp_rtm"
        r = radio(at, "Dispatch Models A and B with")
        assert not r.disabled and r.value == "Perfect foresight"
        r.set_value(METHOD).run()
        radio(at, "Set cycling by").set_value("Target cycles per day").run()
        click_run(at)
        assert "Price only, perfect foresight" in text(at)
        assert "cycles per day" in at.success[0].value


def test_app_default_cycle_cost_depends_on_the_method():
    def cost(at):
        return next(n for n in at.sidebar.number_input if n.label.startswith("Cycle cost")).value
    for at in app_with(frame()):
        at.run()
        assert cost(at) == 15.0
        radio(at, "Dispatch Models A and B with").set_value(METHOD).run()
        assert cost(at) == 10.0
        radio(at, "Dispatch Models A and B with").set_value("Perfect foresight").run()
        assert cost(at) == 15.0


def test_app_matches_a_proxy():
    for at in app_with(frame(proxy=True)):
        at.run()
        next(c for c in at.checkbox if "proxy" in c.label).check().run()
        next(n for n in at.number_input if n.label.startswith("Proxy")).set_value(100.0).run()
        radio(at, "Dispatch Models A and B with").set_value(METHOD).run()
        radio(at, "Set cycling by").set_value("Match the dispatch column").run()
        click_run(at)
        assert "averages **1.00** cycles per day" in text(at)     # 50 MW x 2 h on 100 MWh
        assert "Proxy Dispatch (scaled)" in text(at)


@pytest.mark.parametrize("change, reason", [
    (lambda d: d.drop(columns="lmp_dam"), "choose a day-ahead price column"),
    (lambda d: d.assign(lmp_dam=d.lmp_dam.where(d.index > 9)), "10 missing value(s)"),
    (lambda d: d.assign(timestamp=d.timestamp.dt.tz_localize("UTC")), "local time, not UTC"),
])
def test_app_disables_the_method_when_it_cannot_run(change, reason):
    for at in app_with(change(frame())):
        at.run()
        assert not at.exception
        assert radio(at, "Dispatch Models A and B with").disabled
        assert reason in " ".join(c.value for c in at.sidebar.caption)
