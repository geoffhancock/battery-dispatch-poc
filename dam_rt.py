"""Day-ahead plan + real-time dispatch: a battery that never sees future real-time data.

dispatch_core optimizes against prices it already knows, which is a ceiling. This module
models an operator instead. Day-ahead (DAM) prices say what stored energy is worth; the
current real-time price decides whether to act on that now:

    1. At midnight, and again once tomorrow's DAM prices are published, work backward
       through the known DAM prices to get the value of stored energy in each hour.
    2. Every interval, discharge if the real-time price beats that value after losses and
       cycle cost, charge if it is below that value after losses, otherwise hold.

Before publication, tomorrow is assumed to repeat today's DAM prices.

Carbon enters without look-ahead too. The real-time side uses the CURRENT carbon signal.
The planning side adds the average carbon value for that hour of day over the previous
``lookback_days``. Leaving the planning side out does not work: carbon is almost always
positive, so it would raise every real-time price against a plan that ignores it, and the
battery would discharge and then rarely find a price low enough to recharge.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from dispatch_core import DispatchResult

# Every US day-ahead market has published the next day's prices by 2 pm local time.
DAM_PUBLISH_HOUR = 14
CARBON_LOOKBACK_DAYS = 7
_GRID = 41                                      # stored-energy levels in the plan
_ACTIONS = (-1.0, -0.5, 0.0, 0.5, 1.0)          # hourly charge(-)/discharge(+), share of power


def _hour_slots(timestamps):
    """Group rows into consecutive clock hours: (slot start row, end row, day, hour)."""
    ts = pd.Series(pd.to_datetime(np.asarray(timestamps)))
    if ts.isna().any():
        raise ValueError("timestamps contain missing values")
    hour = ts.dt.floor("h")
    # The repeated fall-back hour steps the clock back by up to one hour, once a year.
    back = ts.diff().dropna()
    back = back[back < pd.Timedelta(0)]
    if (back < pd.Timedelta(hours=-1)).any() or len(back) > 1 + len(ts) // 8760:
        raise ValueError("timestamps must be in time order")
    starts = np.flatnonzero(np.r_[True, hour.to_numpy()[1:] != hour.to_numpy()[:-1]])
    ends = np.r_[starts[1:], len(ts)]
    first = hour.iloc[starts]
    return (starts, ends, first.dt.normalize().to_numpy(), first.dt.hour.to_numpy())


def _trailing_by_hour(slot_mean, day_idx, hod, lookback_days, first_value):
    """For each day, the mean by hour of day over the previous ``lookback_days`` days."""
    n_days = int(day_idx[-1]) + 1
    table = np.full((n_days, 24), np.nan)
    table[day_idx, hod] = slot_mean
    out = np.empty((n_days, 24))
    out[0] = first_value                        # nothing has been observed yet
    for d in range(1, n_days):
        past = table[max(0, d - lookback_days):d]
        seen = np.isfinite(past)
        count = seen.sum(axis=0)
        total = np.where(seen, past, 0.0).sum(axis=0)
        overall = total.sum() / count.sum()     # for an hour missing from the whole window
        out[d] = np.where(count > 0, total / np.maximum(count, 1), overall)
    return out


def solve_dam_rt(
    signal,
    *,
    price,
    dam_price,
    timestamps,
    dt,
    power_mw,
    energy_mwh,
    rte,
    power_discharge_mw=None,
    soc_init=0.0,
    soc_min=0.0,
    cycle_cost=0.0,
    terminal_soc=True,
    publish_hour=DAM_PUBLISH_HOUR,
    lookback_days=CARBON_LOOKBACK_DAYS,
    **_solver_options,
):
    """Dispatch on ``signal`` as it arrives, planning on ``dam_price``.

    Drop-in for :func:`dispatch_core.solve_dispatch`: ``signal`` is the real-time price, or
    the real-time price plus a carbon value. ``price`` is the real-time price alone, so the
    difference is the carbon value the plan needs a typical level for. Optimizer settings
    (``mip_gap`` and similar) are accepted and ignored.

    ``timestamps`` must be local time, because the DAM is published by local hour. With
    ``terminal_soc`` the last day is planned around ending at ``soc_init``, and the battery
    is never allowed further from it than the remaining intervals can recover.
    """
    t0 = time.perf_counter()
    signal = np.asarray(signal, dtype=float)
    price = np.asarray(price, dtype=float)
    dam = np.asarray(dam_price, dtype=float)
    n = signal.size
    if not (price.size == dam.size == len(timestamps) == n):
        raise ValueError("signal, price, dam_price and timestamps must have the same length")
    if not (np.isfinite(signal).all() and np.isfinite(price).all() and np.isfinite(dam).all()):
        raise ValueError("signal, price and dam_price must be finite")
    if not 0 < dt <= 1:
        raise ValueError("day-ahead plan + real-time dispatch needs intervals of one hour or less")
    if not 0 < rte <= 1:
        raise ValueError("rte must be in (0, 1]")
    if not 0 <= soc_min <= soc_init <= energy_mwh or soc_min == energy_mwh:
        raise ValueError("need soc_min <= soc_init <= energy_mwh, with some usable range")

    p_chg = float(power_mw)
    p_dis = p_chg if power_discharge_mw is None else float(power_discharge_mw)
    eta = float(np.sqrt(rte))                   # same split of losses as solve_dispatch

    starts, ends, day, hod = _hour_slots(timestamps)
    day_idx = np.unique(day, return_inverse=True)[1]
    counts = ends - starts
    slot_dam = np.add.reduceat(dam, starts) / counts
    carbon_value = signal - price
    slot_carbon = np.add.reduceat(carbon_value, starts) / counts
    typical = _trailing_by_hour(slot_carbon, day_idx, hod, lookback_days, carbon_value[0])

    # Hourly plan transitions are the same every hour, so build them once.
    grid = np.linspace(soc_min, energy_mwh, _GRID)
    step = grid[1] - grid[0]
    grid_mwh, nxt = [], []
    for a in _ACTIONS:
        if a > 0:
            e = np.minimum(a * p_dis, (grid - soc_min) * eta)
            nxt.append(grid - e / eta)
        else:
            e = np.maximum(a * p_chg, -(energy_mwh - grid) / eta)
            nxt.append(grid - e * eta)
        grid_mwh.append(e)
    grid_mwh = np.array(grid_mwh)
    pos = np.clip((np.array(nxt) - soc_min) / step, 0, _GRID - 1)
    lo = np.minimum(pos.astype(int), _GRID - 2)
    frac = pos - lo
    wear = cycle_cost * np.maximum(grid_mwh, 0.0)

    def stored_value(path, end_value):
        v = np.empty((len(path) + 1, _GRID))
        v[-1] = end_value
        for t in range(len(path) - 1, -1, -1):
            w = v[t + 1]
            v[t] = (path[t] * grid_mwh - wear + w[lo] * (1 - frac) + w[lo + 1] * frac).max(axis=0)
        return v

    zero_end = np.zeros(_GRID)
    big = 10.0 * (np.abs(slot_dam).max() + np.abs(slot_carbon).max() + cycle_cost + 100.0)
    return_end = -big * np.abs(grid - soc_init)

    charge, discharge, soc_out = np.zeros(n), np.zeros(n), np.empty(n)
    e_dis, e_chg = p_dis * dt, p_chg * dt       # most energy per interval, at the grid
    soc = float(soc_init)
    n_days, n_slots = int(day_idx[-1]) + 1, len(starts)
    day_first = np.searchsorted(day_idx, np.arange(n_days + 1))

    for d in range(n_days):
        a, b = day_first[d], day_first[d + 1]
        last_day = d == n_days - 1
        today = slot_dam[a:b] + typical[d][hod[a:b]]
        cut = a + int(np.searchsorted(hod[a:b] >= publish_hour, True))
        for s0, s1, published in ((a, cut, False), (cut, b, True)):
            if s0 == s1:
                continue
            if last_day and terminal_soc:
                path, end_value = today, return_end
            elif published and not last_day:
                c = day_first[d + 2]
                path = np.r_[today, slot_dam[b:c] + typical[d][hod[b:c]]]
                end_value = return_end if terminal_soc and c == n_slots else zero_end
            else:
                path, end_value = np.r_[today, today], zero_end
            values = stored_value(path[s0 - a:], end_value)

            for s in range(s0, s1):
                w = values[s - s0 + 1].tolist()

                def at(level):
                    x = (level - soc_min) / step
                    k = min(max(int(x), 0), _GRID - 2)
                    return w[k] + (w[k + 1] - w[k]) * (x - k)

                for i in range(starts[s], ends[s]):
                    down, up = soc - soc_min, energy_mwh - soc      # room, in stored MWh
                    sell = buy = 0.0
                    here = at(soc)
                    if down > 1e-9:
                        m = min(step, down)
                        if signal[i] - cycle_cost > (here - at(soc - m)) / m / eta:
                            sell = min(e_dis, down * eta)
                    if sell == 0.0 and up > 1e-9:
                        m = min(step, up)
                        if signal[i] < (at(soc + m) - here) / m * eta:
                            buy = min(e_chg, up / eta)
                    if terminal_soc:
                        # Furthest from soc_init that the intervals after this one can undo.
                        left = n - 1 - i
                        most = soc_init + left * e_dis / eta
                        least = soc_init - left * e_chg * eta
                        after = soc - sell / eta + buy * eta
                        if after > most or after < least:
                            move = min(max(after, least), most) - soc
                            sell, buy = max(-move, 0.0) * eta, max(move, 0.0) / eta
                    soc = min(max(soc - sell / eta + buy * eta, soc_min), energy_mwh)
                    discharge[i], charge[i], soc_out[i] = sell / dt, buy / dt, soc

    objective = float(np.sum((signal * (discharge - charge) - cycle_cost * discharge) * dt))
    return DispatchResult(
        charge_mw=charge, discharge_mw=discharge, soc_mwh=soc_out, objective=objective,
        n_binaries=0, solve_s=time.perf_counter() - t0,
        status="day-ahead plan + real-time dispatch", success=True,
    )


def cycles_per_day(discharge_mw, dt, energy_mwh):
    """Average full cycles per day: MWh discharged / energy capacity / days."""
    d = np.asarray(discharge_mw, dtype=float)
    return float(d.sum() * dt / energy_mwh / (d.size * dt / 24.0))


def cycle_cost_for_target(solve_at, target, *, dt, energy_mwh, tol=0.01, max_cost=1000.0,
                          max_solves=16):
    """Find the cycle cost at which a dispatch averages ``target`` cycles per day.

    ``solve_at(cost)`` returns a DispatchResult. Returns ``(cost, achieved, reached)``.
    ``reached`` is False when even a zero cycle cost cycles less than the target, or when
    no cost tried lands within ``tol`` (or 2%) of it; the closest cost is returned then.
    """
    if target <= 0:
        raise ValueError("target cycles per day must be positive")
    tol = max(tol, 0.02 * target)

    def at(cost):
        return cycles_per_day(solve_at(cost).discharge_mw, dt, energy_mwh)

    best = (0.0, at(0.0))
    if best[1] <= target + tol:
        return best[0], best[1], abs(best[1] - target) <= tol
    lo, hi, solves = 0.0, 20.0, 1
    while solves < max_solves:                  # raise the cost until cycling is low enough
        got = at(hi)
        solves += 1
        if abs(got - target) < abs(best[1] - target):
            best = (hi, got)
        if got <= target or hi >= max_cost:
            break
        lo, hi = hi, min(2 * hi, max_cost)
    while solves < max_solves and abs(best[1] - target) > tol:
        mid = 0.5 * (lo + hi)
        got = at(mid)
        solves += 1
        if abs(got - target) < abs(best[1] - target):
            best = (mid, got)
        lo, hi = (mid, hi) if got > target else (lo, mid)
    return best[0], best[1], abs(best[1] - target) <= tol
