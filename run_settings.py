"""Optional settings stored in a run file.

A run file may begin with ``# key: value`` lines, the same format the app writes at the top
of its exports, so an export's battery settings can be pasted straight into a run file:

    # power_mw: 100
    # energy_mwh: 400
    # cycle_target_per_day: 0.8
    timestamp,lmp_rtm,lmp_dam,moer

Every key is optional. Only comment lines ABOVE the column names are read, so a '#' inside
the data (a node name, say) is left alone.
"""

from __future__ import annotations

import io
import math

import pandas as pd

METHODS = {"perfect foresight": "pf", "day-ahead plan + real-time dispatch": "dam_rt"}
_EMPTY = {"", "n/a", "(none)", "(not used)"}


def _number(low, high=math.inf, *, above=False):
    def parse(text):
        v = float(text)
        if not math.isfinite(v) or v < low or v > high or (above and v == low):
            raise ValueError
        return v
    return parse


def _yes_no(text):
    return {"true": True, "false": False}[text.lower()]


def _method(text):
    return METHODS[text.lower()]


def _units(text):
    return {u.lower(): u for u in ("lbs/MWh", "kg/MWh", "tonnes/MWh")}[text.lower()]


# Names match the app's export header.
KEYS = {
    "power_mw": _number(0.01),
    "power_discharge_mw": _number(0.01),
    "energy_mwh": _number(0.01),
    "rte": _number(0.5, 1.0),
    "soc_init_mwh": _number(0.0),
    "soc_min_mwh": _number(0.0),
    "terminal_soc_locked": _yes_no,
    "dispatch_method": _method,
    "cycle_cost_per_mwh": _number(0.0),
    "cycle_target_per_day": _number(0.05, 5.0),
    "price_column": str,
    "day_ahead_price_column": str,
    "carbon_column": str,
    "carbon_units": _units,
    "carbon_price_per_tonne": _number(0.0),
}


def read_run_file(data):
    """Read a CSV with optional settings. Returns ``(frame, settings, problems)``.

    ``settings`` holds only the recognized keys that were present and valid. ``problems``
    lists, in words, recognized keys whose value could not be used. Other comment lines are
    ignored, because exports carry many that are not settings.
    """
    lines = data.decode("utf-8-sig", errors="replace").splitlines()
    n = 0
    settings, problems = {}, []
    while n < len(lines) and (lines[n].lstrip().lstrip('"').startswith("#") or not lines[n].strip(" ,")):
        # Excel pads short rows with commas and may quote the line.
        text = lines[n].strip().rstrip(",").strip('"').lstrip("#").strip()
        n += 1
        key, colon, value = text.partition(":")
        key, value = key.strip().lower(), value.strip()
        if not colon or key not in KEYS or value.lower() in _EMPTY:
            continue
        try:
            settings[key] = KEYS[key](value)
        except (ValueError, KeyError):
            problems.append(f"{key} = '{value}'")
    energy = settings.get("energy_mwh")
    for key in ("soc_init_mwh", "soc_min_mwh"):
        if key in settings and (energy is None or settings[key] > energy):
            problems.append(f"{key} = '{settings.pop(key):g}' (needs an energy_mwh at least that large)")
    return pd.read_csv(io.BytesIO(data), skiprows=n), settings, problems
