"""Tests for optional settings stored at the top of a run file."""

import os
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from run_settings import read_run_file

HERE = Path(__file__).parent
WEEK = (HERE / "test_data" / "ERCOT_EASTTX_week.csv").read_text()


def read(text):
    return read_run_file(text.encode())


def test_file_without_settings_reads_as_before():
    frame, settings, problems = read(WEEK)
    pd.testing.assert_frame_equal(frame, pd.read_csv(HERE / "test_data" / "ERCOT_EASTTX_week.csv"))
    assert settings == {} and problems == []


def test_settings_are_read_and_unknown_or_empty_ones_ignored():
    frame, settings, problems = read(
        "\ufeff# power_mw: 125\n# generated_utc: 2026-01-01T00:00:00Z\n# a note\n"
        "# cycle_target_per_day: n/a\n# terminal_soc_locked: True\n"
        "# dispatch_method: Day-ahead plan + real-time dispatch\n" + WEEK)
    assert settings == {"power_mw": 125.0, "terminal_soc_locked": True, "dispatch_method": "dam_rt"}
    assert problems == [] and len(frame) == 2016


def test_file_resaved_by_excel():
    _, settings, _ = read('# power_mw: 125,,,\n"# energy_mwh: 500",,,\n,,,\n' + WEEK)
    assert settings == {"power_mw": 125.0, "energy_mwh": 500.0}


def test_hash_inside_the_data_is_kept():
    frame, _, _ = read("# power_mw: 5\ntimestamp,lmp,node\n1/1/2026 0:00,10,UNIT #2\n")
    assert frame.node[0] == "UNIT #2"


@pytest.mark.parametrize("line", ["power_mw: lots", "power_mw: -5", "rte: 85", "energy_mwh: nan",
                                  "dispatch_method: magic", "terminal_soc_locked: maybe",
                                  "soc_init_mwh: 50"])
def test_unusable_values_are_reported_not_applied(line):
    _, settings, problems = read(f"# {line}\n" + WEEK)
    assert settings == {} and len(problems) == 1


def run_app(text, edit=None):
    from streamlit.testing.v1 import AppTest
    upload = mock.Mock(getvalue=lambda: text.encode())
    upload.name = "example.csv"
    here = os.getcwd()
    os.chdir(HERE)
    try:
        with mock.patch("streamlit.file_uploader", return_value=upload):
            at = AppTest.from_file("app.py", default_timeout=120).run()
            if edit:
                edit(at)
                at.run()
    finally:
        os.chdir(here)
    assert not at.exception, at.exception
    return {w.label: w.value for k in ("number_input", "slider", "radio", "checkbox")
            for w in getattr(at.sidebar, k)}, at


def test_app_uses_defaults_without_settings():
    v, at = run_app(WEEK)
    assert (v["Power (MW)"], v["Usable energy (MWh)"], v["Round-trip efficiency (%)"]) == (100, 400, 85)
    assert v["Initial SOC (% of energy)"] == 50 and v["Cycle cost ($/MWh discharged)"] == 15
    assert not at.info or "Settings read" not in at.info[0].value


def test_app_fills_the_sidebar_and_allows_changes():
    text = ("# power_mw: 125\n# energy_mwh: 1000\n# rte: 0.875\n# soc_init_mwh: 200\n"
            "# dispatch_method: Day-ahead plan + real-time dispatch\n# cycle_target_per_day: 0.6\n"
            "# carbon_price_per_tonne: 75\n# day_ahead_price_column: missing\n" + WEEK)
    v, at = run_app(text)
    assert (v["Power (MW)"], v["Usable energy (MWh)"], v["Round-trip efficiency (%)"]) == (125, 1000, 87.5)
    assert v["Initial SOC (% of energy)"] == 20 and v["Target cycles per day (Model A)"] == 0.6
    assert v["Dispatch Models A and B with"].startswith("Day-ahead")
    assert v["Marginal abatement cost ($/tonne CO2)"] == 75
    assert "does not contain: " not in at.info[0].value and "= missing" in at.warning[0].value
    v, _ = run_app(text, lambda at: next(
        n for n in at.sidebar.number_input if n.label == "Power (MW)").set_value(80.0))
    assert v["Power (MW)"] == 80


def test_file_cycle_cost_applies_only_to_its_own_method():
    text = "# dispatch_method: Perfect foresight\n# cycle_cost_per_mwh: 7\n" + WEEK
    label = "Cycle cost ($/MWh discharged)"
    assert run_app(text)[0][label] == 7
    v, _ = run_app(text, lambda at: next(r for r in at.sidebar.radio if r.label.startswith(
        "Dispatch Models")).set_value("Day-ahead plan + real-time dispatch"))
    assert v[label] == 10
