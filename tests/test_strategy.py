"""Run with:  pytest            (offline tests only)
             RUN_ONLINE=1 pytest (also checks Table 2 on real data)"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import strategy as s  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return s.demo_data()


def test_tilt_weights_keep_60_40():
    for tilt in (0, 0.1, 0.3):
        w = s.tilt_weights(tilt)
        assert np.isclose(sum(w.values()), 1)
        assert np.isclose(w["VTI"] + w["USMV"], 0.60)


def test_zero_tilt_equals_benchmark(demo):
    out = s.run_strategy(*demo, portfolio_weights=s.tilt_weights(0))
    p = out["summary"]["Portfolio"]
    assert p["Tracking error (annualised)"] < 1e-12
    assert pd.isna(p["Information ratio"])


def test_no_costs_when_cost_is_zero(demo):
    out = s.run_strategy(*demo, cost_rate=0.0)
    assert out["summary"].loc["Total trading costs (per USD 1)"].abs().max() == 0


def test_cumulative_starts_at_one(demo):
    out = s.run_strategy(*demo)
    assert np.allclose(out["cumulative"].iloc[0], 1.0)


def test_attribution_adds_up(demo):
    a = s.run_strategy(*demo)["attribution"]
    assert np.isclose(a["alpha"] + a["beta_effect"], a["active"])


def test_sweep_matches_single_run(demo):
    sweep = s.tilt_sweep(*demo, tilts=(0.10,))
    single = s.run_strategy(*demo)["summary"]["Portfolio"]
    for col in sweep.columns:
        assert np.isclose(sweep.loc[0.10, col], single[col], equal_nan=True)


def test_matches_prospectus_logic():
    rows = list(s.PROSPECTUS_RESULTS)
    summary = pd.DataFrame(
        [[p, np.nan if b is None else b] for p, b in s.PROSPECTUS_RESULTS.values()],
        index=rows, columns=["Portfolio", "Benchmark"])
    assert s.matches_prospectus(summary)
    summary.loc["Beta", "Portfolio"] = 0.9
    assert not s.matches_prospectus(summary)


@pytest.mark.skipif(not os.environ.get("RUN_ONLINE"), reason="needs internet")
def test_defaults_reproduce_table_2():
    out = s.run_strategy(*s.load_data())
    assert s.matches_prospectus(out["summary"]), out["summary"]
