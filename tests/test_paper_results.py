from pathlib import Path

import pandas as pd
import pytest

from rebalance.config import load
from rebalance.splits import DESIGNS, POLICIES, split_costs
from rebalance.transfer_sensitivity import evaluate

ROOT = Path(__file__).resolve().parents[1]


def test_published_splits():
    tables = []
    for design, split, networks, days in DESIGNS:
        path = ROOT / "outputs" / f"ssa_empirical_{design}" / "replications.csv"
        df = pd.read_csv(path, float_precision="round_trip")
        tables.append(split_costs(df, design, split, networks, days))
    actual = pd.concat(tables, ignore_index=True)
    expected = pd.read_csv(ROOT / "outputs/all_splits.csv")
    pd.testing.assert_frame_equal(actual, expected, check_names=False, rtol=1e-12)
    assert len(actual) == 40
    with pytest.raises(ValueError, match="Incomplete"):
        split_costs(df.iloc[1:], design, split, networks, days)


def test_transfer_sweep(tmp_path):
    config = load(ROOT / "configs/ssa_transfer_cost.yaml")
    config["simulation"].update(days=4, replications=2)
    evaluate(config, tmp_path)
    results = pd.read_csv(tmp_path / "replications.csv")
    assert len(results) == 3 * 2 * len(POLICIES)
    assert results.groupby("replication").seed.nunique().eq(1).all()
    summary = pd.read_csv(tmp_path / "transfer_cost_comparison.csv")
    assert set(summary.unit_transfer_cost) == {0.5, 2, 5.5}
    assert summary.groupby("unit_transfer_cost").policy.nunique().eq(6).all()
    timings = pd.read_csv(tmp_path / "timings.csv")
    assert timings.calls.tolist() == [4 * 2 * 5] * 3
