from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from rebalance.config import load, merge, validate
from rebalance.ssa import SSA, empirical_marginal
from rebalance.optimization import optimize, transfer_cost
from rebalance.experiments import jobs, task, summarize


C = load(Path(__file__).parents[1] / 'configs/ssa.yaml')


def test_recovery_uses_only_prior_exact_eligible_donors_and_freezes():
    learner = SSA(C['ssa'], 3, True)
    for y, stock in [(4, 5), (8, 9), (6, 6)]:
        learner.observe([y], [stock])
    assert learner.support[-1][0] == 8
    learner.observe([7], [7])
    # The recovered 8 from day 2 is not an exact donor.
    assert learner.support[-1][0] == 8
    frozen = np.asarray(learner.support).copy()
    learner.observe([100], [101])
    assert np.array_equal(learner.support[:-1], frozen)
    learner.observe([200], [200])
    assert learner.support[-1][0] == 200 and learner.fallback[-1][0]


def test_zero_stock_and_no_donor_are_flagged_lower_bounds():
    learner = SSA(C['ssa'], 3, True)
    learner.observe([0], [0])
    assert learner.fallback[-1][0] and learner.support[-1][0] == 0
    learner.observe([5], [6])
    learner.observe([0], [0])
    assert learner.support[-1][0] == 5 and not learner.fallback[-1][0]


def test_imputed_records_are_not_reused_as_exact_donors():
    learner = SSA(C['ssa'], 4, True)
    for y, opening in [(8, 9), (12, 13), (10, 10), (7, 7)]:
        learner.observe([y], [opening])
    assert learner.support[-2][0] == 12
    assert learner.support[-1][0] == 10  # average of raw exact 8 and 12 only


def test_scenarios_weights_window_and_calendar_similarity():
    cfg = dict(C['ssa'], forecast_gamma=0.1, forecast_weekday_penalty=2.)
    learner = SSA(cfg, 7, False)
    for day in range(8):
        learner.observe([day], [day+1])
    support, weights = learner.scenarios()
    assert np.array_equal(support[:, 0], np.arange(1, 8))
    expected = np.exp(-.1*(8-np.arange(1, 8))-2*(np.arange(1, 8)%7 != 8%7))
    assert np.allclose(weights, expected/expected.sum()) and np.isclose(weights.sum(), 1)
    # Updating the returned support must not change the historical archive.
    support[:] = 1000
    assert learner.support[-1][0] == 7


def test_fractional_scenarios_optimizer_matches_direct_cost_enumeration():
    c = merge(C, {'network': {'arc_capacity': 3, 'total_capacity': 3}})
    support = np.array([[.25, 5.5], [2.75, 7.25]])
    weights = np.array([.4, .6])
    e, receipts = np.array([4, 1]), np.array([1, 1])
    h, b = c['costs']['holding'], c['costs']['shortage']
    marginal = empirical_marginal(support, weights, h, b)
    def value(x):
        q = e + x.sum(axis=0) - x.sum(axis=1) + receipts
        costs = h*np.maximum(q-support, 0) + b*np.maximum(support-q, 0)
        return transfer_cost(x, c) + weights @ costs.sum(axis=1)
    possibilities = [np.array([[0, a], [b, 0]]) for a in range(4) for b in range(2) if a+b<=3]
    actual = optimize(e, receipts, c, marginal_cost=marginal)
    assert np.isclose(value(actual), min(map(value, possibilities)))
    q = np.arange(8)
    direct = lambda q: weights @ (h*np.maximum(q-support[:, 0, None], 0)+b*np.maximum(support[:, 0, None]-q, 0))
    assert np.allclose(marginal(0, q), direct(q+1)-direct(q))


def test_ssa_simulation_common_world_accounting_and_paired_results():
    c = merge(C, {'simulation': {'days': 10, 'replications': 1, 'save_daily': True}})
    metrics, daily = task(next(jobs(c, ['stationary'], False, 'evaluation')))
    df, rows = pd.DataFrame(metrics), pd.DataFrame(daily)
    assert df.demand.nunique() == df.replenishment_units.nunique() == 1
    assert np.allclose(df.total_cost, df.holding_cost+df.shortage_cost+df.transfer_cost)
    assert (rows.sales+rows.shortage == rows.demand).all()
    assert (rows.sales+rows.ending == rows.opening).all()
    aware = rows[rows.policy == 'ssa_aware']
    assert (aware.recovered_demand >= aware.sales).all()
    _, pairs = summarize(df)
    assert set(zip(pairs.baseline, pairs.treatment)) == {('naive', 'censored'), ('ssa_naive', 'ssa_aware'), ('censored', 'ssa_aware')}
    assert 0 <= df.set_index('policy').loc['ssa_aware', 'recovery_fallback_rate'] <= 1


def test_recovery_prefix_validation():
    validate(C)
    for name in ('ssa_empirical_in_stock.yaml', 'ssa_empirical_replay.yaml'):
        cfg = load(Path(__file__).parents[1] / 'configs' / name)
        validate(cfg)
        assert 'stationary' not in cfg['scenarios']
    with pytest.raises(ValueError, match='recovery_window'):
        validate(merge(C, {'simulation': {'warmup': 60}}))


@pytest.mark.parametrize("design, count, days, windows", [
    ("in_stock_50_50", 13, 45, [14, 7, 28, 60]),
    ("replay_50_50", 51, 45, [14, 7, 28, 60]),
    ("replay_25_75", 50, 68, [14, 7, 28, 60]),
    ("in_stock", 30, 23, [28, 7, 14, 60]),
    ("replay", 51, 23, [28, 7, 14, 60]),
])
def test_split_jobs(design, count, days, windows, monkeypatch):
    monkeypatch.chdir(Path(__file__).parents[1])
    config = load(f"configs/ssa_empirical_{design}.yaml")
    learners = {"naive", "censored", "ssa_naive", "ssa_aware"}
    seeds = {}
    for cfg, net, seed, md in jobs(config, config["scenarios"], True, "evaluation"):
        sim = cfg["simulation"]
        assert sim["days"] == len(net["replay"]["dates"]) == days
        assert sim["warmup"] == 120
        w = md["window"]
        assert set(sim["policies"]) == learners | {"none", "oracle"}
        seeds.setdefault(w, []).append((md["scenario"], net["id"], seed))
    assert list(seeds) == windows
    assert len(set(seeds[14])) == 2 * count * 10
    assert all(batch == seeds[14] for batch in seeds.values())
