from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson
from scipy.optimize import minimize_scalar
from rebalance.config import load,merge
from rebalance.estimation import estimate
from rebalance.optimization import optimize,transfer_cost
from rebalance.demand import make_world
from rebalance.experiments import networks,task,jobs,summarize
from rebalance.calibration import prepare_networks

C=load(Path(__file__).parents[1]/'configs/smoke.yaml')

def test_censored_likelihood():
    y=np.array([15,10,17,8,18])[:,None]; I=np.array([20,10,20,8,20])[:,None]; cfg=C['estimation']
    naive,_=estimate(y,I,cfg,'naive'); cens,_=estimate(y,I,cfg,'censored')
    target=minimize_scalar(lambda l:-(poisson.logpmf([15,17,18],l).sum()+poisson.logsf([9,7],l).sum()),bounds=(.1,80),method='bounded').x
    assert np.isclose(naive[0],13.6) and np.isclose(cens[0],target,atol=1e-5)
    a,s=estimate(np.array([[0],[0]]),np.array([[0],[0]]),cfg,'censored'); assert a[0]==cfg['fallback_rate'] and s[0]=='no_exposure'
    a,s=estimate(np.array([[2],[3]]),np.array([[2],[3]]),cfg,'censored'); assert a[0]==cfg['max_rate'] and s[0]=='all_censored_bound'

def test_no_censor_agreement():
    y=np.array([[1,3],[2,4],[3,1]]); I=y+5
    a,_=estimate(y,I,C['estimation'],'naive'); b,_=estimate(y,I,C['estimation'],'censored'); assert np.allclose(a,b)

def test_exact_optimizer_against_enumeration():
    c=merge(C,{'network':{'arc_capacity':3,'total_capacity':3}}); e=np.array([4,1]); r=np.array([1,1]); rates=np.array([1.,7.])
    def val(x):
        q=e+x.sum(axis=0)-x.sum(axis=1)+r
        # Marginal cost sum, constant omitted.
        return transfer_cost(x,c)+sum(np.sum(6*poisson.cdf(np.arange(k),m)-5) for k,m in zip(q,rates))
    opts=[np.array([[0,a],[b,0]]) for a in range(4) for b in range(2) if a+b<=3]
    x=optimize(e,r,c,rates=rates); assert np.isclose(val(x),min(map(val,opts)))
    assert x[0,1]>0

def test_world_reproducible_and_spatial_shift_conserves_mean():
    c=merge(C,C['scenarios']['spatial_shift']); net=networks(c)[0]; w=make_world(c,net,123); w2=make_world(c,net,123)
    assert np.array_equal(w.demand,w2.demand); assert np.allclose(w.mean.sum(axis=1),sum(net['means'])); assert not np.allclose(w.mean[0],w.mean[-1])

def test_simulation_common_world_and_accounting():
    j=next(jobs(C,['stationary'],False,'evaluation')); m,d=task(j); df=pd.DataFrame(m); rows=pd.DataFrame(d)
    assert df.demand.nunique()==1 and df.replenishment_units.nunique()==1
    assert (rows.sales+rows.shortage==rows.demand).all() and (rows.sales+rows.ending==rows.opening).all()
    assert np.allclose(df.total_cost,df.holding_cost+df.shortage_cost+df.transfer_cost)
    for _,g in rows.groupby('policy'):
        agg=g.groupby('day')[['opening','ending','replenishment']].sum(); assert np.array_equal(agg.opening.iloc[1:],agg.ending.iloc[:-1].to_numpy()+agg.replenishment.iloc[1:].to_numpy())
    summary,paired=summarize(df); assert len(summary)==4 and len(paired)==4

def test_calibration_fixture():
    rows=[dict(city_id=c,store_id=i,product_id=1,dt=str(d.date()),sale_amount=float(i+1),stock_hour6_22_cnt=0) for c in [1,2] for i in range(6) for d in pd.date_range('2024-01-01',periods=30)]
    a=prepare_networks(pd.DataFrame(rows),n=3,per_city=2,min_days=10)
    assert len(a['networks'])==4 and all(len(set(n['store_ids']))==3 and np.isclose(np.mean(n['means']),20) for n in a['networks'])

def test_zero_transfer_capacity_same_cost():
    c=merge(C,{'network':{'total_capacity':0}}); m,_=task(next(jobs(c,['stationary'],False,'evaluation')))
    assert len({a['total_cost'] for a in m})==1 and all(a['transfer_units']==0 for a in m)

def test_extreme_tail_and_all_censored_safeguard():
    y=np.array([[1],[1000]]); I=np.array([[2],[1000]])
    x,status=estimate(y,I,C['estimation'],'censored'); assert np.isfinite(x[0]) and x[0]<=C['estimation']['max_rate']


def test_replay_uses_earlier_dates_and_preserves_store_alignment():
    dates = pd.date_range('2024-01-01', periods=23)
    records = []
    for day, date in enumerate(dates):
        for store in [2, 1]:
            if day == 22 and store == 1:
                continue  # Entirely missing record on the final day.
            sales = 10 * store + day // 7
            stockout = day == 21 and store == 2
            if day == 21:
                sales = 1 if stockout else 90
            records.append(dict(city_id=1, product_id=1, store_id=store, dt=date,
                                sale_amount=sales, stock_hour6_22_cnt=int(stockout)))
    data = prepare_networks(pd.DataFrame(records), n=2, per_city=1, min_days=10,
                            cutoff='2024-01-21', scale=1, include_replay=True)
    net = data['networks'][0]
    replay = net['replay']
    assert net['store_ids'] == ['1', '2']
    assert replay['dates'] == ['2024-01-22', '2024-01-23']
    assert replay['central'] == [[90, 21], [11, 23]]
    assert replay['stockout_days'] == [0, 1] and replay['missing_days'] == [1, 0]
    replay['central'][0][1] = 20.5  # fractional normalized sales after scaling
    c = merge(C, {'simulation': {'days': 2}, 'demand': {'replay_imputation': 'central'}})
    world = make_world(c, net, 15)
    assert np.array_equal(world.mean[-2:], replay['central'])
    assert np.array_equal(world.demand, make_world(c, net, 15).demand)
    assert np.array_equal(world.oracle_cdf(len(world.mean)-2, 1, np.array([19, 20, 21])), [0, .5, 1])
    assert world.demand[-2, 0] == 90 and world.demand[-2, 1] in (20, 21)


def test_upward_drift_and_experiment_defaults():
    root = Path(__file__).parents[1] / 'configs'
    base = load(root / 'base.yaml')
    empirical = load(root / 'empirical_replay.yaml')
    assert set(base['scenarios']) == {'stationary', 'spatial_shift', 'upward_drift', 'temporary_spike'}
    assert set(empirical['scenarios']) == {'historical_replay', 'historical_replay_low_inventory'}
    c = merge(base, base['scenarios']['upward_drift'])
    net = networks(c)[0]
    rates = make_world(c, net, 123).mean
    ratio = rates / np.asarray(net['means'])
    assert np.allclose(ratio[:60 + 54], 1)
    assert np.allclose(ratio[60 + 54], 1 + 0.30 / 90)
    assert np.allclose(ratio[-1], 1.30)
    assert np.all(np.diff(ratio, axis=0) >= -1e-12)


def test_in_stock_replay_excludes_flagged_and_missing_stores():
    dates = pd.date_range('2024-01-01', periods=6)
    rows = [dict(city_id=1, product_id=1, store_id=i, dt=date, sale_amount=i+day,
                 stock_hour6_22_cnt=int(i == 3 and day == 4))
            for i in range(1, 5) for day, date in enumerate(dates) if (i, day) != (4, 5)]
    cal = prepare_networks(pd.DataFrame(rows), n=2, per_city=1, min_days=2, scale=1,
                           cutoff='2024-01-04', in_stock_replay=True)
    net, = cal['networks']
    assert net['store_ids'] == ['1', '2'] and net['means'] == [2.5, 3.5]
    assert net['replay'] == {'dates': ['2024-01-05', '2024-01-06'], 'observed': [[5, 6], [6, 7]]}
    cfg = merge(C, {'simulation': {'days': 2}, 'demand': {'replay_source': 'observed'}})
    normal = make_world(cfg, net, 123)
    scarce = make_world(merge(cfg, {'inventory': {'initial_coverage': .75, 'coverage': .75}}), net, 123)
    assert np.array_equal(normal.demand, scarce.demand)
    assert np.array_equal(scarce.demand[-2:], net['replay']['observed'])
    assert scarce.replenishment.sum() < normal.replenishment.sum()

def test_spike_matches_permanent_shift_for_exactly_two_weeks():
    c = load(Path(__file__).parents[1] / 'configs/base.yaml')
    net = networks(c)[0]
    rates = {s: make_world(merge(c, c['scenarios'][s]), net, 42).mean[60:]
             for s in ('spatial_shift', 'temporary_spike', 'stationary')}
    assert np.allclose(rates['temporary_spike'][54:68], rates['spatial_shift'][54:68])
    assert np.allclose(rates['temporary_spike'][68:], rates['stationary'][68:])
    assert not np.allclose(rates['temporary_spike'][67], rates['temporary_spike'][68])
