"""Empirical proxies only: FRN does not report opening inventories or physical sales units."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

COLS=['city_id','store_id','product_id','dt','sale_amount','stock_hour6_22_cnt']


def read_frn(path=None):
    if path:
        p=Path(path)
        return pd.read_parquet(p,columns=COLS) if p.suffix=='.parquet' else pd.read_csv(p,usecols=COLS)
    from datasets import load_dataset
    return load_dataset('Dingdong-Inc/FreshRetailNet-50K',split='train').select_columns(COLS).to_pandas()


def prepare_networks(df, n=5, per_city=3, seed=12, min_days=14, target_mean=20., scale=None, train_fraction=.75, cutoff=None, cities=None, include_replay=False, in_stock_replay=False):
    if n<2 or per_city<1 or min_days<2 or not 0<train_fraction<=1 or target_mean<=0 or (scale is not None and scale<=0): raise ValueError('Invalid calibration settings')
    df=df[COLS].copy(); df['dt']=pd.to_datetime(df.dt)
    df=df.dropna(subset=COLS); df=df[(df.sale_amount>=0)&(df.stock_hour6_22_cnt>=0)]
    dates=np.sort(df.dt.unique()); end=pd.Timestamp(cutoff) if cutoff else pd.Timestamp(dates[max(0,int(len(dates)*train_fraction)-1)])
    if include_replay or in_stock_replay:
        calendar = pd.date_range(end + pd.Timedelta(days=1), df.dt.max(), freq='D')
        if calendar.empty:
            raise ValueError('Historical replay requires dates after the calibration cutoff')
        future = df[df.dt > end]
        held_out = future.groupby(['city_id', 'product_id'])
    df=df[df.dt<=end]; df['available']=df.stock_hour6_22_cnt.eq(0)
    # Do not treat zero-stockout business-hour records as proof of true daily demand.
    clean=df[df.available].copy()
    keys=['city_id','product_id','store_id']
    g=clean.groupby(keys).sale_amount.agg(['mean','count']).reset_index()
    g=g[(g['count']>=min_days)&(g['mean']>0)]
    if in_stock_replay:
        # Eligibility uses availability only. Calibration means and scales still use training dates.
        counts = future.groupby(keys).agg(days=('dt', 'nunique'), records=('dt', 'size'),
                                          max_stockout=('stock_hour6_22_cnt', 'max'))
        eligible = counts[(counts.days == len(calendar)) & (counts.records == len(calendar)) &
                          (counts.max_stockout == 0)]
        g = g.merge(eligible[[]], left_on=keys, right_index=True, how='inner')
    rng=np.random.default_rng(seed); nets=[]; skipped=[]
    for city in sorted(df.city_id.unique()):
        if cities is not None and str(city) not in cities: continue
        candidates=g[g.city_id==city]; groups={prod:a.reset_index(drop=True) for prod,a in candidates.groupby('product_id') if len(a)>=n}
        if not groups: skipped.append(str(city)); continue
        products=list(groups); seen=set()
        for j in range(per_city):
            sample=None
            for attempt in range(100):
                prod=products[int(rng.integers(len(products)))]; a=groups[prod]; chosen=a.iloc[rng.choice(len(a),size=n,replace=False)].sort_values('store_id')
                sig=(str(prod),tuple(chosen.store_id));
                if sig not in seen: seen.add(sig); sample=chosen; break
            if sample is None: break
            stores=sample.store_id.tolist(); raw=sample['mean'].to_numpy(); multiplier=scale if scale is not None else target_mean/raw.mean(); means=raw*multiplier
            sub=clean[(clean.city_id==city)&(clean.product_id==prod)&clean.store_id.isin(stores)].copy()
            sub['ratio']=sub.sale_amount/sub.store_id.map(dict(zip(stores,raw))); sub['weekday']=sub.dt.dt.dayofweek
            weekday=sub.groupby('weekday').ratio.mean().reindex(range(7)).fillna(1).clip(.2,5); weekday=weekday/weekday.mean()
            sub['residual']=sub.ratio/sub.weekday.map(weekday)
            wide=sub.pivot_table(index='dt',columns='store_id',values='residual'); corr=wide.corr(min_periods=7).to_numpy(); vals=corr[np.triu_indices_from(corr,k=1)]; vals=vals[np.isfinite(vals)]
            proxy=float(np.clip(vals.mean(),0,.95)) if len(vals) else None
            allrows=df[(df.city_id==city)&(df.product_id==prod)&df.store_id.isin(stores)]
            entry={'id':f'city-{city}-sample-{j}-sku-{prod}','city':str(city),'product':str(prod),'store_ids':list(map(str,stores)),'means':means.tolist(),'normalized_sales_means':raw.tolist(),'scale':float(multiplier),'weekday_factors':weekday.tolist(),'observed_business_hour_stockout_day_rate':float(1-allrows.available.mean()),'eligible_store_count':len(groups[prod]),'uncensored_proxy_days':sample['count'].tolist()}
            if proxy is not None: entry['correlation_proxy']=proxy
            if in_stock_replay:
                sales = held_out.get_group((city, prod))
                sales = sales[sales.store_id.isin(stores)].pivot(index='dt', columns='store_id', values='sale_amount')
                observed = sales.loc[calendar, stores] * multiplier
                entry['replay'] = {'dates': calendar.strftime('%Y-%m-%d').tolist(),
                                   'observed': observed.to_numpy().tolist()}
            elif include_replay:
                if (city, prod) not in held_out.groups:
                    raise ValueError(f'No replay observations for city {city}, product {prod}')
                entry['replay'] = prepare_replay(sub, held_out.get_group((city, prod)), stores, calendar, multiplier)
            nets.append(entry)
    if not nets: raise ValueError('No eligible city/product networks; reduce min_days or store count')
    return {'source':'Dingdong-Inc/FreshRetailNet-50K train (or local extract)','cutoff':str(end.date()),'method':'Mean normalized sales on days with zero reported business-hour stockouts; proxy, not recovered true demand','seed':seed,'stores_per_network':n,'requested_networks_per_city':per_city,'min_days':min_days,'target_mean':target_mean,'fixed_scale':scale,'skipped_cities':skipped,'networks':nets}


def prepare_replay(training, future, stores, calendar, scale):
    """Preserve the same calendar for every store. Fit all imputations before the cutoff."""
    future = future[future.store_id.isin(stores)]
    sales = future.pivot(index='dt', columns='store_id', values='sale_amount').reindex(index=calendar, columns=stores)
    hours = future.pivot(index='dt', columns='store_id', values='stock_hour6_22_cnt').reindex_like(sales)
    if sales.count().eq(0).any():
        raise ValueError('A selected store has no observed days in the replay period')
    observed = sales.to_numpy() * scale
    stockout = hours.to_numpy() > 0
    missing = sales.isna().to_numpy()
    result = {'dates': calendar.strftime('%Y-%m-%d').tolist(),
              'stockout_days': stockout.sum(axis=0).tolist(),
              'missing_days': missing.sum(axis=0).tolist()}
    by_weekday = training.groupby(['weekday', 'store_id']).sale_amount
    by_store = training.groupby('store_id').sale_amount
    weekday = by_weekday.median().unstack().reindex(columns=stores)
    fitted = weekday.reindex(calendar.dayofweek).fillna(by_store.median()).to_numpy() * scale
    # Stockout sales are a lower bound; an entirely missing day has no such bound.
    result['central'] = np.where(missing, fitted, np.where(stockout, np.maximum(observed, fitted), observed)).tolist()
    return result


def write_calibration(data,path):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(data,indent=2)); print(f'Wrote {len(data["networks"])} networks to {p}')
