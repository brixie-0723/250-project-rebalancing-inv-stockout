from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import yaml
from .config import merge,validate
from .demand import make_world
from .simulation import simulate


def networks(c):
    path=c['network']['calibration_file']
    if path:
        return json.loads(Path(path).read_text())['networks']
    mu=c['network']['means']; return [{'id':'synthetic','city':'synthetic','product':'synthetic','store_ids':[str(i) for i in range(len(mu))],'means':mu}]


def override_at(key,value):
    d=value
    for k in reversed(key.split('.')): d={k:d}
    return d


def jobs(c, selected, sweep, phase):
    variants=[('base',{})]
    if sweep:
        variants.extend((f'{k}={json.dumps(v,separators=(",",":"))}',override_at(k,v)) for k,values in c.get('sweep',{}).items() for v in values)
    for name in selected:
        for variant,ov in variants:
            config = merge(merge(c, c['scenarios'][name]), ov)
            # Window-independent benchmarks need only be evaluated at the base window.
            sim = config['simulation']
            if 'window' in ov.get('estimation', {}) and 'window_sweep_policies' in sim:
                sim['policies'] = sim['window_sweep_policies']
            validate(config)
            for net in networks(config):
                for rep in range(config['simulation']['replications']):
                    base_seed=config['simulation']['seed' if phase=='evaluation' else 'tuning_seed']
                    # Common random streams across scenarios/variants where generator permits.
                    import zlib
                    seed=int(np.random.SeedSequence([base_seed,zlib.crc32(net['id'].encode()),rep]).generate_state(1)[0])
                    md={'scenario':name,'variant':variant,'window':config['estimation']['window'],'network':net['id'],'city':net['city'],'product':net['product'],'replication':rep,'seed':seed,'phase':phase}
                    yield config,net,seed,md


def task(job):
    c,net,seed,md=job; world=make_world(c,net,seed); metrics=[]; daily=[]
    for policy in c['simulation']['policies']:
        m,d=simulate(c,world,policy,md,net['store_ids']); metrics.append(m); daily.extend(d)
    return metrics,daily


def summarize(df):
    keys=['scenario','variant','network','policy']; measures=['total_cost','fill_rate','stockout_rate','censor_rate','transfer_units','average_end_inventory','terminal_inventory','forecast_rmse','bound_hit_rate']
    if 'forecast_bias' in df:
        measures.append('forecast_bias')
    measures.extend(k for k in ('recovery_fallback_rate', 'recovery_rmse_censored') if k in df)
    summary=df.groupby(keys,dropna=False)[measures].agg(['mean','std','count']); summary.columns=['_'.join(x) for x in summary.columns]
    summary=summary.reset_index()
    paired=[]
    for group,g in df.groupby(['scenario','variant','network']):
        for measure in ['total_cost','fill_rate','stockout_rate','forecast_rmse']:
            p=g.pivot(index='replication',columns='policy',values=measure)
            for baseline, treatment in [('naive', 'censored'), ('ssa_naive', 'ssa_aware'), ('censored', 'ssa_aware')]:
                if not {baseline, treatment}<=set(p): continue
                delta=(p[treatment]-p[baseline]).dropna(); n=len(delta)
                if not n: continue
                mean=delta.mean(); half=student_t.ppf(.975,n-1)*delta.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
                paired.append(dict(zip(['scenario','variant','network'],group),baseline=baseline,treatment=treatment,metric=measure,n=n,mean_difference=mean,ci_low=mean-half,ci_high=mean+half))
    return summary,pd.DataFrame(paired)


def run(c,output,selected=None,sweep=False,phase='evaluation'):
    validate(c); out=Path(output); out.mkdir(parents=True,exist_ok=True)
    chosen=list(selected or c['scenarios']); all_jobs=list(jobs(c,chosen,sweep,phase))
    if not all_jobs: raise ValueError('No jobs generated')
    metrics=[]; daily_path=out/'daily.csv.gz'
    if daily_path.exists(): daily_path.unlink()
    pool=ProcessPoolExecutor(max_workers=c['simulation']['workers']) if c['simulation']['workers']>1 else None
    try:
        results=pool.map(task,all_jobs,chunksize=1) if pool else map(task,all_jobs)
        for j,(m,d) in enumerate(results,1):
            metrics.extend(m)
            if d: pd.DataFrame(d).to_csv(daily_path,index=False,mode='a',header=not daily_path.exists(),compression='gzip')
            if j%max(1,len(all_jobs)//10)==0 or j==len(all_jobs): print(f'{j}/{len(all_jobs)} jobs',flush=True)
    finally:
        if pool: pool.shutdown()
    df = pd.DataFrame(metrics)
    save_results(c, out, chosen, sweep, phase, all_jobs, df)
    return df


def save_results(c, out, chosen, sweep, phase, all_jobs, df):
    df.to_csv(out/'replications.csv', index=False)
    summary,paired=summarize(df); summary.to_csv(out/'summary.csv',index=False); paired.to_csv(out/'paired_differences.csv',index=False)
    # Audit the actual sampled networks and effective per-job configs, not just a path.
    manifest={}
    for cfg,net,seed,md in all_jobs:
        key='|'.join([md['scenario'],md['variant'],md['network']]); manifest[key]={'config':cfg,'network':net}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    (out/'run.json').write_text(json.dumps({'phase':phase,'scenarios':chosen,'sweep':sweep,'jobs':len(all_jobs)},indent=2))
