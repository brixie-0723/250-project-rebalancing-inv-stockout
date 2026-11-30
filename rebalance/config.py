from copy import deepcopy
from pathlib import Path
import yaml
import numpy as np


def merge(base, override):
    out = deepcopy(base)
    for k, v in override.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else deepcopy(v)
    return out


def load(path):
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    parent = raw.pop('extends', None)
    return merge(load(path.parent / parent), raw) if parent else raw


def validate(c):
    s, e, d, inv = (c[k] for k in ('simulation','estimation','demand','inventory'))
    if min(s['days'], s['replications'], s['workers'], e['window']) < 1 or s['warmup'] < e['window']:
        raise ValueError('Positive days/replications/window and warmup >= window required')
    if not 0 < e['min_rate'] < e['max_rate'] or not e['min_rate'] <= e['fallback_rate'] <= e['max_rate']:
        raise ValueError('Invalid estimation bounds/fallback')
    if not 0 <= d['correlation'] <= 1 or not -1 < d['ar1'] < 1 or d['log_sigma'] < 0:
        raise ValueError('Invalid demand correlation, AR coefficient or sigma')
    if 'replay_source' in d and (d['replay_source'] != 'observed' or 'replay_imputation' in d):
        raise ValueError('Observed replay requires replay_source: observed without imputation')
    if 'replay_imputation' in d and d['replay_imputation'] not in ('low', 'central', 'high'):
        raise ValueError('Replay imputation must be low, central or high')
    if d['distribution'] not in ('poisson','negative_binomial','mixture'):
        raise ValueError('Unknown demand distribution')
    if d['nb_size'] <= 0 or not 0 <= d['mixture_strength'] < 1:
        raise ValueError('Invalid distribution parameter')
    if 'spike_days' in d and (type(d['spike_days']) is not int or d['spike_days'] < 1):
        raise ValueError('spike_days must be a positive integer')
    if d['shift_kind'] not in ('none','step','drift','spike') or not 0 <= d['shift_start'] < 1 or not 0 < d['shift_duration'] <= 1 or d['shift_strength'] < 0 or d['aggregate_spike'] < 0:
        raise ValueError('Invalid shift parameters')
    if len(d['weekday_factors']) != 7 or min(d['weekday_factors']) <= 0:
        raise ValueError('Seven positive weekday factors required')
    if inv['coverage'] < 0 or inv['initial_coverage'] < 0 or inv['replenishment_noise'] < 0 or inv['supply_tilt'] < 0:
        raise ValueError('Invalid supply settings')
    if inv['initial_coverage'] == 0 and inv['coverage'] == 0:
        raise ValueError('No inventory supply')
    if min(c['costs'].values()) < 0 or c['costs']['holding']+c['costs']['shortage'] <= 0:
        raise ValueError('Costs must be nonnegative; holding + shortage > 0')
    for k in ('arc_capacity','total_capacity','store_capacity'):
        v=c['network'][k]
        if v is not None and (v < 0 or int(v) != v): raise ValueError(f'Invalid {k}')
    if not set(s['policies']) <= {'none','naive','censored','oracle','ssa_naive','ssa_aware'} or not s['policies']:
        raise ValueError('Unknown/empty policy list')
    if set(s['policies']) & {'ssa_naive', 'ssa_aware'}:
        a = c['ssa']
        if type(a['recovery_window']) is not int or a['recovery_window'] < 1:
            raise ValueError('Positive integer SSA recovery_window required')
        for key in ('forecast_gamma', 'recovery_gamma', 'forecast_weekday_penalty', 'recovery_weekday_penalty'):
            if not np.isfinite(a[key]) or a[key] < 0:
                raise ValueError('SSA decay and similarity penalties must be finite and nonnegative')
        if 'ssa_aware' in s['policies'] and s['warmup'] < e['window'] + a['recovery_window']:
            raise ValueError('SSA-aware warmup must cover recovery_window + forecast window')
    if not c['scenarios']: raise ValueError('No scenarios')
    if not 0 < e['decay'] <= 1: raise ValueError('Invalid decay')
    if s['seed']==s['tuning_seed']: raise ValueError('Tuning and evaluation seeds must differ')
