"""Bounded rolling Poisson likelihood; observed sales and opening inventory only."""
import numpy as np
from scipy.stats import poisson
from scipy.optimize import brentq


def estimate(y, inventory, cfg, method, previous=None):
    y=np.asarray(y); I=np.asarray(inventory)
    if y.shape!=I.shape or y.ndim!=2 or len(y)==0 or np.any(y<0) or np.any(y>I) or np.any(y%1) or np.any(I%1):
        raise ValueError('Invalid observations')
    y=y[-cfg['window']:]; I=I[-cfg['window']:]
    w=cfg['decay']**np.arange(len(y)-1,-1,-1,dtype=float)
    if not 0<cfg['decay']<=1: raise ValueError('decay must be in (0,1]')
    lo,hi=cfg['min_rate'],cfg['max_rate']
    if method=='naive':
        a=np.clip(np.average(y,axis=0,weights=w),lo,hi)
        return a, np.full(len(a),'naive',dtype=object)
    if method!='censored': raise ValueError(method)
    ans=[]; status=[]
    for i in range(y.shape[1]):
        exact=y[:,i]<I[:,i]; cens=(~exact)&(I[:,i]>0)
        if not (exact|cens).any():
            ans.append(cfg['fallback_rate'] if previous is None else previous[i]); status.append('no_exposure'); continue
        if not cens.any():
            ans.append(np.clip(np.average(y[exact,i],weights=w[exact]),lo,hi)); status.append('uncensored'); continue
        if not exact.any():
            ans.append(hi); status.append('all_censored_bound'); continue
        a=np.sum(w[exact]*y[exact,i]); b=w[exact].sum()
        thresholds, index=np.unique(I[cens,i].astype(int),return_inverse=True)
        weights=np.bincount(index,weights=w[cens]); k=thresholds-1
        def score(lam):
            # d/dlambda log P(D>=I) = P(D=I-1)/P(D>=I).
            # Extreme tails may underflow: use the exact positive tail-series ratio.
            logsf=poisson.logsf(k,lam); logpmf=poisson.logpmf(k,lam)
            with np.errstate(over='ignore',invalid='ignore'):
                ratio=np.exp(logpmf-logsf)
            for idx in np.flatnonzero(~np.isfinite(ratio)):
                c=int(thresholds[idx]); term=lam/c; tail=term
                for j in range(1,10000):
                    term*=lam/(c+j); tail+=term
                    if term<=tail*1e-14: break
                ratio[idx]=1/tail
            return a/lam-b+np.dot(weights,ratio)
        if score(lo)<=0: val=lo; label='lower_bound'
        elif score(hi)>=0: val=hi; label='upper_bound'
        else: val=brentq(score,lo,hi,xtol=1e-7); label='interior'
        ans.append(val); status.append(label)
    return np.asarray(ans),np.asarray(status,dtype=object)
