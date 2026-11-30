import numpy as np
import pandas as pd
from .optimization import optimize, transfer_cost
from .estimation import estimate
from .ssa import SSA, empirical_marginal


def simulate(c, world, policy, metadata, store_ids):
    sim=c['simulation']; w=sim['warmup']; T=len(world.demand); n=len(store_ids)
    I=np.zeros((T,n),int); Y=I.copy(); end=I.copy(); I[0]=world.initial
    forecasts=np.full((T,n),np.nan); fit_status=np.full((T,n),'not_fit',object)
    cost=np.zeros(T); volumes=np.zeros(T,int); incoming=I.copy(); outgoing=I.copy(); donor_units=np.zeros(T,int); donor_stores=np.zeros(T,int); previous=None; rows=[]
    ssa = SSA(c['ssa'], c['estimation']['window'], policy == 'ssa_aware') if policy in ('ssa_naive', 'ssa_aware') else None
    # Common no-transfer warm-up. Last warm-up evening determines first evaluation allocation.
    for t in range(T):
        D=world.demand[t]; Y[t]=np.minimum(D,I[t]); end[t]=I[t]-Y[t]
        if ssa is not None:
            ssa.observe(Y[t], I[t])
        if t<T-1:
            r=world.replenishment[t+1]; x=np.zeros((n,n),int)
            if t>=w-1:
                if policy in ('naive','censored'):
                    previous, status=estimate(Y[:t+1],I[:t+1],c['estimation'],policy,previous)
                    forecasts[t+1]=previous; fit_status[t+1]=status
                    x=optimize(end[t],r,c,rates=previous)
                elif ssa is not None:
                    support, weights = ssa.scenarios()
                    forecasts[t+1] = weights @ support
                    fit_status[t+1] = 'ssa'
                    marginal = empirical_marginal(support, weights, c['costs']['holding'], c['costs']['shortage'])
                    x = optimize(end[t], r, c, marginal_cost=marginal)
                elif policy=='oracle':
                    forecasts[t+1]=world.mean[t+1]; fit_status[t+1]='oracle_rate'
                    x=optimize(end[t],r,c,cdf=lambda i,k:world.oracle_cdf(t+1,i,k))
            q=end[t]+x.sum(axis=0)-x.sum(axis=1)
            assert (q>=0).all() and q.sum()==end[t].sum()
            I[t+1]=q+r
            # Charge evening transfer to the day it serves. No terminal transfer.
            cost[t+1]=transfer_cost(x,c); volumes[t+1]=x.sum(); incoming[t+1]=x.sum(axis=0); outgoing[t+1]=x.sum(axis=1)
            donor_units[t+1]=end[t].sum(); donor_stores[t+1]=(end[t]>0).sum()
    E=slice(w,T); latent=world.demand[E]; sold=Y[E]; opening=I[E]; leftovers=end[E]; lost=latent-sold
    h,b=c['costs']['holding'],c['costs']['shortage']; f=forecasts[E]; status=fit_status[E]
    rmse=float(np.sqrt(np.mean((f-world.mean[E])**2))) if policy!='none' else np.nan
    bias=float(np.mean(f-world.mean[E])) if policy!='none' else np.nan
    mae=float(np.mean(np.abs(f-world.mean[E]))) if policy!='none' else np.nan
    out={**metadata,'policy':policy,'days':T-w,'stores':n,'demand':int(latent.sum()),'sales':int(sold.sum()),'shortage':int(lost.sum()),'fill_rate':sold.sum()/latent.sum() if latent.sum() else np.nan,'stockout_rate':float(np.mean(lost>0)),'censor_rate':float(np.mean(sold==opening)),'positive_inventory_censor_rate':float(np.sum((sold==opening)&(opening>0))/max(1,np.sum(opening>0))), 'zero_inventory_rate':float(np.mean(opening==0)), 'holding_cost':h*leftovers.sum(),'shortage_cost':b*lost.sum(),'transfer_cost':cost[E].sum(),'total_cost':h*leftovers.sum()+b*lost.sum()+cost[E].sum(),'transfer_units':int(volumes[E].sum()),'average_donor_inventory':float(donor_units[E].mean()),'average_donor_stores':float(donor_stores[E].mean()),'no_donor_rate':float(np.mean(donor_units[E]==0)),'average_end_inventory':float(leftovers.sum(axis=1).mean()),'terminal_inventory':int(leftovers[-1].sum()),'replenishment_units':int(world.replenishment[E].sum()),'forecast_rmse':rmse,'forecast_bias':bias,'forecast_mae':mae,'bound_hit_rate':float(np.mean(np.isin(status,['all_censored_bound','upper_bound']))) if policy=='censored' else np.nan,'no_exposure_rate':float(np.mean(status=='no_exposure')) if policy=='censored' else np.nan}
    out['recovery_fallback_rate'] = np.nan
    out['recovery_rmse_censored'] = np.nan
    if policy == 'ssa_aware':
        mask = sold == opening
        fallback = np.asarray(ssa.fallback)[E]
        out['recovery_fallback_rate'] = float(fallback.sum()/mask.sum()) if mask.any() else np.nan
        recovered = np.asarray(ssa.support)[E]
        out['recovery_rmse_censored'] = float(np.sqrt(np.mean((recovered[mask]-latent[mask])**2))) if mask.any() else np.nan
    if c['demand']['shift_kind'] == 'spike' and 'spike_days' in c['demand']:
        start = int(c['demand']['shift_start'] * (T-w))
        length = c['demand']['spike_days']
        daily_cost = h * leftovers.sum(axis=1) + b * lost.sum(axis=1) + cost[E]
        for label, first in [('spike', start), ('recovery', start + length)]:
            segment = daily_cost[first:first + length]
            out[label + '_cost_per_store_day'] = segment.mean() / n if len(segment) else np.nan
    if sim['save_daily']:
        for t in range(w,T):
            for i in range(n):
                rows.append({**metadata,'policy':policy,'day':t-w,'store':store_ids[i],'true_mean':world.mean[t,i],'forecast':forecasts[t,i],'fit_status':fit_status[t,i],'opening':I[t,i],'demand':world.demand[t,i],'sales':Y[t,i],'ending':end[t,i],'shortage':world.demand[t,i]-Y[t,i],'replenishment':world.replenishment[t,i],'incoming_transfer':incoming[t,i],'outgoing_transfer':outgoing[t,i],'network_transfer_cost':cost[t] if i==0 else 0,'network_transfer_units':volumes[t] if i==0 else 0})
                if ssa is not None:
                    rows[-1].update(recovered_demand=ssa.support[t][i], recovery_fallback=ssa.fallback[t][i])
    return out, rows
