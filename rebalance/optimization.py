"""Exact integer-inventory piecewise linear expected-cost optimization."""
import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix, vstack
from scipy.stats import poisson


def optimize(e, receipts, c, rates=None, cdf=None, marginal_cost=None):
    """Return x (integer transfers). CDF callable (store index, integer thresholds).

    Alternatively marginal_cost(i, q) supplies exact C_i(q+1)-C_i(q).
    This also handles fractional empirical scenarios without rounding them.

    Split unit inventory slots by increasing marginal cost; for integer transfers,
    continuous slots have an integral optimal filling. LP is tried first; fractional
    transfers trigger exact MILP (global transport budget can break integrality).
    """
    e=np.asarray(e,dtype=int); r=np.asarray(receipts,dtype=int); n=len(e)
    net, costs=c['network'],c['costs']; h,b=costs['holding'],costs['shortage']
    x=np.zeros((n,n),dtype=int)
    if not e.sum() or net['total_capacity']==0 or net['arc_capacity']==0: return x
    if cdf is None: cdf=lambda i,k: poisson.cdf(k,rates[i])
    if net['topology'] not in ('complete','ring'): raise ValueError('Invalid topology')
    arcs=[]; cap=[]; obj=[]
    for i in range(n):
        for j in range(n):
            if i==j or e[i]==0: continue
            dist=min(abs(i-j),n-abs(i-j))
            if net['topology']=='ring' and dist!=1: continue
            u=min(e[i],net['arc_capacity']) if net['arc_capacity'] is not None else e[i]
            if u:
                arcs.append((i,j)); cap.append(u); obj.append(costs['transfer']+costs['distance_cost']*dist)
    m=len(arcs)
    if not m: return x
    if net['total_capacity'] is not None: cap=[min(v,net['total_capacity']) for v in cap]
    # Outflow and balance constraints: q_i - inflow + outflow = e_i.
    er=[]; ec=[]; ev=[]; ur=[]; uc=[]; uv=[]
    incoming=np.zeros(n,dtype=int)
    for a,(i,j) in enumerate(arcs):
        er.extend([i,j]); ec.extend([a,a]); ev.extend([1,-1]); ur.append(i); uc.append(a); uv.append(1); incoming[j]+=cap[a]
    ub_rhs=list(e)
    if net['total_capacity'] is not None:
        ur.extend([n]*m); uc.extend(range(m)); uv.extend([1]*m); ub_rhs.append(net['total_capacity'])
    # Only include feasible residual-inventory slots; replenishment is fixed.
    for i in range(n):
        u=int(min(e.sum(),e[i]+incoming[i]))
        if net['total_capacity'] is not None: u=min(u,e[i]+net['total_capacity'])
        if net['store_capacity'] is not None: u=min(u,max(e[i],net['store_capacity']-r[i]))
        slots = r[i]+np.arange(u)
        marginal = ((h+b)*np.asarray(cdf(i,slots))-b if marginal_cost is None
                    else np.asarray(marginal_cost(i, slots)))
        start=len(obj); obj.extend(marginal.tolist()); cap.extend([1]*u)
        er.extend([i]*u); ec.extend(range(start,start+u)); ev.extend([1]*u)
    shape=(n,len(obj)); A=coo_matrix((ev,(er,ec)),shape=shape).tocsr()
    B=coo_matrix((uv,(ur,uc)),shape=(len(ub_rhs),len(obj))).tocsr()
    obj=np.asarray(obj); cap=np.asarray(cap); ub_rhs=np.asarray(ub_rhs)
    bounds=np.column_stack([np.zeros(len(obj)),cap])
    res=linprog(obj,A_ub=B,b_ub=ub_rhs,A_eq=A,b_eq=e,bounds=bounds,method='highs')
    if res.status==4:
        # Retry the same LP without presolve when HiGHS reports a numerical failure.
        res=linprog(obj,A_ub=B,b_ub=ub_rhs,A_eq=A,b_eq=e,bounds=bounds,method='highs-ipm',options={'presolve':False})
    if not res.success: raise RuntimeError('LP failed: '+res.message)
    if np.max(np.abs(res.x[:m]-np.rint(res.x[:m])))>1e-7:
        integrality=np.zeros(len(obj),dtype=int); integrality[:m]=1
        res=milp(obj,integrality=integrality,bounds=Bounds(0,cap),constraints=LinearConstraint(vstack([A,B]),np.r_[e,np.full(len(ub_rhs),-np.inf)],np.r_[e,ub_rhs]),options={'mip_rel_gap':0.0})
        if not res.success: raise RuntimeError('MILP failed: '+res.message)
    for a,(i,j) in enumerate(arcs): x[i,j]=int(round(res.x[a]))
    assert (x.sum(axis=1)<=e).all() and (x>=0).all()
    if net['total_capacity'] is not None: assert x.sum()<=net['total_capacity']
    return x


def transfer_cost(x,c):
    n=len(x); ix=np.arange(n); d=np.abs(ix[:,None]-ix[None,:]); d=np.minimum(d,n-d)
    return float(np.sum(x*(c['costs']['transfer']+c['costs']['distance_cost']*d)))
