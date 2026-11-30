"""All demand/supply paths are generated before any policy is run."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import poisson, nbinom


@dataclass
class World:
    mean: np.ndarray
    demand: np.ndarray
    replenishment: np.ndarray
    initial: np.ndarray
    distribution: str
    nb_size: float
    mixture_strength: float

    replay_start: int | None = None

    def oracle_cdf(self, day, i, k):
        m = self.mean[day,i]
        if self.replay_start is not None and day >= self.replay_start:
            # The only count uncertainty conditional on a replay proxy is integer rounding.
            return np.clip(np.floor(k) + 1 - m, 0, 1)
        if self.distribution == 'negative_binomial':
            return nbinom.cdf(k, self.nb_size, self.nb_size/(self.nb_size+m))
        if self.distribution == 'mixture':
            a=self.mixture_strength
            return (poisson.cdf(k,m*(1-a))+poisson.cdf(k,m*(1+a)))/2
        return poisson.cdf(k,m)


def make_world(c, network, seed):
    rng=np.random.default_rng(seed)
    d, inv, sim = c['demand'],c['inventory'],c['simulation']
    mu=np.asarray(network['means'], dtype=float)
    if mu.ndim!=1 or len(mu)<2 or not np.isfinite(mu).all() or (mu<=0).any():
        raise ValueError('Need >=2 strictly positive finite store means')
    n=len(mu); w=sim['warmup']; T=w+sim['days']
    day=np.arange(T)-w
    start=int(d['shift_start']*sim['days']); dur=max(1,int(d['shift_duration']*sim['days']))
    if d['shift_kind'] == 'spike':
        dur = d.get('spike_days', dur)
    a=np.zeros(T)
    if d['shift_kind']=='step': a=(day>=start).astype(float)
    elif d['shift_kind']=='drift': a=np.clip((day-start+1)/dur,0,1)
    elif d['shift_kind']=='spike': a=((day>=start)&(day<start+dur)).astype(float)
    # Tilt spatial shares; exact aggregate preservation before random rate noise.
    tilt=np.linspace(-1,1,n)*d['shift_strength']
    rates=mu[None,:]*np.exp(a[:,None]*tilt)
    rates *= mu.sum()/rates.sum(axis=1,keepdims=True)
    factors=np.asarray(network.get('weekday_factors',d['weekday_factors']) if d['use_empirical_weekday'] else d['weekday_factors'],float)
    factors=factors/factors.mean()
    rates *= factors[np.arange(T)%7,None]*(1+d['aggregate_spike']*a[:,None])
    sigma=d['log_sigma']; corr=d['correlation']; phi=d['ar1']
    if d['use_empirical_correlation']: corr=float(np.clip(network.get('correlation_proxy',corr),0,0.95))
    if sigma:
        innovations=sigma*(np.sqrt(corr)*rng.normal(size=(T,1))+np.sqrt(1-corr)*rng.normal(size=(T,n)))
        z=innovations.copy()
        for t in range(1,T): z[t]=phi*z[t-1]+np.sqrt(1-phi**2)*innovations[t]
        rates*=np.exp(z-sigma**2/2)
    dist=d['distribution']; k=d['nb_size']; mix=d['mixture_strength']
    if dist=='poisson': D=rng.poisson(rates)
    elif dist=='negative_binomial': D=rng.negative_binomial(k,k/(k+rates))
    else: D=rng.poisson(rates*(1+mix*rng.choice([-1,1],size=rates.shape)))
    replay_start = None
    replay_key = d.get('replay_source', d.get('replay_imputation'))
    if replay_key is not None:
        replay = network.get('replay')
        if not replay or replay_key not in replay:
            flag = '--in-stock-replay' if replay_key == 'observed' else '--include-replay'
            raise ValueError(f'Replay needs calibration with {flag}')
        proxy = np.asarray(replay[replay_key], dtype=float)
        if proxy.shape != (len(replay['dates']), n) or len(proxy) < T-w:
            raise ValueError('Replay horizon exceeds aligned calibration data or store dimensions differ')
        if not np.isfinite(proxy).all() or (proxy < 0).any():
            raise ValueError('Replay demand proxies must be nonnegative and finite')
        replay_start = w
        rates[w:] = proxy[:T-w]
        D[w:] = np.floor(rates[w:]) + (rng.random(rates[w:].shape) < rates[w:] % 1)
    supply=mu*np.exp(-inv['supply_tilt']*np.linspace(-1,1,n)); supply*=mu.sum()/supply.sum()
    receipts=np.broadcast_to(inv['coverage']*supply,(T,n)).copy()
    s=inv['replenishment_noise']
    if s: receipts*=np.exp(s*rng.normal(size=receipts.shape)-s*s/2)
    # Randomized rounding avoids systematic rounding bias for small stores.
    receipts=np.floor(receipts).astype(int)+(rng.random(receipts.shape)<(receipts%1))
    initial=np.rint(inv['initial_coverage']*mu).astype(int)
    receipts[0]=0  # initial opening inventory already includes all day-0 stock
    return World(rates,D,receipts,initial,dist,k,mix,replay_start)
