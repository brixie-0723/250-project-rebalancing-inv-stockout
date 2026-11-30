"""Chronological donor recovery and weighted empirical demand scenarios.

No distribution family is fitted. Donors are prior exact observations, never
previous imputations. Recovered values are frozen at each day's close.
"""
import numpy as np


class SSA:
    def __init__(self, cfg, window, aware):
        self.cfg = cfg
        self.window = window
        self.aware = aware
        self.sales, self.inventory, self.support, self.fallback = [], [], [], []

    def observe(self, sales, inventory):
        y = np.asarray(sales, dtype=float).copy()
        opening = np.asarray(inventory, dtype=float).copy()
        recovered = y.copy()
        fallback = np.zeros(len(y), dtype=bool)
        t = len(self.sales)
        if self.aware:
            start = max(0, t - self.cfg['recovery_window'])
            days = np.arange(start, t)
            if len(days):
                history = np.asarray(self.sales[start:t])
                stocks = np.asarray(self.inventory[start:t])
                log_weights = (-self.cfg['recovery_gamma'] * (t-days)
                               -self.cfg['recovery_weekday_penalty'] * (days % 7 != t % 7))
            for i in np.flatnonzero(y == opening):
                eligible = ((history[:, i] < stocks[:, i]) &
                            (history[:, i] >= opening[i])) if len(days) else np.zeros(0, bool)
                if eligible.any():
                    scores = log_weights[eligible]
                    weights = np.exp(scores - scores.max())
                    recovered[i] = np.average(history[eligible, i], weights=weights)
                else:
                    recovered[i] = opening[i]
                    fallback[i] = True
        self.sales.append(y)
        self.inventory.append(opening)
        self.support.append(recovered)
        self.fallback.append(fallback)

    def scenarios(self):
        """Forecast the next day from observations available at this close."""
        t = len(self.support)
        if not t:
            raise ValueError('SSA needs observations before forecasting')
        days = np.arange(max(0, t-self.window), t)
        scores = (-self.cfg['forecast_gamma'] * (t-days)
                  -self.cfg['forecast_weekday_penalty'] * (days % 7 != t % 7))
        weights = np.exp(scores - scores.max())
        weights /= weights.sum()
        return np.asarray(self.support)[days].copy(), weights


def empirical_marginal(support, weights, holding, shortage):
    """Exact C(q+1)-C(q), including fractional recovered demand support."""
    support = np.asarray(support, dtype=float)
    weights = np.asarray(weights, dtype=float)
    def marginal(store, inventory):
        q = np.asarray(inventory)
        served_increment = np.clip(support[:, store, None] - q, 0, 1)
        # This small reduction should not launch a multithreaded BLAS operation
        # inside every store/day of each parallel simulation worker.
        expectation = np.sum(weights[:, None] * served_increment, axis=0)
        return holding - (holding + shortage) * expectation
    return marginal
