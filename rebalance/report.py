from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(output):
    out=Path(output); df=pd.read_csv(out/'replications.csv')
    if 'window' in df and df.variant.str.startswith('estimation.window=').any():
        learners = df[df.policy.isin(['naive', 'censored']) &
                      (df.variant.eq('base') | df.variant.str.startswith('estimation.window='))].copy()
        learners['store_days'] = learners.stores * learners.days
        comparison = learners.groupby(['scenario', 'policy', 'window']).agg(
            cost=('total_cost', 'sum'), store_days=('store_days', 'sum'),
            sales=('sales', 'sum'), demand=('demand', 'sum'), runs=('seed', 'size'),
            networks=('network', 'nunique'))
        comparison['cost_per_store_day'] = comparison.cost / comparison.store_days
        comparison['fill_rate'] = comparison.sales / comparison.demand
        columns = ['runs', 'networks', 'cost_per_store_day', 'fill_rate']
        if 'forecast_bias' in learners:
            # Bias and squared error are averaged over the same store-days as cost.
            learners['bias_sum'] = learners.forecast_bias * learners.store_days
            learners['squared_error_sum'] = learners.forecast_rmse ** 2 * learners.store_days
            errors = learners.groupby(['scenario', 'policy', 'window'])[['bias_sum', 'squared_error_sum']].sum(min_count=1)
            comparison['forecast_bias'] = errors.bias_sum / comparison.store_days
            comparison['forecast_rmse'] = (errors.squared_error_sum / comparison.store_days) ** 0.5
            columns.extend(['forecast_bias', 'forecast_rmse'])
        comparison[columns].to_csv(out/'window_comparison.csv')
        if 'spike_cost_per_store_day' in df:
            stages = df.dropna(subset=['spike_cost_per_store_day']).groupby(['scenario', 'window', 'policy'])
            stages[['spike_cost_per_store_day', 'recovery_cost_per_store_day']].mean().to_csv(out/'spike_recovery.csv')
        if 'forecast_bias' in learners and learners.city.ne('synthetic').any():
            by_city = learners.groupby(['city', 'scenario', 'policy', 'window'])
            totals = by_city[['bias_sum', 'squared_error_sum', 'store_days', 'total_cost', 'sales', 'demand']].sum(min_count=1)
            totals['forecast_bias'] = totals.bias_sum / totals.store_days
            totals['forecast_rmse'] = (totals.squared_error_sum / totals.store_days) ** 0.5
            totals['cost_per_store_day'] = totals.total_cost / totals.store_days
            totals['fill_rate'] = totals.sales / totals.demand
            totals[['forecast_bias', 'forecast_rmse', 'fill_rate', 'cost_per_store_day']].to_csv(out/'city_comparison.csv')
        scenarios = comparison.index.get_level_values('scenario').unique()
        fig, axes = plt.subplots(1, len(scenarios), figsize=(4.3 * len(scenarios), 4), squeeze=False)
        for scenario, ax in zip(scenarios, axes[0]):
            costs = comparison.loc[scenario, 'cost_per_store_day'].unstack('policy')
            costs.plot(ax=ax, marker='o', xticks=costs.index)
            ax.set_title(scenario.replace('_', ' ').capitalize())
            ax.set_xlabel('Rolling window (days)')
            ax.set_ylabel('Cost per store-day')
        fig.tight_layout()
        fig.savefig(out/'window_costs.png', dpi=150)
        plt.close(fig)
    df=df[df.variant=='base'].copy()
    df['cost_per_store_day']=df.total_cost/(df.stores*df.days)
    for metric,label in [('cost_per_store_day','Cost per store-day'),('fill_rate','Demand fill rate'),('forecast_rmse','Rate forecast RMSE'),('censor_rate','Censoring frequency')]:
        table=df.groupby(['scenario','policy'])[metric].mean().unstack()
        if table.isna().all().all(): continue
        ax=table.plot.bar(figsize=(13,5),rot=35); ax.set_ylabel(label); ax.set_xlabel(''); ax.legend(title='Policy'); ax.figure.tight_layout(); ax.figure.savefig(out/(metric+'.png'),dpi=150); plt.close(ax.figure)
