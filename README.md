# Stockout-Aware Demand Learning for Daily Inventory Rebalancing

This repository studies how a retailer can learn demand from incomplete sales records and use that knowledge to move inventory between stores. It contains the simulator, demand estimators, overnight transfer optimizer, and experiments for the INDENG 250 project.

**Report results.** Tables 1 and 2 of the report use a 14-day forecast window. Table 2 uses the 50/50 observed-sales split with 13 networks. See the [synthetic results](outputs/ssa/window_comparison.csv), [all calendar splits](outputs/all_splits.csv), and [transfer-cost experiment](outputs/ssa_transfer_cost/transfer_cost_comparison.csv). Sections 5.2 and 5.3 of this README show additional 28-day comparisons, with the 75/25 split in Section 5.3. [Reproduction instructions](#calendar-splits-and-forecast-windows) cover all five eligible replay designs.

## 1. Research Objective

A store that sells out reveals less about demand than a store with stock left over. If it opens with ten units and sells all ten, demand could have been ten, fifteen, or more. Treating those ten sales as exact demand can lead to persistent underestimation, especially when demand is rising.

We study this problem in a network where stores can transfer their remaining inventory overnight. The project asks three questions:

1. Does accounting for stockout censoring improve transfer decisions?
2. When does a fitted parametric distribution perform better than a weighted empirical distribution, and when does the reverse hold?
3. How do rolling updates, changes in local demand, and transportation constraints affect the value of rebalancing?

Two learning routes feed the same transfer optimizer:

| | Parametric route (P) | Nonparametric route (NP) |
|---|---|---|
| Demand representation | A fitted Poisson distribution | A weighted distribution of historical demand estimates |
| Stockout treatment | Censored likelihood | Historical demand recovery before forecasting |
| Daily update | Refit on a rolling window | Recover the latest record and update SSA weights |

Comparisons within each route test the value of accounting for stockouts. Comparisons between routes evaluate the complete learning pipelines, including their different treatments of censored observations.

## 2. System Setting

The retailer sells one product across five stores. Inventory and transfers are integer quantities, unmet demand is lost, and customers do not switch stores in response to stockouts. Demand is generated before policies are evaluated and does not depend on their decisions.

Each day follows the same sequence:

```text
Sales → demand update at closing → overnight transfers → scheduled replenishment → next day's sales
```

A policy observes its own opening inventory and sales. When sales are below opening inventory, demand is observed exactly. A sellout provides only a lower bound; zero opening inventory provides no demand information. The evaluator retains latent demand to measure shortages, but the learning policies cannot access it.

Only closing stock can be transferred, and units received from another store cannot be forwarded during the same night. External replenishment is fixed in advance and arrives after transfers. The core model has no storage limit, intraday replenishment, pricing decision, or expiration. Holding cost measures the cost of carrying stock, not food waste.

Performance is measured by cumulative holding, shortage, and transportation costs. The default unit costs are 1, 5, and 0.5, respectively. Each directed lane can carry 15 units per night, with a network-wide limit of 25 units.

## 3. Demand Learning Methods

### 3.1 Parametric Route: Rolling Poisson Estimation

**P-naive** fits the Poisson rate using recent sales as if they were exact demand. With equal weights, this is simply the mean sales over the forecast window.

**P-aware** fits the rate using a censored likelihood. An uncensored record contributes the probability of its observed sales; a sellout at opening inventory `I` contributes `P(D >= I)`. For integer demand, this includes demand equal to inventory. Zero-inventory observations do not affect the likelihood.

Both estimators update each evening. The default rate bounds are 0.0001 and 150. If a window contains no informative observations, P-aware retains its previous estimate, or uses the initial fallback rate of 15. If every informative observation is censored, the estimate reaches the upper bound. The experiment records how often this happens.

Both parametric policies fit a Poisson rate at each store, even when the simulator generates demand from a different distribution. See [estimation.py](rebalance/estimation.py).

### 3.2 Nonparametric Route: Recovery Followed by SSA

**NP-naive** uses recent sales as the support of an empirical demand distribution. **NP-aware** first estimates demand for censored records, then uses the recovered history for forecasting.

Recovery proceeds chronologically. For a censored day, eligible donors are earlier days at the same store when demand was observed exactly and was at least the censored day's opening inventory. NP-aware takes a weighted average of these donors. If none is available, it keeps the inventory threshold as a lower-bound estimate and flags the record as a fallback. A fallback of zero does not establish that demand was zero.

Recovered values are frozen after that day's close. They are never treated as exact observations when recovering later records. The current recovery lookback is 60 days.

Similar Scenario Average (SSA) assigns forecast weights according to recency and optional weekday similarity:

```text
weight ∝ exp(-forecast_gamma × age
             - forecast_weekday_penalty × weekday_mismatch)
```

Recovery has separate decay and weekday parameters. The reported experiments set all four penalties to zero, giving the equal-weight, history-only special case of SSA. They do not use weather, promotions, or a tuned contextual forecasting model. The donor recovery rule is a project baseline motivated by the recovery-then-forecasting approach in FreshRetailNet, rather than a reproduction of that paper's recovery models. See [ssa.py](rebalance/ssa.py).

### 3.3 Shared Predictive Interface

Both routes provide a predictive distribution for each store. The parametric route supplies a Poisson distribution; the nonparametric route supplies historical scenario values and their normalized weights. The optimizer evaluates expected inventory costs under these distributions, rather than using only their means.

Donor averages can be fractional even though physical inventory is integer. These values remain fractional when their costs are evaluated. This avoids changing the recovered distribution through rounding.

## 4. Shared Rebalancing Optimization

Each evening, the optimizer selects transfers to minimize transportation cost plus expected next-day holding and shortage costs. The same transfer plan must serve all possible next-day demand outcomes. Outbound shipments cannot exceed a store's closing stock, and both lane and total transport capacities must be respected.

The implementation calculates the expected cost change from adding one unit of inventory. It uses the Poisson CDF for route P and a weighted sum over empirical scenarios for route NP. The resulting piecewise-linear problem is solved as an LP first; if the transfer solution is fractional, an MILP enforces integer shipments.

Both approaches use the same transfer constraints and solver settings. The Poisson calculation evaluates expected costs directly, without sampling additional demand scenarios.

The problem is solved again each evening using current stock. It considers the next selling day, so it is not an exact solution to the full multi-period inventory problem. See [optimization.py](rebalance/optimization.py) and [simulation.py](rebalance/simulation.py).

## 5. Experimental Design and Results

We evaluate the policies on two sources of demand data. Section 5.2 uses entirely simulated demand to study controlled changes in demand over time. Section 5.3 uses FreshRetailNet sales records in a simulated inventory system. Each section presents its own design, results, and output files.

### 5.1 Policies and Fair Comparisons

| Policy | Code name | Information used |
|---|---|---|
| P-naive | `naive` | Recent sales treated as exact demand |
| P-aware | `censored` | Recent sales and inventory thresholds |
| NP-naive | `ssa_naive` | Recent sales as empirical scenarios |
| NP-aware | `ssa_aware` | Chronologically recovered demand scenarios |
| No transfer | `none` | Leaves all inventory at its current store |
| Distribution-informed oracle | `oracle` | Knows the simulator's next-day demand distribution |

The oracle uses the same one-day optimizer and physical constraints. It is an information benchmark, not a multi-period optimum. In the empirical replay, it knows the next-day demand proxy and its randomized-rounding distribution.

Within each setting, policies share latent demand, replenishment, initial stock, and warm-up observations. Once transfers begin, their inventory paths and stockout feedback can differ. The forecast window varies over 7, 14, 28, and 60 days. The recovery lookback remains fixed at 60 days. Evaluation and tuning seeds are separate.

All six policies in the report share a 120-day warm-up, which provides 60 days of donor history before the longest forecast window. The separate Poisson-only experiments use a 60-day warm-up. Changing the warm-up changes simulated paths, so comparisons across policies use only the matched 120-day experiments.

### Evaluation Metrics

The main operational measures are cost per store-day and fill rate, the fraction of demand served. Outputs also record holding, shortage, and transportation costs separately, along with transfer volumes, closing inventory, and the availability of stock to send elsewhere.

Forecast bias is prediction minus the simulator's conditional mean, or minus the demand proxy in a replay. RMSE measures error against that same target. Recovery RMSE is different: it compares recovered censored records with realized latent demand available only to the evaluator.

Diagnostics include parameter upper-bound hits, zero-exposure windows, and recovery fallbacks. The recovery fallback rate is calculated among censored store-days. Paired comparisons use the same replication on both sides and report the mean difference with a 95% paired t confidence interval.

### 5.2 Synthetic Experiments

All demand in this section is generated by the simulator. No FreshRetailNet sales records are used in these experiments.

#### Experimental Design

Each setting has 180 evaluation days and 30 replications. Baseline store demand rates are `[10, 15, 20, 25, 30]`. Initial stock is 1.5 days of baseline demand, and daily replenishment is 95% of baseline demand, with randomized rounding to integer units.

| Scenario | Design | Question |
|---|---|---|
| Stable demand | Fixed Poisson rates throughout evaluation | How much does a longer window reduce estimation noise? |
| Permanent spatial shift | Demand shifts toward some stores on day 55, while total expected demand stays fixed | How well do policies adapt to a lasting change in location? |
| Upward drift | All rates rise 30% over days 55–144; supply stays at its baseline level | How useful is better learning when the network is short of stock overall? |
| Temporary local spike | The spatial shift lasts from day 55 through day 68, then ends | How do policies respond during the shock and the following 14-day recovery period? |

The [synthetic results](outputs/ssa) cover 480 combinations of scenario, window, and replication, giving 2,880 policy results. All four scenarios use Poisson demand. The simulator also supports negative binomial and mixture distributions.

#### Operating Cost at the 28-Day Window

The table below reports mean cost per store-day at the 28-day window from the common two-route synthetic suite. Lower values are better.

| Scenario | P-naive | P-aware | NP-naive | NP-aware |
|---|---:|---:|---:|---:|
| Stable demand | **8.939** | 8.979 | 9.096 | 9.064 |
| Permanent spatial shift | 25.061 | **16.640** | 150.412 | 128.792 |
| Upward drift | **20.423** | 20.456 | 20.496 | 20.478 |
| Temporary local spike | 13.191 | **12.057** | 17.854 | 15.515 |

Censored likelihood helps the Poisson learner most under spatial changes. It reduces cost substantially after the permanent shift and during the temporary shock, but offers no cost improvement in the stable or upward-drift settings at this window.

Recovery improves the SSA baseline in all four settings. Under the permanent shift, NP-aware costs 21.620 less per store-day than NP-naive; the paired 95% interval for aware minus naive is [-28.245, -14.995]. The improvement is much smaller when demand is stable or rises across the whole network.

#### Results: Parametric vs Nonparametric Learning

P-aware has lower cost than NP-aware in all four synthetic settings at 28 days. The largest gap occurs after the permanent spatial shift: NP-aware costs 112.152 more per store-day, with a paired 95% interval of [104.323, 119.981].

In that setting, NP-aware falls back to the inventory lower bound on an average of 49.17% of censored records. This is consistent with a weakness of the donor baseline: earlier exact observations may contain few examples of newly elevated demand, and the empirical distribution cannot extrapolate beyond its support. The result motivates testing better recovery methods. It does not establish that nonparametric forecasting is generally inferior, particularly since the current generator matches the Poisson learner's distributional assumption.

#### Results: Window Length and Adaptation

Longer windows help in the stable setting, while the Poisson learners benefit from shorter windows after abrupt changes. In the two-route suite, P-aware with a 7-day window costs 20.04 per store-day during the temporary shock and 11.24 during recovery. With 28 days, those costs rise to 32.25 and 20.34.

Changing the window alone does much less for SSA in the permanent-shift setting: NP-aware costs remain between roughly 123 and 129 across the four windows. This suggests that recovery and support limitations deserve attention alongside adaptation speed.

The [window comparison](outputs/ssa/window_comparison.csv), [shock and recovery table](outputs/ssa/spike_recovery.csv), and [paired differences](outputs/ssa/paired_differences.csv) contain the full results. Recovery diagnostics are in [summary.csv](outputs/ssa/summary.csv).

![Synthetic data: cost by forecast window for the four learning policies](outputs/ssa/window_costs.png)

### 5.3 FreshRetailNet Experiments (75/25 Split)

This section uses real FreshRetailNet sales records to construct evaluation demand proxies. Warm-up demand, inventories, replenishment, and transfers are simulated, so the results are semi-synthetic rather than a direct evaluation of the retailer's operations.

#### Data and Experimental Design

The 75/25 experiments in this section use FreshRetailNet records through June 2, 2024 for calibration and replay June 3–25 in calendar order. A common scale within each network preserves relative sales differences, and randomized rounding produces integer demand proxies. Inventory, receipts, and costs are simulated.

| Experiment | Sample | Demand proxy |
|---|---|---|
| Artificial stockouts on observed sales | 30 five-store networks in 10 cities | Recorded sales from stores with complete evaluation records and no reported business-hour stockouts |
| Historical replay | 51 five-store networks in 17 cities | Observed sales on in-stock days; on stockout days, the larger of observed sales and the training-period in-stock median for that store, product, and weekday |

Missing records in the historical replay use the training-period median estimate. Each policy then experiences fresh stockouts under its own simulated inventory, rather than inheriting historical stockout flags under counterfactual transfers.

Both experiments compare a reference supply setting with a scarce setting. The reference uses initial coverage of 1.5 days and daily replenishment of 95% of baseline demand; the scarce setting uses 0.75 days and 75%. There are ten replications over the same 23 historical dates.

Across all four windows and six policies, the 75/25 split yields 14,400 [observed-sales results](outputs/ssa_empirical_in_stock) and 24,480 [historical-replay results](outputs/ssa_empirical_replay).

#### Operating Cost at the 28-Day Window

The FreshRetailNet-based experiments show smaller cost differences between the two routes than the synthetic spatial-shift experiment in Section 5.2. At the 28-day window, P-aware has the lowest mean cost among the four learners in all four empirical settings, while recovery improves NP-aware over NP-naive in each setting.

| Experiment and supply setting | P-naive | P-aware | NP-naive | NP-aware |
|---|---:|---:|---:|---:|
| Observed sales, reference | 53.139 | **52.988** | 53.240 | 53.093 |
| Observed sales, scarce | 40.378 | **40.266** | 40.980 | 40.861 |
| Historical replay, reference | 49.801 | **49.734** | 49.965 | 49.830 |
| Historical replay, scarce | 55.219 | **55.211** | 55.456 | 55.409 |

Costs are per store-day. NP-aware's improvement over NP-naive ranges from 0.047 to 0.147, while its gap above P-aware ranges from 0.096 to 0.595. These averages do not imply that one policy wins at every network. For example, under scarce inventory in the historical replay, NP-aware improves on NP-naive in 17 of 51 networks and beats P-aware in 23 of 51, after averaging each network's ten replications. The saved paired confidence intervals are calculated separately for each network; they are not confidence intervals for these pooled averages.

#### Results: Forecast Accuracy and Recovery

The forecasting results help explain why a cost ranking alone gives an incomplete picture. Under scarce inventory, the 28-day forecasts have the following bias and RMSE, measured against the replay demand proxy:

| Experiment | P-naive bias | P-aware bias | NP-naive bias | NP-aware bias | P-aware RMSE | NP-aware RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Observed sales | -4.92 | +0.07 | -4.94 | -4.23 | 18.11 | 13.19 |
| Historical replay | -10.09 | -1.07 | -10.10 | -9.27 | 26.36 | 17.69 |

P-aware removes much more of the average underestimation, but NP-aware has lower RMSE in these scarce settings. NP-aware also reduces both bias magnitude and RMSE relative to NP-naive. Neither improvement translates into a large service gain: under scarcity, P-aware and NP-aware serve 71.71% and 71.56% of demand in the observed-sales experiment, and 59.25% and 59.21% in the historical replay. Better mean calibration, smaller forecast errors, and lower inventory costs are distinct outcomes.

Recovery becomes harder as inventory falls. Averaged across network-replication runs at 28 days, NP-aware's fallback rate among censored records rises from 12.70% to 33.79% in the observed-sales experiment and from 4.86% to 28.09% in the historical replay. This is consistent with fewer suitable exact observations being available under scarcity. It also helps identify where the current donor heuristic needs improvement.

#### Results: Window Length

Window choice still matters. NP-aware has its lowest observed mean cost at 7 days in both scarce settings, at 28 days in the observed-sales reference setting, and at 14 days in the historical replay reference setting. P-aware has its lowest observed mean cost at 7, 14, 14, and 60 days in the table's row order. These are descriptive comparisons on the evaluation runs, not independently validated window selections.

Full results are available in the [observed-sales window comparison](outputs/ssa_empirical_in_stock/window_comparison.csv) and [historical replay window comparison](outputs/ssa_empirical_replay/window_comparison.csv). The corresponding [observed-sales paired differences](outputs/ssa_empirical_in_stock/paired_differences.csv) and [replay paired differences](outputs/ssa_empirical_replay/paired_differences.csv) show uncertainty within each network. [Observed-sales city results](outputs/ssa_empirical_in_stock/city_comparison.csv), [replay city results](outputs/ssa_empirical_replay/city_comparison.csv), and the recovery diagnostics in each suite's `summary.csv` provide further breakdowns.

## 6. Limitations and Next Experiments

Persistent stockouts limit what either route can learn. The Poisson fit can reach its imposed rate bound, while the donor method can run out of suitable observations. Point recovery also omits uncertainty about lost demand. Neither policy deliberately transfers inventory to learn more about demand.

The empirical evidence has additional limits. Stores with no reported business-hour stockouts are a selected sample, and those flags do not prove that all daily demand was observed. Historical replay depends on an imputation assumption. Both use simulated warm-up records. For the 75/25 split, evaluation lasts 23 days, so the 28- and 60-day windows retain simulated history throughout the test. Ten repetitions of those dates do not represent ten independent historical demand paths. The results describe a simulated inventory system using real sales patterns, rather than measured savings at the retailer.

Further tests could vary the demand distribution, compare rolling forecasts with estimates fixed after warm-up, and measure how transfer capacity and the upper bound on Poisson rates affect costs.

## 7. Repository Structure and Reproduction

| Path | Contents |
|---|---|
| `rebalance/demand.py` | Demand generation and replay paths |
| `rebalance/estimation.py`, `rebalance/ssa.py` | Parametric estimation and recovery/SSA |
| `rebalance/optimization.py`, `rebalance/simulation.py` | Transfers and daily inventory dynamics |
| `rebalance/calibration.py` | FreshRetailNet network selection and demand proxies |
| `rebalance/experiments.py`, `rebalance/report.py` | Replications, paired comparisons, tables, and plots |
| `rebalance/splits.py` | Run the five replay designs and validate matched windows and benchmarks |
| `rebalance/transfer_sensitivity.py` | Transfer-charge experiment and optimization timings |
| `configs/` | Shared settings and experiment configurations |
| `data/` | Calibrated network inputs |
| `outputs/` | Saved configurations, metrics, and figures |
| `tests/` | Likelihood, recovery, optimization, and simulation checks |

### Installation and tests

The split experiments were verified with Python 3.10.18. Direct dependencies are pinned in `pyproject.toml`. Use a fresh environment and run commands from the repository root. The `data` extra is only needed to download or read the raw Parquet data.

```bash
python -m pip install -e ".[test,data]"
python -m pytest -q
```

### Synthetic comparison

Run all four scenarios and forecast windows, then generate tables and figures:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m rebalance run \
  --config configs/ssa.yaml --sweep --workers 4 --output outputs/ssa
python -m rebalance plot --output outputs/ssa
```

The thread settings avoid competition between numerical-library threads and the parallel experiment workers. Use `--scenario spatial_shift` to select one scenario, omit `--sweep` for the 28-day baseline, or add `--save-daily` for store-level trajectories and recovery flags.

The earlier Poisson-only evaluation and its separate tuning run are reproducible with:

```bash
python -m rebalance run --config configs/base.yaml --sweep \
  --phase tuning --workers 4 --output outputs/synthetic/tuning
python -m rebalance run --config configs/base.yaml --sweep \
  --workers 4 --output outputs/synthetic
```

A small Poisson smoke test is available through `configs/smoke.yaml`.

### Semi-synthetic experiments

The calibrated network files are included in `data/`. To reproduce the completed Poisson comparisons:

```bash
python -m rebalance run --config configs/empirical_in_stock.yaml \
  --sweep --workers 4 --output outputs/empirical_in_stock
python -m rebalance run --config configs/empirical_replay.yaml \
  --sweep --workers 4 --output outputs/empirical_replay
```

#### Calendar splits and forecast windows

The split denotes the fraction of dates used for calibration and evaluation. All evaluation periods end on June 25, 2024. Eligibility is determined separately at each cutoff. No five-store network met the observed-sales criteria for all 68 evaluation dates on the 25/75 split.

| Split | Calibration cutoff | Evaluation source | Networks | Days | Policy results |
|---|---|---|---:|---:|---:|
| 50/50 | May 11 | [Observed sales](outputs/ssa_empirical_in_stock_50_50) | 13 | 45 | 6,240 |
| 50/50 | May 11 | [Historical replay](outputs/ssa_empirical_replay_50_50) | 51 | 45 | 24,480 |
| 75/25 | June 2 | [Observed sales](outputs/ssa_empirical_in_stock) | 30 | 23 | 14,400 |
| 75/25 | June 2 | [Historical replay](outputs/ssa_empirical_replay) | 51 | 23 | 24,480 |
| 25/75 | April 18 | [Historical replay](outputs/ssa_empirical_replay_25_75) | 50 | 68 | 24,000 |

All five designs use 120 warm-up days, a 60-day recovery lookback, two supply settings, and ten matched replications per network. Each 7-, 14-, 28-, and 60-day forecast window includes P-naive (`naive`), P-aware (`censored`), NP-naive (`ssa_naive`), NP-aware (`ssa_aware`), no transfer (`none`), and oracle. The latter two use no forecast history, so their costs are constant across windows. These 93,600 policy records include repeated benchmark observations.

The checked-in inputs under `data/` suffice for all five designs. The 50/50 and 25/75 files use the unique networks and evaluation series in the corresponding `outputs/empirical_*/manifest.json` files. Run these commands from the repository root.

```bash
# Validate the saved replications and rebuild outputs/all_splits.csv without simulation.
python -m rebalance.splits --summarize-only --output outputs

# Run all five designs and generate the same reports in a separate directory.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -m rebalance.splits --output reruns

# Alternatively, run just one design using its standard YAML configuration.
python -m rebalance run --config configs/ssa_empirical_replay_25_75.yaml \
  --sweep --output reruns/ssa_empirical_replay_25_75
python -m rebalance plot --output reruns/ssa_empirical_replay_25_75
```

Use `--sweep` to include all four windows. The base window is 14 days for 50/50 and 25/75 and 28 days for 75/25. The [combined table](outputs/all_splits.csv) contains mean cost per store-day for all six policies across 40 settings. Filter by `window=14` for the report's split comparison. Each design's `window_comparison.csv` contains the four learners' pooled cost, service, bias, and RMSE. For donor fallback frequencies, average `recovery_fallback_rate` across the corresponding NP-aware replications.

#### Unit transfer cost and optimization time

[Appendix B.7](outputs/ssa_transfer_cost) varies the transfer charge over 0.5, 2, and 5.5 for the permanent spatial shift, holding the window at 28 days. The same 30 demand and receipt paths are shared across charges. To reproduce all 540 policy records, including the baseline, run:

```bash
python -m rebalance.transfer_sensitivity --output reruns/ssa_transfer_cost
```

The [configuration](configs/ssa_transfer_cost.yaml) inherits the synthetic settings. The runner selects `spatial_shift` and records serial wall-clock times around each overnight optimization, including model construction and excluding forecasting. The [timings](outputs/ssa_transfer_cost/timings.csv) were measured on an Apple M4 Pro with SciPy 1.15.3 and vary by machine and load. Each charge includes 27,000 calls across the four learners and oracle. The [comparison](outputs/ssa_transfer_cost/transfer_cost_comparison.csv) reports mean cost per store-day, units shipped per network-night, and the average of replication-level fill rates in percent.

#### Reports and calibration

For a completed forecast-window experiment, use `python -m rebalance plot --output DIR` to generate its reports. To rebuild the calibrated inputs, supply a local FreshRetailNet extract; `train.parquet` is not included in this repository:

```bash
python -m rebalance calibrate --input data/train.parquet \
  --cutoff 2024-06-02 --in-stock-replay --output data/networks-in-stock.json
python -m rebalance calibrate --input data/train.parquet \
  --cutoff 2024-06-02 --include-replay --output data/networks-replay.json
```

### Saved outputs

| File | Purpose |
|---|---|
| `config.yaml`, `manifest.json`, `run.json` | Run settings, effective network configurations, and experiment scope |
| `replications.csv` | Metrics for each policy and replication |
| `summary.csv` | Means, standard deviations, counts, and available diagnostics |
| `paired_differences.csv` | Within-replication differences and confidence intervals |
| `window_comparison.csv` | Cost, service, and forecast metrics by window |
| `all_splits.csv` | Combined cost table at the root of the output directory |
| `transfer_cost_comparison.csv`, `timings.csv` | Transfer-charge sensitivity and optimization time summaries |
| `spike_recovery.csv` | Costs during the temporary shock and recovery period, where applicable |
| `city_comparison.csv` | Empirical results grouped by city, where applicable |
| `daily.csv.gz` | Optional daily inventory, demand, transfer, and recovery records |

In the two-route results, paired differences are `treatment - baseline`; negative cost differences favor the treatment. Cost differences in this file are total horizon costs. Divide by the number of store-days to compare them with the main table.

The earlier synthetic results are retained in `outputs/synthetic/`, including an independent tuning batch. Signed forecast bias is missing for its first three scenarios because those saved runs predate that metric. The main synthetic results above all come from `outputs/ssa/`. The FreshRetailNet semi-synthetic results in Section 5.3 come from `outputs/ssa_empirical_in_stock/` and `outputs/ssa_empirical_replay/`; the older 60-day warm-up Poisson results remain in `outputs/empirical_in_stock/` and `outputs/empirical_replay/` for reference.


