# Stockout-aware inventory rebalancing

How much demand do stockouts hide, and does correcting the forecast improve transfers? Each night a five-store network chooses transfers to minimize expected next-day holding, shortage and transfer costs. The naive estimator averages recent sales. The stockout-aware estimator treats a sellout as a lower bound on demand. Both see their own simulated sales and opening inventory. Policies and windows face matched demand and replenishment within each setting.

## The six experiments

| Experiment | Design and question |
|---|---|
| **Stable demand** | Each store has a fixed daily Poisson rate. How much does a longer window reduce forecast noise? |
| **Permanent spatial shift** | On day 55, demand shifts toward some stores while the total stays fixed. How quickly do transfers adapt? |
| **Upward drift** | All store rates rise 30% over days 55–144 while supply stays tied to baseline demand. Does faster learning help when stock is scarce everywhere? |
| **Temporary local spike** | The same spatial shift lasts from day 55 through day 68. Demand returns to baseline on day 69. Compare transfer policies during the spike and the next 14 days. |
| **Artificial stockouts on observed sales — primary empirical test** | Across 30 networks in 10 cities, every selected store has complete records and zero reported business-hour stockouts on each evaluation date. The evaluator retains recorded sales, and each policy sees only the units its inventory can serve. |
| **Central historical replay — robustness check** | Across 51 networks in 17 cities, retain observed in-stock sales. On a recorded stockout day, use the larger of observed sales and the historical in-stock median for the store, product and weekday. This estimates demand lost during historical stockouts. |

Both empirical tests use FreshRetailNet sales through June 2, 2024 for calibration and replay June 3–25 in calendar order, without added drift. A common scale per network preserves relative sales differences. Randomized rounding yields integer counts. The reference setting starts with 1.5 days of baseline stock and receives 95% of baseline demand daily. The scarce setting starts with 0.75 days and receives 75%. Supply, inventory and costs are simulated. Consistently available stores are a selected sample, and the imputed replay depends on its lost-sales assumption.

## Results

Compare **7-, 14-, 28- and 60-day windows**. Use **28 days** for the headline empirical comparison. Forecast bias is forecast minus demand proxy in units per store-day. Negative values mean underestimation. RMSE measures the magnitude of errors. Cost per store-day includes holding, shortage and transfers. Fill rate is the share of demand served.

- **Synthetic:** [window comparison](outputs/synthetic/window_comparison.csv), [spike and recovery costs](outputs/synthetic/spike_recovery.csv), [independent tuning run](outputs/synthetic/tuning/window_comparison.csv). Thirty replications per setting, 60 warmup days and 180 evaluation days.
- **Primary empirical:** [window comparison](outputs/empirical_in_stock/window_comparison.csv) and [city-level results](outputs/empirical_in_stock/city_comparison.csv).
- **Robustness check:** [window comparison](outputs/empirical_replay/window_comparison.csv) and [city-level results](outputs/empirical_replay/city_comparison.csv). Both empirical runs use 60 simulated warmup days and 10 replications on the same 23 historical dates.

**Main finding.** In the observed-sales test, lower inventory shifted the naive 28-day forecast downward in all 10 cities. Pooled bias moved from −1.52 to −4.92 units/store-day. The stockout-aware policy averaged +0.48 under scarcity. The corresponding costs were 40.429 (naive) and 40.327 (stockout-aware). On the central imputed replay, naive bias fell from −6.26 to −10.09, with a downward shift in all 17 cities. The stockout-aware policy averaged −0.64 under scarcity, while its higher RMSE reflects larger individual errors. Both empirical comparisons show a larger effect on average forecast bias than on cost.

In the independent synthetic evaluation, the 7-day stockout-aware window cost 19.39 per store-day during the spike and 11.03 during recovery. With 28 days, those costs were 31.54 and 18.50. Saved synthetic rows from the three earlier scenarios predate signed bias reporting. Their bias cells are blank.

## Reproduce

From the repo root, use Python 3.10+ and install with `python -m pip install -e ".[test,data]"`. The two calibrated inputs are already in `data/`. To rebuild them from the local FreshRetailNet extract:

```bash
python -m rebalance calibrate --input data/train.parquet --in-stock-replay --output data/networks-in-stock.json
python -m rebalance calibrate --input data/train.parquet --include-replay --output data/networks-replay.json
```

Run each suite, then generate its comparison tables and charts with `python -m rebalance plot --output DIR`.

```bash
python -m rebalance run --config configs/base.yaml --sweep --phase tuning --workers 6 --output outputs/synthetic/tuning
python -m rebalance run --config configs/base.yaml --sweep --workers 6 --output outputs/synthetic
python -m rebalance run --config configs/empirical_in_stock.yaml --sweep --workers 6 --output outputs/empirical_in_stock
python -m rebalance run --config configs/empirical_replay.yaml --sweep --workers 6 --output outputs/empirical_replay
```

Shared parameters are in `configs/defaults.yaml`. Use `--scenario NAME` for one scenario, omit `--sweep` for its baseline window, or run `python -m rebalance run --config configs/smoke.yaml --output outputs/smoke` for a quick check. Each run saves its effective settings, network manifest and replication-level metrics. Run `python -m pytest -q` for tests.
