"""Run the five eligible FreshRetailNet designs and check their paired results."""

import argparse
from pathlib import Path

import pandas as pd

from .config import load
from .experiments import run

# Directory suffix, calendar split, eligible five-store networks, evaluation days.
DESIGNS = [
    ("in_stock_50_50", "50/50", 13, 45),
    ("in_stock", "75/25", 30, 23),
    ("replay_50_50", "50/50", 51, 45),
    ("replay", "75/25", 51, 23),
    ("replay_25_75", "25/75", 50, 68),
]
POLICIES = ["naive", "censored", "ssa_naive", "ssa_aware", "none", "oracle"]


def split_costs(df, design, split, networks, days):
    """Check complete matched cells before pooling per-store-day costs."""
    observed = design.startswith("in_stock")
    scenarios = (["in_stock_reference", "in_stock_low_inventory"] if observed
                 else ["historical_replay", "historical_replay_low_inventory"])
    keys = ["scenario", "network", "replication"]
    cells = keys + ["window", "policy"]
    expected = pd.MultiIndex.from_product(
        [scenarios, df.network.unique(), range(10), [7, 14, 28, 60], POLICIES],
        names=cells,
    )
    actual = pd.MultiIndex.from_frame(df[cells])
    if (df.network.nunique() != networks or not actual.is_unique
            or not actual.sort_values().equals(expected.sort_values())
            or not df.days.eq(days).all() or not df.stores.eq(5).all()
            or df.total_cost.isna().any()):
        raise ValueError(f"Incomplete or duplicate evaluation cells for {design}")
    shared = df.groupby(keys)[["seed", "demand", "replenishment_units"]]
    if not shared.nunique(dropna=False).eq(1).all().all():
        raise ValueError(f"Unmatched replications for {design}")
    benchmarks = df[df.policy.isin(["none", "oracle"])]
    if not benchmarks.groupby(keys + ["policy"]).total_cost.nunique().eq(1).all():
        raise ValueError(f"Benchmark costs vary by window for {design}")

    costs = df.total_cost / (df.days * df.stores)
    table = costs.groupby([df.scenario, df.window, df.policy]).mean().unstack()
    table = table[POLICIES].reset_index()
    table["design"] = "Observed sales" if observed else "Historical replay"
    table["split"] = split
    table["supply"] = table.scenario.map(dict(zip(scenarios, ["Reference", "Scarce"])))
    table["networks"], table["days"] = networks, days
    return table.sort_values(["supply", "window"])[["design", "split", "supply", "networks", "days", "window", *POLICIES]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reruns"))
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    tables = []
    for design, split, networks, days in DESIGNS:
        name = f"ssa_empirical_{design}"
        folder = args.output / name
        if not args.summarize_only:
            from .report import plot
            run(load(f"configs/{name}.yaml"), folder, sweep=True)
            plot(folder)
        df = pd.read_csv(folder / "replications.csv", float_precision="round_trip")
        tables.append(split_costs(df, design, split, networks, days))
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(args.output / "all_splits.csv", index=False)


if __name__ == "__main__":
    main()
