"""Reproduce Appendix B.7 and time individual overnight optimization calls."""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import simulation
from .config import load
from .experiments import jobs, save_results, task


def cost_table(df, charges):
    rows = []
    for (variant, policy), group in df.groupby(["variant", "policy"]):
        rows.append({
            "unit_transfer_cost": charges[variant],
            "policy": policy,
            "replications": len(group),
            "cost_per_store_day": (group.total_cost / (group.days * group.stores)).mean(),
            "units_per_night": (group.transfer_units / group.days).mean(),
            "mean_fill_rate_pct": 100 * group.fill_rate.mean(),
        })
    return pd.DataFrame(rows).sort_values(["unit_transfer_cost", "policy"])


def evaluate(config, out):
    scenarios = ["spatial_shift"]
    batch = list(jobs(config, scenarios, True, "evaluation"))
    optimizer = simulation.optimize
    times, charges, records = {}, {}, []

    for job in batch:
        cfg, _, _, metadata = job
        variant = metadata["variant"]
        charges[variant] = cfg["costs"]["transfer"]
        samples = times.setdefault(variant, [])

        def timed_optimizer(*args, **kwargs):
            start = perf_counter()
            result = optimizer(*args, **kwargs)
            samples.append((perf_counter() - start) * 1000)
            return result

        # Serial execution keeps all timings in this process.
        with patch.object(simulation, "optimize", timed_optimizer):
            metrics, _ = task(job)
        records.extend(metrics)

    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    save_results(config, out, scenarios, True, "evaluation", batch, df)
    cost_table(df, charges).to_csv(out / "transfer_cost_comparison.csv", index=False)
    timings = [
        (charges[key], len(values), *np.percentile(values, [50, 95]))
        for key, values in times.items()
    ]
    pd.DataFrame(timings, columns=["unit_transfer_cost", "calls", "median_ms", "p95_ms"]).to_csv(
        out / "timings.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reruns/ssa_transfer_cost"))
    evaluate(load("configs/ssa_transfer_cost.yaml"), parser.parse_args().output)
