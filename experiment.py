"""Reproduce the Monte Carlo table reported in the coursework."""

import csv
from pathlib import Path

import numpy as np

from processor import bootstrap_difference


MU_A, MU_B, SIGMA = 4.65, 4.48, 0.38
N_PER_GROUP = 50
N_EXPERIMENTS = 300
N_RESAMPLES = 999
OUTER_SEED = 4137
METHODS = ("percentile", "basic", "bca", "studentized")
TRUE_DIFFERENCE = np.exp(MU_A + SIGMA**2 / 2) - np.exp(MU_B + SIGMA**2 / 2)


def main() -> None:
    rng = np.random.default_rng(OUTER_SEED)
    totals = {name: {"covered": 0, "width": 0.0} for name in METHODS}
    for experiment in range(N_EXPERIMENTS):
        a = rng.lognormal(MU_A, SIGMA, N_PER_GROUP)
        b = rng.lognormal(MU_B, SIGMA, N_PER_GROUP)
        for method_index, method in enumerate(METHODS):
            result = bootstrap_difference(
                a, b, confidence_level=0.95, n_resamples=N_RESAMPLES,
                method=method, seed=100_000 * experiment + method_index,
            )
            totals[method]["covered"] += int(
                result.lower <= TRUE_DIFFERENCE <= result.upper
            )
            totals[method]["width"] += result.upper - result.lower

    output = Path(__file__).with_name("experiment_results.csv")
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("method", "coverage_percent", "mean_width"))
        for method in METHODS:
            covered = totals[method]["covered"]
            width = totals[method]["width"]
            writer.writerow((method, round(100 * covered / N_EXPERIMENTS, 1),
                             round(width / N_EXPERIMENTS, 3)))
    print(f"True mean difference: {TRUE_DIFFERENCE:.6f}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
