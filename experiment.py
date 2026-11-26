"""Compare three search methods on shared maps and starting positions."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algo1 import hill_climbing
from algo2 import simulated_annealing
from algo3 import ultimate_algorithm
from landscape import generate_circular_surface


TRIALS = 30
NUM_SHIPS = 10
STEPS = 30
FIELD = (-8, 8)

ALGORITHMS = {
    "Hill Climbing": hill_climbing,
    "Simulated Annealing": simulated_annealing,
    "Ultimate Algorithm": ultimate_algorithm,
}


def write_csv(filename, rows):
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(scores):
    # Each row is one trial. Tied methods each receive one win.
    wins = (scores == scores.max(axis=1, keepdims=True)).sum(axis=0)
    summary = []

    print("\nSummary")
    for column, name in enumerate(ALGORITHMS):
        values = scores[:, column]
        row = {
            "algorithm": name,
            "trials": len(values),
            "mean_fleet_best_gpa": float(values.mean()),
            "median_fleet_best_gpa": float(np.median(values)),
            "sample_std": float(values.std(ddof=1)) if len(values) > 1 else "",
            "wins_including_ties": int(wins[column]),
        }
        summary.append(row)
        std = row["sample_std"]
        std_text = f"{std:.4f}" if std != "" else "N/A"
        print(
            f"{name}: mean={row['mean_fleet_best_gpa']:.4f}, "
            f"median={row['median_fleet_best_gpa']:.4f}, "
            f"std={std_text}, wins={wins[column]}/{len(values)}"
        )

    write_csv("experiment_summary.csv", summary)

    labels = ["HC", "SA", "Ultimate"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].boxplot(scores)
    axes[0].set_xticks(range(1, len(labels) + 1))
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Fleet best GPA")
    axes[0].set_title("Distribution across trials")

    axes[1].bar(labels, wins)
    axes[1].set_ylim(0, len(scores) + 1)
    axes[1].set_ylabel("Number of trials")
    axes[1].set_title("Highest GPA per trial (ties included)")
    for index, count in enumerate(wins):
        axes[1].text(index, count, str(count), ha="center", va="bottom")

    fig.tight_layout()
    fig.savefig("experiment_statistics.png", dpi=200)
    plt.close(fig)


def main():
    if TRIALS < 1:
        raise ValueError("TRIALS must be at least 1")

    results = []
    scores = np.empty((TRIALS, len(ALGORITHMS)))

    for trial in range(TRIALS):
        seed = trial
        np.random.seed(seed)
        loss_fn, _, _, _ = generate_circular_surface(8, 3.0, FIELD)
        starts = [
            (
                np.random.uniform(FIELD[0] * 0.8, FIELD[1] * 0.8),
                np.random.uniform(FIELD[0] * 0.8, FIELD[1] * 0.8),
            )
            for _ in range(NUM_SHIPS)
        ]

        print(f"\nTrial {trial + 1}/{TRIALS} (seed={seed})")
        for column, (name, algorithm) in enumerate(ALGORITHMS.items()):
            paths = algorithm(loss_fn, starts.copy(), FIELD, steps=STEPS)
            if len(paths) != NUM_SHIPS:
                raise ValueError(
                    f"{name}: expected {NUM_SHIPS} paths, got {len(paths)}"
                )

            # The sixth field is the ship's best GPA over its entire path.
            fleet_best = max(float(path[-1][5]) for path in paths)
            scores[trial, column] = fleet_best
            results.append({
                "trial": trial + 1,
                "seed": seed,
                "algorithm": name,
                "ships": len(paths),
                "max_steps_per_ship": STEPS,
                "fleet_best_gpa": fleet_best,
            })
            print(f"{name}: {len(paths)} ships, best GPA={fleet_best:.4f}")

    write_csv("experiment_results.csv", results)
    summarize(scores)


if __name__ == "__main__":
    main()
