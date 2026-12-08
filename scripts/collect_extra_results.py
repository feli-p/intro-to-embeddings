"""Consolida los resultados de los experimentos de pérdidas adicionales."""

import csv
import json
import re
import shutil
import statistics

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "resultados" / "extra_losses"

EXPERIMENTS = {
    "synthetic": {
        "arcface":
            "synthetic_small_cnn_arcface_20261207-224538",
        "arcface_no_acos":
            "synthetic_small_cnn_arcface_no_acos_20261207-235616",
        "cosface":
            "synthetic_small_cnn_cosface_20261207-224832",
    },
    "omniglot": {
        "arcface":
            "omniglot_small_cnn_arcface_20261207-230637",
        "arcface_no_acos":
            "omniglot_small_cnn_arcface_no_acos_20261207-235723",
        "cosface":
            "omniglot_small_cnn_cosface_20261207-232021",
    },
}
FILES = [
    "config.yaml",
    "metrics.csv",
    "test.json",
]

FIELDS = [
    "dataset",
    "method",
    "recall@1",
    "recall@5",
    "mAP",
    "tar@far=1e-2",
    "n_queries",
    "embedding_dim",
    "best_epoch",
    "best_val_acc",
    "best_val_loss",
    "training_seconds",
    "mean_epoch_seconds",
    "median_epoch_seconds",
]

METRIC_PATTERN = (
    r"R@1\s+([\d.]+)\s+"
    r"R@5\s+([\d.]+)\s+"
    r"mAP\s+([\d.]+)\s+"
    r"TAR@FAR=1e-2\s+([\d.]+)"
)


def collect_baseline(dataset):
    """Recupera y conserva el baseline del equipo ya reproducido."""

    source = ROOT / "resultados" / f"{dataset}_pixels.txt"

    content = source.read_text(encoding="utf-8")
    match = re.search(METRIC_PATTERN, content)

    if match is None:
        raise ValueError(f"No se pudieron leer las métricas: {source}")

    r1, r5, map_score, tar = map(float, match.groups())

    target = OUT / dataset
    target.mkdir(parents=True, exist_ok=True)

    shutil.copy2(source, target / "baseline_pixels.txt")

    return {
        "dataset": dataset,
        "method": "raw_pixels",
        "recall@1": r1,
        "recall@5": r5,
        "mAP": map_score,
        "tar@far=1e-2": tar,
        "n_queries": 400 if dataset == "synthetic" else 6590,
        "embedding_dim": 1024,
    }


def collect_experiment(dataset, method, run_name):
    """Copia archivos y calcula indicadores desde los resultados reales."""

    source = RUNS / run_name
    target = OUT / dataset / method

    target.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        path = source / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        shutil.copy2(path, target / filename)

    with (target / "test.json").open(encoding="utf-8") as f:
        test = json.load(f)

    with (target / "metrics.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        epochs = list(csv.DictReader(f))

    assert len(epochs) == 15, f"Número inesperado de épocas: {source}"

    best_epoch = int(test["epoch"])

    best = next(
        row for row in epochs
        if int(row["epoch"]) == best_epoch
    )

    times = [float(row["seconds"]) for row in epochs]

    expected_queries = 400 if dataset == "synthetic" else 6590

    assert test["n_queries"] == expected_queries

    return {
        "dataset": dataset,
        "method": method,
        "recall@1": test["recall@1"],
        "recall@5": test["recall@5"],
        "mAP": test["mAP"],
        "tar@far=1e-2": test["tar@far=1e-2"],
        "n_queries": test["n_queries"],
        "embedding_dim": 64,
        "best_epoch": best_epoch,
        "best_val_acc": float(best["val_acc"]),
        "best_val_loss": float(best["val_loss"]),
        "training_seconds": sum(times),
        "mean_epoch_seconds": statistics.mean(times),
        "median_epoch_seconds": statistics.median(times),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []

    for dataset, experiments in EXPERIMENTS.items():

        rows.append(collect_baseline(dataset))

        for method, run_name in experiments.items():

            row = collect_experiment(
                dataset,
                method,
                run_name,
            )

            rows.append(row)

            print(f"OK: {dataset} / {method}")

    comparison = OUT / "comparison.csv"

    with comparison.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(f, fieldnames=FIELDS)

        writer.writeheader()
        writer.writerows(rows)

    assert len(rows) == 8

    print(f"\nResultados consolidados: {comparison}")
    print(f"Total de métodos evaluados: {len(rows)}")

    print("\n===== COMPARATIVA =====")

    for row in rows:

        print(
            f"{row['dataset']:<12}"
            f"{row['method']:<20}"
            f"R@1: {row['recall@1']:.4f} | "
            f"R@5: {row['recall@5']:.4f} | "
            f"mAP: {row['mAP']:.4f} | "
            f"TAR: {row['tar@far=1e-2']:.4f}"
        )


if __name__ == "__main__":
    main()