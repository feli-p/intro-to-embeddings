"""Genera visualizaciones reproducibles de las pérdidas adicionales."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "resultados" / "extra_losses"
FIGURES = RESULTS / "figures"

DATASETS = ["synthetic", "omniglot"]

METHODS = [
    "raw_pixels",
    "arcface",
    "arcface_no_acos",
    "cosface",
]

TRAINED_METHODS = METHODS[1:]

LABELS = {
    "raw_pixels": "Raw Pixels",
    "arcface": "ArcFace",
    "arcface_no_acos": "ArcFaceNoAcos",
    "cosface": "CosFace",
}

COLORS = {
    "raw_pixels": "#9CA3AF",
    "arcface": "#0072B2",
    "arcface_no_acos": "#009E73",
    "cosface": "#CC79A7",
}

METRICS = {
    "recall@1": "Recall@1",
    "recall@5": "Recall@5",
    "mAP": "mAP",
    "tar@far=1e-2": "TAR@FAR=1%",
}


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def read_csv(path):
    with path.open(
        newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def save_figure(fig, filename):
    fig.tight_layout()

    path = FIGURES / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"OK: {path}")


def plot_metrics(dataset, comparison):

    rows = {
        row["method"]: row
        for row in comparison
        if row["dataset"] == dataset
    }

    x = np.arange(len(METRICS))
    width = 0.19

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, method in enumerate(METHODS):

        values = [
            float(rows[method][metric]) * 100
            for metric in METRICS
        ]

        bars = ax.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=LABELS[method],
            color=COLORS[method],
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=9,
        )

    ax.set_xticks(
        x,
        list(METRICS.values()),
    )

    ax.set_ylim(0, 112)
    ax.set_ylabel("Desempeño (%)")

    ax.set_title(
        f"{dataset.capitalize()} — Evaluación open-set"
    )

    ax.legend(
        loc="upper center",
        ncol=4,
    )

    ax.grid(
        axis="y",
        alpha=0.18,
    )

    ax.set_axisbelow(True)

    save_figure(
        fig,
        f"{dataset}_metrics.png",
    )


def plot_training(dataset, metric, ylabel, filename):

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for method in TRAINED_METHODS:

        source = (
            RESULTS
            / dataset
            / method
            / "metrics.csv"
        )

        rows = read_csv(source)

        epochs = [
            int(row["epoch"])
            for row in rows
        ]

        values = [
            float(row[metric])
            for row in rows
        ]

        if metric == "val_acc":
            values = [
                value * 100
                for value in values
            ]

        ax.plot(
            epochs,
            values,
            marker="o",
            markersize=4,
            linewidth=2,
            label=LABELS[method],
            color=COLORS[method],
            linestyle=(
                "--"
                if method == "arcface_no_acos"
                else "-"
            ),
        )

    ax.set_title(
        f"{dataset.capitalize()} — {ylabel}"
    )

    ax.set_xlabel("Época")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(1, 16))
    ax.grid(alpha=0.18)
    ax.legend()

    if metric == "val_acc":
        ax.set_ylim(0, 100)

    save_figure(
        fig,
        f"{dataset}_{filename}.png",
    )


def plot_benchmark_runtime():

    rows = read_csv(
        RESULTS / "benchmark.csv"
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
    )

    for ax, dataset in zip(axes, DATASETS):

        selected = {
            row["method"]: row
            for row in rows
            if row["dataset"] == dataset
        }

        values = [
            float(
                selected[method]["forward_backward_us"]
            ) / 1000
            for method in TRAINED_METHODS
        ]

        bars = ax.bar(
            [
                LABELS[method]
                for method in TRAINED_METHODS
            ],
            values,
            color=[
                COLORS[method]
                for method in TRAINED_METHODS
            ],
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4,
        )

        ax.set_title(dataset.capitalize())
        ax.set_ylabel("Forward + backward (ms)")
        ax.set_ylim(0, max(values) * 1.2)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=9)

    fig.suptitle(
        "Costo aislado de la función de pérdida",
        fontweight="bold",
        fontsize=16,
    )

    save_figure(
        fig,
        "benchmark_runtime.png",
    )


def plot_benchmark_speedup():

    before = read_csv(
        RESULTS
        / "revalidation"
        / "benchmark_before_fix.csv"
    )

    after = read_csv(
        RESULTS / "benchmark.csv"
    )

    scenarios = [
        (dataset, method)
        for dataset in DATASETS
        for method in [
            "arcface_no_acos",
            "cosface",
        ]
    ]

    def get_speedup(rows, dataset, method):

        row = next(
            row
            for row in rows
            if row["dataset"] == dataset
            and row["method"] == method
        )

        return float(row["speedup"])

    values_before = [
        get_speedup(before, dataset, method)
        for dataset, method in scenarios
    ]

    values_after = [
        get_speedup(after, dataset, method)
        for dataset, method in scenarios
    ]

    labels = [
        f"{dataset.capitalize()}\n{LABELS[method]}"
        for dataset, method in scenarios
    ]

    x = np.arange(len(scenarios))

    fig, ax = plt.subplots(figsize=(11, 5.5))

    bars1 = ax.bar(
        x - 0.18,
        values_before,
        width=0.36,
        color="#9CA3AF",
        label="Benchmark inicial",
    )

    bars2 = ax.bar(
        x + 0.18,
        values_after,
        width=0.36,
        color="#0072B2",
        label="Benchmark final",
    )

    ax.bar_label(
        bars1,
        fmt="%.2fx",
        padding=3,
    )

    ax.bar_label(
        bars2,
        fmt="%.2fx",
        padding=3,
    )

    ax.axhline(
        1.0,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        label="ArcFace: referencia",
    )

    ax.set_xticks(x, labels)
    ax.set_ylabel("Speedup respecto a ArcFace")
    ax.set_ylim(0, 2.75)

    ax.set_title(
        "Revalidación del rendimiento computacional"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "benchmark_speedup.png",
    )


def plot_loss_geometry():

    theta = np.linspace(
        0,
        np.pi,
        2000,
    )

    margin_arcface = 0.4
    margin_cosface = 0.35
    scale = 30.0

    threshold = np.pi - margin_arcface

    # Mismo clamp de la implementación.
    cos_theta = np.clip(
        np.cos(theta),
        -1 + 1e-7,
        1 - 1e-7,
    )

    arcface = scale * np.cos(
        np.arccos(cos_theta) + margin_arcface
    )

    sine = np.sqrt(
        np.maximum(
            1 - cos_theta ** 2,
            1e-12,
        )
    )

    monotonic_offset = (
        np.sin(threshold)
        * margin_arcface
    )

    noacos = scale * np.where(
        cos_theta >= np.cos(threshold),
        cos_theta * np.cos(margin_arcface)
        - sine * np.sin(margin_arcface),
        cos_theta - monotonic_offset,
    )

    cosface = scale * (
        np.cos(theta) - margin_cosface
    )

    degrees = np.degrees(theta)

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    ax.plot(
        degrees,
        arcface,
        color=COLORS["arcface"],
        linewidth=2.5,
        label="ArcFace",
    )

    ax.plot(
        degrees,
        noacos,
        color=COLORS["arcface_no_acos"],
        linewidth=2,
        linestyle="--",
        label="ArcFaceNoAcos",
    )

    ax.plot(
        degrees,
        cosface,
        color=COLORS["cosface"],
        linewidth=2,
        label="CosFace",
    )

    ax.axvspan(
        np.degrees(threshold),
        180,
        color="#E69F00",
        alpha=0.14,
        label="Región corregida",
    )

    ax.axvline(
        np.degrees(threshold),
        color="#777777",
        linestyle=":",
    )

    ax.set_title(
        "Efecto del margen sobre el logit objetivo"
    )

    ax.set_xlabel("Ángulo entre embedding y centro (grados)")
    ax.set_ylabel("Logit objetivo escalado")

    ax.set_xticks(
        [0, 30, 60, 90, 120, 150, 180]
    )

    ax.set_xlim(0, 180)
    ax.grid(alpha=0.18)
    ax.legend()

    save_figure(
        fig,
        "loss_geometry.png",
    )


def main():

    FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison = read_csv(
        RESULTS / "comparison.csv"
    )

    for dataset in DATASETS:

        plot_metrics(
            dataset,
            comparison,
        )

        plot_training(
            dataset,
            metric="loss",
            ylabel="Training Loss",
            filename="loss",
        )

        plot_training(
            dataset,
            metric="val_acc",
            ylabel="Validation Accuracy (%)",
            filename="val_accuracy",
        )

    plot_benchmark_runtime()
    plot_benchmark_speedup()
    plot_loss_geometry()

    print("\nVisualizaciones generadas correctamente.")


if __name__ == "__main__":
    main()