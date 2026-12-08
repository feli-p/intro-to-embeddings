"""Benchmark aislado de ArcFace, ArcFaceNoAcos y CosFace."""

import torch
import torch.nn.functional as F
from torch.utils.benchmark import Timer

from embeddings.losses import ArcFace, ArcFaceNoAcos, CosFace


SEED = 0
BATCH_SIZE = 64
EMBEDDING_DIM = 64
NUM_THREADS = 1

SCENARIOS = {
    "synthetic": 160,
    "omniglot": 964,
}


def benchmark_scenario(name, n_classes):
    torch.manual_seed(SEED)

    # Embeddings de entrada compartidos.
    z = F.normalize(
        torch.randn(BATCH_SIZE, EMBEDDING_DIM),
        dim=1,
    ).detach().requires_grad_(True)

    labels = torch.randint(
        0,
        n_classes,
        (BATCH_SIZE,),
    )

    losses = {
        "ArcFace": ArcFace(
            EMBEDDING_DIM, n_classes, s=30.0, m=0.4
        ),
        "ArcFaceNoAcos": ArcFaceNoAcos(
            EMBEDDING_DIM, n_classes, s=30.0, m=0.4
        ),
        "CosFace": CosFace(
            EMBEDDING_DIM, n_classes, s=30.0, m=0.35
        ),
    }

    # Garantizar centros de clase identicos.
    reference = losses["ArcFace"].W.detach().clone()

    with torch.no_grad():
        for criterion in losses.values():
            criterion.W.copy_(reference)

    print(f"\n===== {name.upper()} =====")
    print(
        f"Batch: {BATCH_SIZE} | "
        f"Dim: {EMBEDDING_DIM} | "
        f"Clases: {n_classes}"
    )

    measurements = {}

    for loss_name, criterion in losses.items():

        def forward():
            with torch.no_grad():
                return criterion(z, labels)

        def forward_backward():
            criterion.zero_grad(set_to_none=True)
            z.grad = None

            loss = criterion(z, labels)
            loss.backward()

            return loss

        # Warm-up.
        for _ in range(100):
            forward()
            forward_backward()

        forward_time = Timer(
            stmt="forward()",
            globals={"forward": forward},
            num_threads=NUM_THREADS,
        ).blocked_autorange(min_run_time=2.0)

        full_time = Timer(
            stmt="forward_backward()",
            globals={
                "forward_backward": forward_backward
            },
            num_threads=NUM_THREADS,
        ).blocked_autorange(min_run_time=2.0)

        measurements[loss_name] = {
            "forward": forward_time.median * 1e6,
            "forward_backward": full_time.median * 1e6,
            "forward_iqr": forward_time.iqr * 1e6,
            "full_iqr": full_time.iqr * 1e6,
        }

    baseline = measurements["ArcFace"]

    print(
        f"\n{'Loss':<18}"
        f"{'Forward us':>14}"
        f"{'F+B us':>14}"
        f"{'F+B IQR':>14}"
        f"{'Speedup':>12}"
    )

    for loss_name, m in measurements.items():

        speedup = (
            baseline["forward_backward"]
            / m["forward_backward"]
        )

        print(
            f"{loss_name:<18}"
            f"{m['forward']:>14.2f}"
            f"{m['forward_backward']:>14.2f}"
            f"{m['full_iqr']:>14.2f}"
            f"{speedup:>11.3f}x"
        )


def main():
    torch.set_num_threads(NUM_THREADS)

    print("===== BENCHMARK DE FUNCIONES DE PERDIDA =====")
    print(f"PyTorch: {torch.__version__}")
    print("Device: CPU")
    print(f"CPU threads: {NUM_THREADS}")
    print(f"Seed: {SEED}")
    print("Tiempos expresados en microsegundos")

    for name, n_classes in SCENARIOS.items():
        benchmark_scenario(name, n_classes)


if __name__ == "__main__":
    main()