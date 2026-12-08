"""Validación directa de logits para ArcFaceNoAcos."""

import math
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from embeddings.losses import ArcFace, ArcFaceNoAcos


MARGIN = 0.4
SCALE = 30.0


def capture_logits(criterion, z, labels):
    """Captura los logits antes de aplicar Cross-Entropy."""

    with patch(
        "torch.nn.functional.cross_entropy",
        wraps=F.cross_entropy,
    ) as mock_ce:

        criterion(z, labels)

        assert mock_ce.call_count == 1

        return mock_ce.call_args.args[0].detach().clone()


def build_inputs(cosines):
    """Construye embeddings unitarios con cosenos conocidos."""

    cosines = torch.as_tensor(
        cosines,
        dtype=torch.float64,
    )

    sine = torch.sqrt(
        (1.0 - cosines.square()).clamp_min(0.0)
    )

    z = torch.stack(
        [cosines, sine],
        dim=1,
    )

    labels = torch.zeros(
        len(cosines),
        dtype=torch.long,
    )

    return z, labels


def build_criteria():
    """Inicializa ambas pérdidas con centros idénticos."""

    original = ArcFace(
        2, 3, s=SCALE, m=MARGIN
    ).double()

    alternative = ArcFaceNoAcos(
        2, 3, s=SCALE, m=MARGIN
    ).double()

    weights = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=torch.float64,
    )

    with torch.no_grad():
        original.W.copy_(weights)
        alternative.W.copy_(weights)

    return original, alternative


def test_logits_equivalence_valid_region():
    """Equivalencia de todos los logits en la región válida."""

    threshold = math.cos(math.pi - MARGIN)

    cosines = torch.linspace(
        threshold + 1e-6,
        1.0 - 1e-6,
        1000,
        dtype=torch.float64,
    )

    z, labels = build_inputs(cosines)
    original, alternative = build_criteria()

    logits_original = capture_logits(
        original, z, labels
    )

    logits_alternative = capture_logits(
        alternative, z, labels
    )

    torch.testing.assert_close(
        logits_alternative,
        logits_original,
        atol=1e-5,
        rtol=1e-6,
    )


def test_logits_equivalence_at_boundary():
    """Equivalencia exactamente en theta + m = pi."""

    threshold = math.cos(math.pi - MARGIN)

    z, labels = build_inputs([threshold])
    original, alternative = build_criteria()

    logits_original = capture_logits(
        original, z, labels
    )

    logits_alternative = capture_logits(
        alternative, z, labels
    )

    torch.testing.assert_close(
        logits_alternative,
        logits_original,
        atol=1e-5,
        rtol=1e-6,
    )


def test_target_logits_are_monotonic():
    """Mayor coseno nunca debe producir un logit menor."""

    cosines = torch.linspace(
        -1.0,
        1.0,
        10001,
        dtype=torch.float64,
    )

    z, labels = build_inputs(cosines)
    _, alternative = build_criteria()

    logits = capture_logits(
        alternative, z, labels
    )

    target_logits = logits[:, 0]

    differences = torch.diff(target_logits)

    assert torch.all(differences >= -1e-8)


@pytest.mark.parametrize("cosine", [-1.0, 1.0])
def test_finite_loss_and_gradients_at_extremes(cosine):
    """Pérdida y gradientes finitos en los extremos."""

    z, labels = build_inputs([cosine])
    z.requires_grad_(True)

    _, alternative = build_criteria()

    loss = alternative(z, labels)

    assert torch.isfinite(loss)

    loss.backward()

    assert z.grad is not None
    assert alternative.W.grad is not None

    assert torch.isfinite(z.grad).all()
    assert torch.isfinite(alternative.W.grad).all()