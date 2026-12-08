"""Pruebas adicionales para ArcFaceNoAcos y CosFace."""

import math

import pytest
import torch
import torch.nn.functional as F

from embeddings.config import Config
from embeddings.losses import ArcFace, ArcFaceNoAcos, CosFace
from embeddings.train import _build_criterion


def test_arcface_no_acos_matches_original():
    """Equivalencia con ArcFace en la región angular válida."""

    torch.manual_seed(42)

    dim = 64
    n_classes = 10
    batch_size = 32

    original = ArcFace(dim, n_classes, s=30.0, m=0.4)
    alternative = ArcFaceNoAcos(
        dim, n_classes, s=30.0, m=0.4
    )

    # Ambos modelos deben utilizar exactamente los mismos centros.
    with torch.no_grad():
        alternative.W.copy_(original.W)

    z = F.normalize(
        torch.randn(batch_size, dim), dim=1
    )
    labels = torch.randint(0, n_classes, (batch_size,))

    # Confirmamos que los cosenos objetivo estén en la
    # región en la que las formulaciones son equivalentes.
    cos = F.linear(z, F.normalize(original.W, dim=1))
    target_cos = cos[torch.arange(batch_size), labels]

    assert torch.all(target_cos > math.cos(math.pi - 0.4))

    loss_original = original(z, labels)
    loss_alternative = alternative(z, labels)

    torch.testing.assert_close(
        loss_original,
        loss_alternative,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("loss_class", [ArcFaceNoAcos, CosFace])
@pytest.mark.parametrize("alignment", [1.0, -1.0])
def test_loss_is_finite_at_extreme_cosines(loss_class, alignment):
    """Valida estabilidad cuando cos(theta) es +1 o -1."""

    criterion = loss_class(dim=2, n_classes=2)

    with torch.no_grad():
        criterion.W.copy_(torch.eye(2))

    z = torch.tensor(
        [[alignment, 0.0]],
        requires_grad=True,
    )

    labels = torch.tensor([0])

    loss = criterion(z, labels)

    assert torch.isfinite(loss)

    loss.backward()

    assert z.grad is not None
    assert torch.isfinite(z.grad).all()

    assert criterion.W.grad is not None
    assert torch.isfinite(criterion.W.grad).all()


@pytest.mark.parametrize("loss_class", [ArcFaceNoAcos, CosFace])
def test_loss_generates_gradients(loss_class):
    """Los embeddings y los centros reciben gradientes válidos."""

    torch.manual_seed(42)

    criterion = loss_class(dim=64, n_classes=10)

    features = torch.randn(32, 64, requires_grad=True)
    z = F.normalize(features, dim=1)

    labels = torch.randint(0, 10, (32,))

    loss = criterion(z, labels)
    loss.backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert features.grad.abs().sum() > 0

    assert criterion.W.grad is not None
    assert torch.isfinite(criterion.W.grad).all()
    assert criterion.W.grad.abs().sum() > 0


def test_arcface_no_acos_is_monotonic():
    """El logit objetivo no debe aumentar al crecer theta."""

    criterion = ArcFaceNoAcos(
        dim=3, n_classes=2, s=30.0, m=0.4
    )

    with torch.no_grad():
        criterion.W.copy_(
            torch.tensor([
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ])
        )

    theta = torch.linspace(0, math.pi, 1000)

    z = torch.stack([
        torch.cos(theta),
        torch.sin(theta),
        torch.zeros_like(theta),
    ], dim=1)

    # El logit de la clase negativa es constante.
    # Por tanto, la pérdida debe crecer monótonamente
    # al alejarnos del centro de la clase objetivo.
    losses = torch.stack([
        criterion(
            embedding.unsqueeze(0),
            torch.tensor([0]),
        ).detach()
        for embedding in z
    ])

    differences = torch.diff(losses)

    assert torch.all(differences >= -1e-6)


@pytest.mark.parametrize("loss_class", [ArcFaceNoAcos, CosFace])
def test_margin_makes_classification_harder(loss_class):
    """Agregar un margen aumenta la dificultad de clasificación."""

    torch.manual_seed(42)

    no_margin = loss_class(dim=64, n_classes=10, m=0.0)
    with_margin = loss_class(dim=64, n_classes=10, m=0.35)

    with torch.no_grad():
        with_margin.W.copy_(no_margin.W)

    z = F.normalize(torch.randn(32, 64), dim=1)
    labels = torch.randint(0, 10, (32,))

    assert with_margin(z, labels) > no_margin(z, labels)


def test_cosface_matches_mathematical_definition():
    """Contrasta CosFace contra su definición explícita."""

    torch.manual_seed(42)

    criterion = CosFace(dim=64, n_classes=10, s=30.0, m=0.35)

    z = F.normalize(torch.randn(32, 64), dim=1)
    labels = torch.randint(0, 10, (32,))

    centers = F.normalize(criterion.W, dim=1)

    expected_logits = z @ centers.T

    expected_logits[
        torch.arange(len(labels)), labels
    ] -= criterion.m

    expected_logits = criterion.s * expected_logits

    expected_loss = F.cross_entropy(
        expected_logits, labels
    )

    actual_loss = criterion(z, labels)

    torch.testing.assert_close(
        actual_loss,
        expected_loss,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "loss_name,expected_class",
    [
        ("arcface", ArcFace),
        ("arcface_no_acos", ArcFaceNoAcos),
        ("cosface", CosFace),
    ],
)
def test_criterion_factory(loss_name, expected_class):
    """Comprueba la integración entre Config y train.py."""

    cfg = Config(loss=loss_name)

    criterion = _build_criterion(
        cfg,
        num_classes=10,
        device=torch.device("cpu"),
    )

    assert isinstance(criterion, expected_class)