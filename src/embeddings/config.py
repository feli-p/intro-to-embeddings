"""Hiperparámetros del entrenamiento, cargados desde un YAML."""

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    # Datos
    data_root: str = "data/synthetic"
    test_frac: float = 0.2
    # si se da, estas identidades van a prueba y se ignora test_frac (MNIST: 8 y 9)
    test_ids: list[str] | None = None
    gallery_frac: float = 0.5
    val_frac: float = 0.1
    min_images: int = 2
    image_size: int = 32
    grayscale: bool = True

    # Modelo
    backbone: str = "small_cnn"
    pretrained: bool = True
    embedding_dim: int = 128

    # Función de pérdida
    loss: str = "arcface"

    # ArcFace y ArcFaceNoAcos
    arcface_s: float = 30.0
    arcface_m: float = 0.4

    # CosFace
    cosface_m: float = 0.35

    # TripletLoss (opcional)
    triplet_margin: float = 0.2

    # Entrenamiento
    epochs: int = 10
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 5e-4
    num_workers: int = 2
    seed: int = 0
    device: str = "auto"
    out_dir: str = "runs"

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        overrides: dict | None = None
    ) -> "Config":
        with open(path) as f:
            values = yaml.safe_load(f) or {}

        values.update(overrides or {})

        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)