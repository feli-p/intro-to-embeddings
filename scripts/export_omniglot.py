"""Exporta Omniglot con una carpeta por caracter.

Los autores parten el dataset en:
 - background: 30 alfabetos
 - evaluation: 20 alfabetos

Se registra esa separación en el yaml de configuración creado.
"""

import argparse
from pathlib import Path

import yaml
from PIL import Image, ImageOps
from torchvision.datasets import Omniglot


# Configuración
TRAINING = {
    "gallery_frac": 0.5,
    "min_images": 2,
    "image_size": 32,
    "grayscale": True,
    "backbone": "small_cnn",
    "embedding_dim": 64,
    "arcface_s": 30.0,
    "arcface_m": 0.4,
    "epochs": 15,
    "batch_size": 64,
    "lr": 0.001,
    "weight_decay": 0.0005,
    "num_workers": 2,
    "seed": 0,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/omniglot"))
    parser.add_argument("--download-dir", type=Path, default=Path("data/_downloads"))
    parser.add_argument("--config", type=Path, default=Path("configs/omniglot.yaml"))
    args = parser.parse_args()

    test_ids = []
    n_images = 0
    for background in (True, False):
        source = Path(Omniglot(args.download_dir, background=background, download=True).target_folder)
        for character in sorted(p for p in source.glob("*/*") if p.is_dir()):
            # [alfabeto]__[caracter]
            identity = f"{character.parent.name}__{character.name}"
            folder = args.out / identity
            folder.mkdir(parents=True, exist_ok=True)
            for path in sorted(character.glob("*.png")):
                # Se invierten para quedar como el sintético y para que RandomAffine rellene con fondo
                image = ImageOps.invert(Image.open(path).convert("L"))
                image.save(folder / path.name)
                n_images += 1
            if not background:
                test_ids.append(identity)

    n_ids = sum(1 for p in args.out.iterdir() if p.is_dir())
    print(f"{n_ids} identidades · {n_images} imágenes en {args.out} · {len(test_ids)} de prueba")

    config = {"data_root": str(args.out), "test_ids": test_ids, **TRAINING}
    header = "# Generado por scripts/export_omniglot.py; prueba = los 20 alfabetos de evaluation.\n"
    args.config.write_text(header + yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    print(f"configuración en {args.config}")


if __name__ == "__main__":
    main()