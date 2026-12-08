"""Análisis de errores de una corrida ya entrenada. No modifica evaluate.py.

Uso, desde la raíz del repo:

    python scripts/analisis_errores.py runs/<carpeta_de_la_corrida>

Lee config.yaml y best.pt de la corrida, reconstruye el mismo split y escribe
en esa misma carpeta:

    errores.csv             una fila por query mal resuelta
    errores_ejemplos.png    queries fallidas, sus 3 vecinos y la respuesta correcta

Si las identidades se llaman <grupo>__<nombre> (en Omniglot: <alfabeto>__<caracter>)
también reporta qué fracción de los errores cae dentro del mismo grupo y el R@1
por grupo. En el sintético no hay grupos y esa parte se omite.
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: solo guarda el PNG
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from embeddings.config import Config
from embeddings.data import IdentityImageDataset, build_transforms, make_open_set_split
from embeddings.evaluate import embed_all
from embeddings.models import EmbeddingModel
from embeddings.train import resolve_device

GREEN, RED, GRAY = "#1b9e77", "#d95f02", "#444444"


def group_of(identity: str) -> str:
    return identity.split("__")[0]


def short(identity: str) -> str:
    return identity.replace("__", "\n")


def show(ax, path: str, title: str, color: str) -> None:
    ax.imshow(Image.open(path).convert("L"), cmap="gray")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(3)
    ax.set_title(title, fontsize=7)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="carpeta de la corrida, con config.yaml y best.pt")
    parser.add_argument("--n", type=int, default=8, help="cuántos errores dibujar")
    parser.add_argument("--seed", type=int, default=0, help="semilla para elegir cuáles dibujar")
    parser.add_argument("--mismo-grupo", action="store_true", help="dibujar solo errores dentro del mismo alfabeto")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    run_dir = args.run_dir
    cfg = Config.from_yaml(run_dir / "config.yaml")
    device = resolve_device(args.device)

    # mismo split que en el entrenamiento: es determinista dada la config
    split = make_open_set_split(
        Path(cfg.data_root),
        test_frac=cfg.test_frac,
        test_ids=cfg.test_ids,
        gallery_frac=cfg.gallery_frac,
        val_frac=cfg.val_frac,
        min_images=cfg.min_images,
        seed=cfg.seed,
    )
    _, eval_tf = build_transforms(cfg.image_size, cfg.grayscale)
    gallery_ds = IdentityImageDataset(split.gallery, eval_tf, cfg.grayscale)
    query_ds = IdentityImageDataset(split.query, eval_tf, cfg.grayscale)

    model = EmbeddingModel(
        cfg.backbone,
        cfg.embedding_dim,
        pretrained=False,  # los pesos reales vienen del checkpoint
        in_channels=1 if cfg.grayscale else 3,
    ).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device)["model"])

    zg = embed_all(model, gallery_ds, device)
    zq = embed_all(model, query_ds, device)
    sim = zq @ zg.T  # todo normalizado: producto punto = coseno
    order = sim.argsort(dim=1, descending=True)  # galería y queries son imágenes distintas: no hay auto-acierto
    top_sim = sim.gather(1, order[:, :3]).numpy()
    order = order.numpy()

    yg = np.array(gallery_ds.identities)
    yq = np.array(query_ds.identities)
    pred = yg[order[:, 0]]
    correct = pred == yq
    errors = ~correct

    print(f"\nqueries: {len(yq)} · errores: {errors.sum()} · R@1 aquí: {correct.mean():.3f}")
    test_json = run_dir / "test.json"
    if test_json.exists():
        official = json.loads(test_json.read_text())["recall@1"]
        flag = "" if abs(official - correct.mean()) < 1e-3 else "   ⚠ NO coincide con test.json: avísame"
        print(f"R@1 de test.json: {official:.3f}{flag}")

    # ---- errores.csv ----
    with open(run_dir / "errores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query", "identidad_real", "vecino1", "identidad_vecino1", "coseno_vecino1"])
        for q in np.where(errors)[0]:
            writer.writerow([query_ds.paths[q], yq[q], gallery_ds.paths[order[q, 0]], pred[q], f"{top_sim[q, 0]:.4f}"])

    # ---- pares más confundidos ----
    print("\nPares más confundidos (real → lo que predijo el modelo):")
    for (true_id, wrong_id), n in Counter(zip(yq[errors], pred[errors])).most_common(15):
        print(f"  {n:>3}×  {true_id}  →  {wrong_id}")

    # ---- análisis por grupo (alfabeto) ----
    has_groups = all("__" in name for name in set(yq) | set(yg))
    same_group = np.zeros(len(yq), dtype=bool)
    if has_groups:
        gq = np.array([group_of(i) for i in yq])
        gp = np.array([group_of(i) for i in pred])
        same_group = gq == gp

        gallery_ids = sorted(set(yg))
        n_ids = len(gallery_ids)
        size = Counter(group_of(i) for i in gallery_ids)
        observed = same_group[errors].mean()
        # si el vecino equivocado fuera una identidad cualquiera distinta de la real,
        # esta sería la fracción esperada que cae en el mismo alfabeto
        expected = np.mean([(size[g] - 1) / (n_ids - 1) for g in gq[errors]])
        print(f"\nErrores cuyo vecino equivocado es del MISMO alfabeto: {observed:.1%}")
        print(f"Esperado si el error fuera una identidad al azar:     {expected:.1%}")

        print("\nR@1 por alfabeto (de peor a mejor):")
        rows = [(g, size[g], correct[gq == g].mean()) for g in sorted(size)]
        for g, n, r1 in sorted(rows, key=lambda r: r[2]):
            print(f"  {g:<36} {n:>3} identidades   R@1 {r1:.3f}")

    # ---- figura con ejemplos ----
    candidates = np.where(errors & same_group)[0] if args.mismo_grupo else np.where(errors)[0]
    if len(candidates) == 0:
        print("\nNo hay errores que dibujar con ese filtro.")
        return
    chosen = random.Random(args.seed).sample(list(candidates), min(args.n, len(candidates)))

    fig, axes = plt.subplots(len(chosen), 5, figsize=(8.5, 1.9 * len(chosen)), squeeze=False)
    for r, q in enumerate(chosen):
        show(axes[r][0], query_ds.paths[q], f"query\n{short(yq[q])}", GRAY)
        for k in range(3):
            g = order[q, k]
            color = GREEN if yg[g] == yq[q] else RED
            show(axes[r][k + 1], gallery_ds.paths[g], f"vecino {k + 1} · {top_sim[q, k]:.2f}\n{short(yg[g])}", color)
        truth = int(np.where(yg == yq[q])[0][0])
        show(axes[r][4], gallery_ds.paths[truth], f"correcto (ejemplo)\n{short(yq[q])}", GREEN)
    fig.tight_layout()
    out = run_dir / "errores_ejemplos.png"
    fig.savefig(out, dpi=130)
    print(f"\nguardado: {out}\nguardado: {run_dir / 'errores.csv'}")


if __name__ == "__main__":
    main()