import random, sys
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

root = Path(sys.argv[1])                  # ej: data/synthetic
n_ids, n_img = 8, 6
random.seed(0)

carpetas = sorted(p for p in root.iterdir() if p.is_dir())
elegidas = random.sample(carpetas, n_ids)

fig, axes = plt.subplots(n_ids, n_img, figsize=(n_img * 1.5, n_ids * 1.5))
for fila, carpeta in enumerate(elegidas):
    imagenes = sorted(carpeta.glob("*.png"))[:n_img]
    for col in range(n_img):
        ax = axes[fila][col]
        ax.axis("off")
        if col < len(imagenes):
            ax.imshow(Image.open(imagenes[col]).convert("L"), cmap="gray")
        if col == 0:
            ax.set_title(carpeta.name, fontsize=7, loc="left")
plt.tight_layout()
plt.savefig("ver_datos.png", dpi=120)
print("guardado ver_datos.png")