"""Los datos. ESTE ARCHIVO LO IMPLEMENTAN USTEDES.

Tres piezas:

1. `make_open_set_split` — decide qué imágenes van a entrenamiento, a galería
   y a queries. Es donde se gana o se pierde el ejercicio.
2. `IdentityImageDataset` — carga una imagen y le pone su etiqueta.
3. `build_transforms` — las augmentations de entrenamiento y el
   preprocesamiento de evaluación.

Los tests de `tests/test_split.py` y `tests/test_dataset.py` son su lista de
pendientes: hoy fallan todos, y cuando pasen todos esta parte está lista.

Formato esperado en disco, una carpeta por identidad:

    data/<dataset>/<identidad>/<imagen>.png

El nombre de la carpeta ES la identidad. No hace falta ningún CSV.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import random
from PIL import Image

# (ruta de la imagen, nombre de su identidad)
Item = tuple[Path, str]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class Split:
    train: list[Item]
    val: list[Item]
    gallery: list[Item]
    query: list[Item]


def make_open_set_split(
    root: Path,
    test_frac: float = 0.2,
    test_ids: list[str] | None = None,
    gallery_frac: float = 0.5,
    val_frac: float = 0.1,
    min_images: int = 2,
    seed: int = 0,
) -> Split:
    """Reparte IDENTIDADES entre entrenamiento y prueba; luego, dentro de
    prueba, reparte IMÁGENES entre galería y queries.

    Pasos:

    1. Recorrer `root`: cada subcarpeta es una identidad, y sus archivos con
       extensión en `IMAGE_EXTENSIONS` son sus imágenes.
    2. Descartar las identidades con menos de `min_images` imágenes. Con una
       sola imagen no hay par positivo que aprender, y en prueba no se puede
       poner a la vez en galería y en queries.
    3. Elegir las identidades de prueba:
       - si `test_ids` viene dado, son exactamente esas (MNIST usa `["8", "9"]`).
         Compárenlas como texto: el YAML puede entregar `8` como entero;
       - si no, una fracción `test_frac` de las identidades, al azar con `seed`.
       Todas las imágenes de una identidad de entrenamiento van a `train`.
    4. Para cada identidad de prueba, mandar ~`gallery_frac` de sus imágenes a
       `gallery` y el resto a `query`, dejando al menos una de cada lado.
    5. Validación: de cada identidad de entrenamiento con al menos 3 imágenes,
       apartar ~`val_frac` de ellas (al menos 1) a `val`, dejando 2 o más en
       `train`. Con `val_frac = 0`, `val` queda vacía.

    Para qué sirve `val`: `train.py` la compara contra los centros de ArcFace
    al final de cada época y se queda con la mejor. Son identidades que el
    modelo ya conoce, así que ese número sale optimista; no importa, porque
    solo se usa para ordenar épocas. Prueba se evalúa una sola vez, al final.
    Háganla después de armar prueba: cambiar `val_frac` no debe mover el split
    de prueba.

    La regla que no se puede romper: **ninguna identidad aparece en
    entrenamiento y en prueba a la vez.** Repartir imágenes primero e
    identidades después es exactamente la fuga que vimos en la sesión 1.

    Tiene que ser determinista: la misma `seed` produce el mismo split. Ordenen
    carpetas y archivos antes de barajar, porque el orden de `iterdir()` depende
    del sistema operativo.

    Devuelve un `Split` con cuatro listas de `(ruta, identidad)`.
    """
    rng = random.Random(seed)

    # 1. Inventario
    images_by_id = {}
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        images = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        # 2. Descartar identidades con menos de min_images imágenes
        if len(images) >= min_images:
            images_by_id[folder.name] = images
    identities = list(images_by_id)

    # 3. Elegir identidades
    if test_ids is not None:
        test_set = {str(name) for name in test_ids}
    else:
        shuffled = identities.copy()
        rng.shuffle(shuffled)
        test_set = set(shuffled[:round(test_frac * len(identities))])
    train_ids = [name for name in identities if name not in test_set]

    # 4. Armar gallery y query
    gallery, query = [], []
    for name in identities:
        if name not in test_set:
            continue
        images = images_by_id[name].copy()
        rng.shuffle(images)
        n_gallery = min(max(round(gallery_frac * len(images)), 1), len(images) - 1)
        gallery += [(path, name) for path in images[:n_gallery]]
        query += [(path, name) for path in images[n_gallery:]]

    # 5. Grupo de validación
    val_rng = random.Random(seed + 1)
    train, val = [], []
    for name in train_ids:
        images = images_by_id[name].copy()
        n_val = 0
        if val_frac > 0 and len(images) >= 3:
            # al menos 1 a validación y al menos 2 se quedan en train
            n_val = min(max(round(val_frac * len(images)), 1), len(images) - 2)
            val_rng.shuffle(images)
        val += [(path, name) for path in images[:n_val]]
        train += [(path, name) for path in images[n_val:]]

    return Split(train=train, val=val, gallery=gallery, query=query)


class IdentityImageDataset(Dataset):
    """Dataset de imágenes etiquetadas por identidad.

    Recibe una lista de `(ruta, identidad)`, como las de `Split`, y una
    transformación. Tiene que:

    - asignar a cada identidad un entero de clase: su posición en la lista
      ordenada de nombres, de 0 a `num_classes - 1`. ArcFace necesita esos
      enteros, y `train.py` usa la misma regla para etiquetar la validación;
    - en `__getitem__(i)`: abrir la imagen con PIL, convertirla a `"L"` (gris)
      o `"RGB"` según `grayscale`, aplicarle `transform` y devolver
      `(tensor, entero_de_clase)`;
    - exponer tres atributos que usa `evaluate.py`:
        `paths`        lista de rutas como texto, una por imagen, en orden;
        `identities`   lista de nombres de identidad, una por imagen, en orden;
        `num_classes`  número de identidades distintas.

    La evaluación compara `identities` y no los enteros de clase: la galería y
    las queries son datasets separados y cada uno numera a su manera.
    """

    def __init__(
        self,
        items: list[Item],
        transform: Callable,
        grayscale: bool = True,
    ):
        self.paths = [str(path) for path, _ in items]
        self.identities = [identity for _, identity in items]
        names = sorted(set(self.identities))
        class_of = {name: k for k, name in enumerate(names)}
        self.labels = [class_of[name] for name in self.identities]
        self.num_classes = len(names)
        self.transform = transform
        self.mode = "L" if grayscale else "RGB"

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[i]) as image:
            image = image.convert(self.mode)
        return self.transform(image), self.labels[i]


def build_transforms(
    image_size: int,
    grayscale: bool = True,
) -> tuple[Callable, Callable]:
    """Devuelve `(transform_de_entrenamiento, transform_de_evaluación)`.

    Las dos reciben una imagen PIL y devuelven un tensor
    `(C, image_size, image_size)`, con C = 1 si `grayscale` y 3 si no.

    - **Entrenamiento**: augmentations que preserven la identidad. Piensen en
      su dominio: voltear horizontalmente una «b» la convierte en «d», y pasar a
      gris un producto cuyo color es su identidad la destruye.
    - **Evaluación**: nada aleatorio. Solo redimensionar y convertir a tensor (y
      normalizar, si normalizan en entrenamiento). La misma imagen tiene que dar
      siempre el mismo tensor, o los números no son reproducibles.

    Con un backbone preentrenado (`resnet18`, `mobilenet_v3_small`) y en color,
    conviene normalizar con la media y la desviación estándar de ImageNet:
    `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
    """
    resize = transforms.Resize((image_size, image_size))
    to_tensor = transforms.ToTensor()

    if grayscale:
        # Para símbolos: rotar, mover y escalar un poco no cambia el símbolo
        train_tf = transforms.Compose([
            resize,
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            to_tensor,
        ])
        eval_tf = transforms.Compose([resize, to_tensor])
        return train_tf, eval_tf

    # Para otras imágenes
    # Normalización de ImageNet
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        to_tensor,
        normalize,
    ])
    eval_tf = transforms.Compose([resize, to_tensor, normalize])
    return train_tf, eval_tf
