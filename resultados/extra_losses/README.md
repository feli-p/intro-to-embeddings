# Evidencia experimental — ArcFaceNoAcos y CosFace

**Proyecto:** Embeddings para imágenes — Maestría en Ciencia de Datos, ITAM

**Contribución:** Gustavo Pardo

**Rama:** `feature/extra-losses`

## Objetivo

Consolidamos en este directorio la evidencia experimental correspondiente a la implementación y evaluación de ArcFaceNoAcos y CosFace.

El desarrollo matemático, las decisiones metodológicas, el análisis de resultados y las conclusiones se encuentran en el [README principal del proyecto](../../README.md).

## Alcance de la contribución

- Implementación de ArcFaceNoAcos y CosFace.
- Integración de ambas funciones de pérdida con el pipeline de entrenamiento.
- Incorporación de 19 pruebas unitarias adicionales.
- Comparación experimental sobre Synthetic y Omniglot.
- Corrección y validación de la frontera angular de ArcFaceNoAcos.
- Dos benchmarks computacionales de las funciones de pérdida.
- Consolidación de resultados y generación de nueve visualizaciones reproducibles.

## Resultados finales

| Dataset | Método | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
|---|---|---:|---:|---:|---:|
| Synthetic | Raw Pixels | 0.7650 | 0.9330 | 0.3970 | 0.2770 |
| Synthetic | ArcFace | 0.9675 | 0.9975 | 0.8320 | 0.7800 |
| Synthetic | ArcFaceNoAcos | 0.9750 | 1.0000 | 0.8356 | 0.7767 |
| Synthetic | CosFace | 0.9800 | 1.0000 | 0.8192 | 0.7756 |
| Omniglot | Raw Pixels | 0.2560 | 0.4460 | 0.0730 | 0.1790 |
| Omniglot | ArcFace | 0.7933 | 0.9439 | 0.6148 | 0.8634 |
| Omniglot | ArcFaceNoAcos | 0.7891 | 0.9437 | 0.6136 | 0.8697 |
| Omniglot | CosFace | 0.7968 | 0.9454 | 0.6029 | 0.8714 |

Conservamos la precisión original de las métricas de los modelos entrenados en `comparison.csv` y en los archivos `test.json`. Los baselines se registran con la precisión disponible de tres decimales.

## Organización de los resultados

| Archivo o directorio | Contenido |
|---|---|
| [comparison.csv](comparison.csv) | Métricas consolidadas, épocas seleccionadas y tiempos de entrenamiento. |
| [benchmark.csv](benchmark.csv) | Mediciones finales de eficiencia computacional. |
| [environment.txt](environment.txt) | Entorno experimental. |
| [requirements-figures.txt](requirements-figures.txt) | Dependencia adicional para generar visualizaciones. |
| [synthetic/](synthetic/) | Resultados de las tres funciones de pérdida sobre Synthetic. |
| [omniglot/](omniglot/) | Resultados de las tres funciones de pérdida sobre Omniglot. |
| [revalidation/](revalidation/) | Resultados consolidados y benchmark anteriores a la corrección angular. |
| [figures/](figures/) | Visualizaciones experimentales. |

Cada experimento entrenado contiene:

- `config.yaml`: configuración utilizada.
- `metrics.csv`: historial de entrenamiento y validación.
- `test.json`: resultados de evaluación open-set.

## Trazabilidad

| Commit | Descripción |
|---|---|
| `7432651` | Commit de referencia del equipo. |
| `a057247` | Implementación de ArcFaceNoAcos y CosFace, integración y pruebas unitarias. |
| `90560d0` | Corrección de frontera angular y pruebas directas de equivalencia de logits. |

Después de corregir la frontera angular, repetimos los entrenamientos de ArcFaceNoAcos en ambos datasets. Las métricas finales y las épocas seleccionadas coincidieron exactamente con los archivos JSON anteriores.

Los resultados consolidados de ArcFaceNoAcos corresponden a la implementación corregida. Los resultados de ArcFace y CosFace se conservaron, dado que sus implementaciones no fueron modificadas.

## Validación técnica

Obtuvimos 49 pruebas unitarias aprobadas:

- 30 pruebas originales del curso.
- 14 pruebas adicionales de las funciones de pérdida.
- 5 pruebas de equivalencia directa de logits y casos límite.

Para reproducir la validación desde la raíz del repositorio:

```bash
python -m pytest -v
```

## Visualizaciones

| Visualización | Archivo |
|---|---|
| Métricas Synthetic | [synthetic_metrics.png](figures/synthetic_metrics.png) |
| Métricas Omniglot | [omniglot_metrics.png](figures/omniglot_metrics.png) |
| Training Loss Synthetic | [synthetic_loss.png](figures/synthetic_loss.png) |
| Training Loss Omniglot | [omniglot_loss.png](figures/omniglot_loss.png) |
| Validation Accuracy Synthetic | [synthetic_val_accuracy.png](figures/synthetic_val_accuracy.png) |
| Validation Accuracy Omniglot | [omniglot_val_accuracy.png](figures/omniglot_val_accuracy.png) |
| Geometría de las pérdidas | [loss_geometry.png](figures/loss_geometry.png) |
| Costo computacional | [benchmark_runtime.png](figures/benchmark_runtime.png) |
| Comparación de benchmarks | [benchmark_speedup.png](figures/benchmark_speedup.png) |

## Reproducción

Generamos las visualizaciones directamente desde los archivos consolidados, sin necesidad de volver a entrenar los modelos.

Desde la raíz del repositorio:

```bash
python -m pip install \
    -r resultados/extra_losses/requirements-figures.txt

python scripts/plot_extra_results.py
```

Para reproducir el benchmark computacional:

```bash
python scripts/benchmark_losses.py
```

Utilizamos `scripts/collect_extra_results.py` para consolidar los resultados originales. El script referencia explícitamente los directorios de entrenamiento mediante sus timestamps. Para consolidar nuevas ejecuciones es necesario actualizar el diccionario `EXPERIMENTS`.

## Principales hallazgos

ArcFaceNoAcos conservó un desempeño comparable al de ArcFace original, con diferencias inferiores a un punto porcentual en todas las métricas evaluadas.

CosFace obtuvo el mayor Recall@1 observado en ambos datasets y presentó el menor costo computacional aislado en los dos benchmarks.

La hipótesis de reducir el costo computacional mediante la eliminación de `acos` no fue respaldada por nuestras mediciones.

Debido al uso de una sola semilla y a la variabilidad de los benchmarks, no afirmamos superioridad estadística ni una aceleración equivalente del entrenamiento completo.

## Control de versiones

Conservamos sin modificaciones los resultados originales del equipo y el protocolo de evaluación definido en `src/embeddings/evaluate.py`.

Los datasets, entornos virtuales, checkpoints y corridas de diagnóstico no forman parte de
