# Embeddings para imágenes

Curso de Embeddings — Maestría en Ciencia de Datos, ITAM.

## Objetivo del proyecto

Desarrollamos un sistema de aprendizaje de representaciones visuales mediante embeddings normalizados, orientado a la recuperación y verificación de imágenes bajo un protocolo open-set.

Nuestro objetivo es evaluar la capacidad de generalización de los embeddings sobre identidades no observadas durante el entrenamiento y determinar qué ventajas ofrecen las representaciones aprendidas frente a la comparación directa de píxeles.

Utilizamos dos conjuntos de datos:

- **Synthetic:** dataset sintético común establecido por el curso.
- **Omniglot:** dataset de caracteres manuscritos, con una separación estricta por alfabetos entre entrenamiento y prueba.

Como extensión del proyecto, implementamos y evaluamos dos funciones de pérdida adicionales: **ArcFaceNoAcos y CosFace**, comparándolas contra ArcFace original en términos de desempeño predictivo, convergencia y eficiencia computacional.

## Instalación y configuración del entorno

El proyecto requiere Python 3.10 o una versión posterior.

Para reproducir nuestros experimentos desde esta rama:

```bash
git clone https://github.com/feli-p/intro-to-embeddings.git
cd intro-to-embeddings
git switch feature/extra-losses

python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Realizamos nuestros experimentos utilizando Python 3.12.3, PyTorch 2.15.0 y CPU como dispositivo de entrenamiento.

La configuración detallada del entorno experimental se encuentra en [environment.txt](resultados/extra_losses/environment.txt).

### Validación del entorno

Antes de generar los datasets y comenzar los entrenamientos, verificamos el funcionamiento del pipeline mediante:

```bash
python scripts/smoke_test.py
```

El smoke test finalizó correctamente, confirmando que la pérdida disminuye durante el entrenamiento y que los embeddings generados tienen norma unitaria.

Para nuestros experimentos seleccionamos `small_cnn` como backbone. El repositorio también soporta arquitecturas preentrenadas como ResNet18 y MobileNetV3 Small, aunque no forman parte de la comparación experimental reportada en esta rama.

## Implementación

Completamos los componentes de procesamiento y preparación de datos definidos en `src/embeddings/data.py`.

| Componente | Descripción |
|---|---|
| `make_open_set_split` | Separa identidades entre entrenamiento y prueba. Distribuye las imágenes de prueba entre Gallery y Query y reserva imágenes de entrenamiento para validación. |
| `IdentityImageDataset` | Carga las imágenes, asigna etiquetas de clase y expone los atributos requeridos por el pipeline de evaluación. |
| `build_transforms` | Implementa las transformaciones de entrenamiento y el preprocesamiento determinista utilizado durante la evaluación. |

Conservamos sin modificaciones el archivo `src/embeddings/evaluate.py`, respetando el protocolo de evaluación común establecido por el profesor.

### Validación mediante pruebas unitarias

Ejecutamos la suite completa mediante:

```bash
python -m pytest -v
```

Obtuvimos el siguiente resultado:

```text
49 passed
```

| Suite de pruebas | Resultado |
|---|---:|
| Pruebas originales del curso | 30/30 |
| Pruebas adicionales de las funciones de pérdida | 14/14 |
| Equivalencia directa de logits y casos límite | 5/5 |
| **Total** | **49/49** |

Las pruebas cubren la preparación de datos, la separación de identidades, las transformaciones, la normalización de embeddings, las métricas de evaluación y el comportamiento matemático de las funciones de pérdida adicionales.

## Los datos

Organizamos ambos datasets mediante una estructura de carpetas por identidad, donde el nombre de cada carpeta representa una clase:

```text
data/<dataset>/<identidad>/<imagen>.png
```

### Synthetic

Utilizamos el dataset sintético común del curso, compuesto por 200 identidades y 4,000 imágenes generadas mediante una semilla fija.

Conservamos los argumentos originales de `make_synthetic.py` y la configuración de datos de `configs/synthetic.yaml`, garantizando la comparabilidad con los resultados del equipo.

El comando utilizado para generar el dataset fue:

```bash
python scripts/make_synthetic.py
```

Reservamos el 20% de las identidades exclusivamente para evaluación open-set.

### Omniglot

Seleccionamos Omniglot como segundo dataset debido a su diversidad de caracteres, alfabetos y estilos de escritura.

Utilizamos la separación original del dataset:

- Background: 30 alfabetos para entrenamiento y validación.
- Evaluation: 20 alfabetos reservados exclusivamente para prueba.

Esta estrategia exige que el modelo generalice tanto a identidades desconocidas como a alfabetos que no observó durante el entrenamiento.

El script de conversión `scripts/export_omniglot.py` genera una carpeta por carácter e invierte la polaridad de las imágenes para obtener trazos claros sobre fondo oscuro, manteniendo consistencia con el dataset sintético y las transformaciones de entrenamiento.

Generamos el dataset mediante:

```bash
python scripts/export_omniglot.py \
    --config /tmp/omniglot_generated.yaml
```

Utilizamos una configuración temporal para evitar sobrescribir `configs/omniglot.yaml`, previamente versionado por el equipo.

Verificamos que ambas configuraciones fueran idénticas, incluyendo las 659 identidades reservadas para prueba.

### Distribución de los datasets

| Partición | Synthetic | Omniglot |
|---|---:|---:|
| Identidades totales | 200 | 1,623 |
| Imágenes totales | 4,000 | 32,460 |
| Identidades de entrenamiento | 160 | 964 |
| Identidades de prueba | 40 | 659 |
| Train | 2,880 | 17,352 |
| Validation | 320 | 1,928 |
| Gallery | 400 | 6,590 |
| Query | 400 | 6,590 |

### Auditoría de las particiones

Antes de entrenar los modelos, verificamos las siguientes propiedades:

- Ausencia de fuga de identidades entre entrenamiento y prueba.
- Ausencia de fuga de alfabetos en Omniglot.
- Identidades de validación pertenecientes al conjunto de entrenamiento.
- Correspondencia de identidades entre Gallery y Query.
- Ausencia de rutas de imágenes compartidas entre particiones.
- Asignación de todas las imágenes a una partición.
- Consistencia con las configuraciones experimentales originales del equipo.

Ambos datasets aprobaron todas las validaciones realizadas.

## Arquitectura y entrenamiento

Seleccionamos `small_cnn` como backbone para mantener una arquitectura ligera, compatible con entrenamiento en CPU y comparable entre los dos datasets.

Utilizamos embeddings normalizados de 64 dimensiones y mantuvimos constantes las condiciones de entrenamiento para estudiar específicamente el efecto de las funciones de pérdida.

### Configuración experimental

| Parámetro | Valor |
|---|---|
| Backbone | small_cnn |
| Dimensión del embedding | 64 |
| Tamaño de imagen | 32 × 32 |
| Canales | 1 |
| Épocas | 15 |
| Batch size | 64 |
| Optimizador | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0005 |
| Scheduler | CosineAnnealingLR |
| Escala | 30 |
| Margen ArcFace | 0.4 rad |
| Margen ArcFaceNoAcos | 0.4 rad |
| Margen CosFace | 0.35 |
| Semilla | 0 |
| Dispositivo | CPU |

### Funciones de pérdida disponibles

Extendimos el pipeline de entrenamiento para seleccionar la función de pérdida mediante la configuración YAML o los argumentos de línea de comandos.

| Valor de `loss` | Función |
|---|---|
| `arcface` | ArcFace original. Opción predeterminada. |
| `arcface_no_acos` | ArcFace mediante identidad trigonométrica y corrección de monotonía. |
| `cosface` | CosFace con margen aditivo sobre la similitud coseno. |

TripletLoss permanece fuera del alcance de los dos adicionales seleccionados.

### Parámetros de ejecución

El pipeline permite configurar los experimentos mediante:

- `--config`: archivo YAML con la configuración experimental.
- `--set CLAVE=VALOR`: sobrescritura de hiperparámetros definidos en `src/embeddings/config.py`.
- `--device`: selección del dispositivo de entrenamiento.
- `--set loss=VALOR`: selección de la función de pérdida.

### Reproducción de los entrenamientos

Para reproducir la comparación experimental de las tres funciones de pérdida sobre ambos datasets:

```bash
for dataset in synthetic omniglot; do
    for loss in arcface arcface_no_acos cosface; do
        python scripts/run_train.py \
            --config "configs/$dataset.yaml" \
            --set loss="$loss" \
            --device cpu || exit 1
    done
done
```

Cada corrida genera los siguientes archivos en `runs/<nombre>/`:

| Archivo | Contenido |
|---|---|
| `config.yaml` | Configuración experimental utilizada. |
| `metrics.csv` | Pérdida, exactitud de validación, learning rate y tiempo por época. |
| `best.pt` | Checkpoint seleccionado mediante validación. |
| `test.json` | Resultados finales de evaluación open-set. |

Seleccionamos el mejor checkpoint mediante la exactitud de validación y utilizamos la pérdida de validación como criterio de desempate.

La evaluación de prueba se realizó al finalizar cada corrida, utilizando el checkpoint seleccionado. No utilizamos las métricas de prueba para seleccionar épocas ni ajustar hiperparámetros.

## La línea base: píxeles crudos

Evaluamos un baseline de recuperación mediante similitud directa entre imágenes representadas por sus píxeles, sin utilizar un modelo entrenado.

Mantuvimos las mismas particiones y el mismo protocolo de evaluación que para los embeddings aprendidos.

Los comandos utilizados fueron:

```bash
python scripts/baseline_pixels.py --config configs/synthetic.yaml

python scripts/baseline_pixels.py --config configs/omniglot.yaml
```

### Resultados del baseline

| Dataset | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
|---|---:|---:|---:|---:|
| Synthetic | 0.765 | 0.933 | 0.397 | 0.277 |
| Omniglot | 0.256 | 0.446 | 0.073 | 0.179 |

Reprodujimos los resultados reportados previamente por el equipo en las cuatro métricas, a la precisión disponible.

Observamos que Omniglot representa un problema de recuperación más exigente bajo nuestro protocolo experimental, particularmente cuando utilizamos representaciones directas de píxeles.

## Puntos extra

Implementamos dos de los adicionales propuestos por el curso:

- [x] ArcFace sin `acos`, mediante una identidad trigonométrica.
- [x] CosFace.

Nuestra contribución incluye la implementación matemática, integración con el pipeline, pruebas unitarias, comparación experimental sobre ambos datasets y análisis de eficiencia computacional.

### ArcFaceNoAcos

Reformulamos ArcFace mediante la identidad trigonométrica:

$$
\cos(\theta+m)=\cos\theta\cos m-\sqrt{1-\cos^2\theta}\sin m
$$

Esta formulación evita el cálculo explícito de la función inversa del coseno.

Identificamos que la formulación original deja de ser monótona en la región donde el ángulo más el margen supera a pi.

Incorporamos una corrección de monotonía para dicha región, así como restricciones numéricas para mantener pérdidas y gradientes finitos en los extremos evaluados del coseno.

Definiendo el umbral y la corrección como:

$$
t=\cos(\pi-m)
$$

$$
\delta=m\sin(\pi-m)
$$

Obtenemos la siguiente implementación por partes:

$$
\phi(c)=
\begin{cases}
c\cos m-\sqrt{1-c^2}\sin m, & c\geq t\\
c-\delta, & c<t
\end{cases}
$$

Donde el logit objetivo corresponde a la función anterior multiplicada por la escala.

La corrección conserva la monotonía, aunque introduce una discontinuidad en la frontera angular.

### Validación y corrección de frontera

Durante las pruebas directas de equivalencia de logits detectamos una discrepancia en el punto exacto donde el ángulo más el margen es igual a pi.

Corregimos la condición de selección de la región angular:

```python
cos >= self.th
```

Después de la corrección:

- Aprobamos las 49 pruebas unitarias.
- Repetimos los entrenamientos de ArcFaceNoAcos sobre ambos datasets.
- Obtuvimos exactamente las mismas métricas finales y épocas seleccionadas que en las ejecuciones anteriores, según los archivos JSON.

La equivalencia se verificó en la región angular válida y bajo las tolerancias numéricas de nuestras pruebas. No afirmamos equivalencia global, debido a la corrección de monotonía y al tratamiento de los cosenos extremos.

### CosFace

Implementamos CosFace mediante un margen aditivo directamente sobre la similitud coseno de la clase objetivo:

$$
l_y=s(\cos\theta_y-m)
$$

A diferencia de ArcFace, CosFace aplica el margen sobre el coseno en lugar de aplicarlo sobre el ángulo.

Evaluamos su comportamiento bajo el mismo protocolo experimental, manteniendo constantes el backbone, las particiones, la dimensión del embedding, el optimizador y la semilla.

### Comparación geométrica

![Comparación geométrica de las funciones de pérdida](resultados/extra_losses/figures/loss_geometry.png)

La comparación permite observar la coincidencia entre ArcFace y ArcFaceNoAcos en la región angular válida, el efecto de la corrección de monotonía y la diferencia introducida por el margen aditivo de CosFace.

## Resultados experimentales

### Resultados de referencia del equipo

Conservamos sin modificaciones los resultados originales del equipo:

- [Synthetic — ArcFace](resultados/synthetic_small_cnn/)
- [Omniglot — ArcFace](resultados/omniglot_small_cnn/)
- [Baseline Synthetic](resultados/synthetic_pixels.txt)
- [Baseline Omniglot](resultados/omniglot_pixels.txt)

Para evaluar nuestras funciones de pérdida adicionales, reproducimos también ArcFace original en nuestro entorno experimental, evitando depender exclusivamente de resultados obtenidos en otra computadora.

### Comparación de funciones de pérdida

| Dataset | Método | Recall@1 | Recall@5 | mAP | TAR@FAR=1% |
|---|---|---:|---:|---:|---:|
| Synthetic | Raw Pixels | 0.7650 | 0.9330 | 0.3970 | 0.2770 |
| Synthetic | ArcFace | 0.9675 | 0.9975 | 0.8320 | **0.7800** |
| Synthetic | ArcFaceNoAcos | 0.9750 | **1.0000** | **0.8356** | 0.7767 |
| Synthetic | CosFace | **0.9800** | **1.0000** | 0.8192 | 0.7756 |
| Omniglot | Raw Pixels | 0.2560 | 0.4460 | 0.0730 | 0.1790 |
| Omniglot | ArcFace | 0.7933 | 0.9439 | **0.6148** | 0.8634 |
| Omniglot | ArcFaceNoAcos | 0.7891 | 0.9437 | 0.6136 | 0.8697 |
| Omniglot | CosFace | **0.7968** | **0.9454** | 0.6029 | **0.8714** |

Los baselines se reportan con la precisión disponible de tres decimales. Conservamos la precisión original de los modelos entrenados en sus respectivos archivos `test.json` y en el archivo consolidado `comparison.csv`.

Recall@1, Recall@5 y mAP se calculan comparando Query contra Gallery.

TAR@FAR se calcula sobre pares de imágenes del conjunto Query, respetando la implementación original del curso. Para Omniglot se utiliza una submuestra reproducible de 3,000 imágenes.

### Synthetic

![Evaluación open-set de Synthetic](resultados/extra_losses/figures/synthetic_metrics.png)

Observamos que las tres funciones de pérdida superan al baseline en todas las métricas.

CosFace obtuvo el mayor Recall@1, mientras que ArcFaceNoAcos consiguió el mayor mAP y ArcFace original el mayor TAR@FAR.

### Omniglot

![Evaluación open-set de Omniglot](resultados/extra_losses/figures/omniglot_metrics.png)

En Omniglot observamos mejoras considerables respecto al baseline de píxeles crudos.

CosFace obtuvo el mayor Recall@1, Recall@5 y TAR@FAR observados, mientras que ArcFace original consiguió el mayor mAP.

Las diferencias entre las funciones de pérdida aprendidas son pequeñas en comparación con las mejoras obtenidas respecto al baseline.

## Análisis de convergencia

### Synthetic

![Training Loss Synthetic](resultados/extra_losses/figures/synthetic_loss.png)

![Validation Accuracy Synthetic](resultados/extra_losses/figures/synthetic_val_accuracy.png)

### Omniglot

![Training Loss Omniglot](resultados/extra_losses/figures/omniglot_loss.png)

![Validation Accuracy Omniglot](resultados/extra_losses/figures/omniglot_val_accuracy.png)

Observamos que las curvas de ArcFace y ArcFaceNoAcos presentan trayectorias prácticamente superpuestas en ambos datasets, consistentes con la similitud matemática de sus formulaciones.

CosFace presenta una trayectoria diferente debido a la naturaleza de su margen.

No interpretamos directamente una menor pérdida absoluta como evidencia de superioridad, dado que las funciones objetivo utilizan penalizaciones distintas.

En ambos datasets, CosFace obtuvo una menor exactitud de validación que ArcFace, pero un mayor Recall@1 sobre identidades desconocidas.

Este resultado ilustra que el desempeño de clasificación closed-set no necesariamente se traduce en el mismo orden de desempeño para recuperación open-set.

## Benchmark computacional

Además del desempeño predictivo, evaluamos el costo computacional aislado de las tres funciones de pérdida.

Utilizamos `torch.utils.benchmark` para medir el tiempo de forward y backward bajo condiciones controladas:

- CPU con un solo hilo.
- Batch size de 64.
- Embeddings de 64 dimensiones.
- 160 centros de clase para Synthetic.
- 964 centros de clase para Omniglot.
- Embeddings sintéticos normalizados.
- Centros de clase idénticos entre métodos.
- Calentamiento previo y mediciones repetidas.

Excluimos el backbone, la carga de imágenes, las transformaciones, el optimizador y la evaluación open-set para concentrar la medición en las funciones de pérdida.

El comando utilizado fue:

```bash
python scripts/benchmark_losses.py
```

### Resultados del benchmark final

| Método | Synthetic (µs) | Omniglot (µs) |
|---|---:|---:|
| ArcFace | 768.61 | 3080.93 |
| ArcFaceNoAcos | 868.59 | 4665.01 |
| CosFace | **648.31** | **1978.14** |

Los tiempos corresponden a la mediana del forward y backward, incluyendo la limpieza de gradientes.

![Costo computacional aislado](resultados/extra_losses/figures/benchmark_runtime.png)

Realizamos dos benchmarks, antes y después de la corrección de frontera de ArcFaceNoAcos.

![Comparación entre benchmarks](resultados/extra_losses/figures/benchmark_speedup.png)

En ambas mediciones observamos que CosFace presentó el menor tiempo mediano de ejecución.

El speedup observado respecto a ArcFace fue:

| Dataset | Speedup mínimo | Speedup máximo |
|---|---:|---:|
| Synthetic | 1.186x | 1.579x |
| Omniglot | 1.557x | 2.295x |

Estos valores corresponden al rango observado en los dos benchmarks, no a intervalos de confianza.

No interpretamos estas aceleraciones como una reducción equivalente del tiempo completo de entrenamiento ni del tiempo de inferencia.

## Qué falló

Nuestra hipótesis inicial planteaba que eliminar el cálculo explícito de `acos` reduciría el costo computacional de ArcFace.

Los resultados no respaldaron esta hipótesis.

ArcFaceNoAcos presentó un mayor tiempo mediano de forward y backward que ArcFace original en los dos escenarios y en ambos benchmarks.

Una posible explicación es que la reformulación incorpora múltiples operaciones tensoriales adicionales, incluyendo raíces cuadradas, multiplicaciones, restricciones numéricas y selección condicional.

Estas operaciones pueden compensar el ahorro de eliminar `acos` durante la ejecución eager de PyTorch. No realizamos un profiling individual que permita confirmar esta explicación como causa definitiva.

También identificamos una discrepancia matemática en la frontera angular durante las pruebas directas de logits. Corregimos la implementación y verificamos posteriormente que las métricas experimentales permanecieran iguales.

Estos hallazgos muestran la importancia de complementar el desarrollo matemático con pruebas unitarias y mediciones empíricas.

## Limitaciones

Identificamos las siguientes limitaciones en nuestra comparación:

- Utilizamos una sola semilla de entrenamiento.
- No realizamos pruebas de significancia estadística entre las funciones de pérdida.
- Las ejecuciones de revalidación conservan la misma semilla y no constituyen una evaluación de robustez entre semillas.
- Los márgenes de ArcFace y CosFace tienen interpretaciones matemáticas diferentes.
- No realizamos una búsqueda de hiperparámetros específica para cada función.
- ArcFaceNoAcos incluye una corrección de monotonía, por lo que no aislamos exclusivamente el efecto de eliminar `acos`.
- Los benchmarks se realizaron en CPU con un solo hilo y presentan variabilidad entre mediciones.
- La eficiencia computacional aislada no necesariamente se traduce en una mejora del entrenamiento completo.

Por lo tanto, interpretamos las diferencias entre las pérdidas como resultados empíricos de nuestra configuración experimental, no como evidencia de superioridad estadística o universal.

## Conclusiones

Demostramos experimentalmente que los embeddings aprendidos proporcionan representaciones visuales más discriminativas que el baseline de píxeles crudos en ambos datasets.

ArcFaceNoAcos conservó un desempeño comparable al de ArcFace original, con diferencias inferiores a un punto porcentual en todas las métricas evaluadas.

Sin embargo, eliminar `acos` no produjo la mejora computacional esperada en nuestra implementación.

CosFace obtuvo el mayor Recall@1 observado en Synthetic y Omniglot, además del menor costo computacional aislado en ambos benchmarks.

No identificamos una función de pérdida que domine simultáneamente todas las métricas.

Concluimos que la elección de una función de pérdida debe considerar el objetivo de recuperación o verificación, las propiedades del dominio y las restricciones computacionales.

Desde una perspectiva de ingeniería, CosFace constituye una alternativa interesante por su combinación de desempeño predictivo y menor costo aislado. Desde una perspectiva matemática, ArcFaceNoAcos permite estudiar la reformulación trigonométrica, la estabilidad numérica y las propiedades de monotonía del margen angular.

## Reproducibilidad de los resultados

Consolidamos los resultados experimentales en `resultados/extra_losses/`, preservando las configuraciones, historiales de entrenamiento y métricas de evaluación de cada experimento.

### Consolidación de resultados

Utilizamos el script:

```bash
python scripts/collect_extra_results.py
```

Este script recupera los resultados de los seis entrenamientos seleccionados y genera `comparison.csv`.

Los directorios de las ejecuciones originales están definidos explícitamente mediante sus timestamps. Para consolidar nuevas corridas es necesario actualizar el diccionario `EXPERIMENTS` del script.

### Regeneración de visualizaciones

Las nueve visualizaciones se generan directamente desde los resultados consolidados. No es necesario volver a entrenar los modelos.

```bash
python -m pip install \
    -r resultados/extra_losses/requirements-figures.txt

python scripts/plot_extra_results.py
```

### Evidencia experimental

| Archivo o directorio | Contenido |
|---|---|
| [README técnico](resultados/extra_losses/README.md) | Desarrollo matemático, metodología y análisis detallado de los adicionales. |
| [comparison.csv](resultados/extra_losses/comparison.csv) | Resultados consolidados de ocho combinaciones de método y dataset. |
| [benchmark.csv](resultados/extra_losses/benchmark.csv) | Resultados del benchmark computacional final. |
| [Synthetic](resultados/extra_losses/synthetic/) | Configuraciones, historiales y métricas finales. |
| [Omniglot](resultados/extra_losses/omniglot/) | Configuraciones, historiales y métricas finales. |
| [Revalidación](resultados/extra_losses/revalidation/) | Resultados anteriores a la corrección de frontera angular. |
| [Figuras](resultados/extra_losses/figures/) | Nueve visualizaciones experimentales. |
| [Entorno experimental](resultados/extra_losses/environment.txt) | Información del entorno utilizado. |

## Entregables

Documentamos nuestra contribución de acuerdo con los requisitos establecidos por el curso:

| Requisito | Evidencia |
|---|---|
| Implementación de `data.py` | Componentes completos y pruebas unitarias aprobadas. |
| Conversión del segundo dataset | `scripts/export_omniglot.py`. |
| Evaluación del sintético común | Resultados y baseline de Synthetic. |
| Evaluación del segundo dataset | Resultados y baseline de Omniglot. |
| Primer adicional | ArcFaceNoAcos, pruebas y resultados experimentales. |
| Segundo adicional | CosFace, pruebas y resultados experimentales. |
| Curvas comparativas | Visualizaciones reproducibles de entrenamiento. |
| Análisis de resultados y limitaciones | README principal y documentación técnica. |
| Presentación de 20 minutos | Presentación grupal de la sesión 3. |

La documentación de esta rama complementa los resultados y el análisis general desarrollados por el equipo.

## Criterios de evaluación

El curso establece la siguiente distribución:

- **50% resultado técnico:** funcionamiento del pipeline, corrección del split y consistencia de los resultados.
- **50% presentación:** decisiones experimentales, resultados, errores y conclusiones.
- Hasta **2 puntos adicionales** por las extensiones implementadas.

Orientamos nuestro desarrollo a estos criterios, priorizando la reproducibilidad, la validez del protocolo experimental y el análisis crítico de los resultados por encima de la optimización aislada de una métrica.

## Licencia

Código bajo MIT ([LICENSE](LICENSE)). Material didáctico bajo CC BY-NC-ND 4.0 ([LICENSE-MATERIAL.md](LICENSE-MATERIAL.md)).
