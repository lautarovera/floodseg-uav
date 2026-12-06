# Evaluación rápida de daños por inundación con imágenes de drone

**TP Final — Visión por Computadora II (CEIA, FIUBA, cohorte 26)**
Matías Coulougian · Lautaro Vera · Denis Zhbankov

> Iniciado dentro del repo del curso (`vision_computadora_II/TP_Final`) y migrado acá con su historial de commits.

Prototipo de segmentación semántica sobre imágenes aéreas de drone para distinguir calles y edificios
**inundados vs. no inundados** y estimar indicadores de impacto (% de área inundada, calles intransitables,
edificios afectados). Motivado por eventos como las inundaciones de Rio Grande do Sul (2024) y Bahía Blanca (2025).

## Alcance

- **Comparación principal:** U-Net vs DeepLabV3, ambos con encoder ResNet-50 pre-entrenado (fine-tuning).
  Métricas: IoU por clase, mIoU y latencia.
- **Generalización:** evaluación sobre datasets de otros países y ángulos de cámara, con mapeo de clases a un esquema común.
- **Demo:** inferencia sobre un video corto de drone con overlay de máscaras e indicadores.
- **Fuera de alcance:** YOLO-seg y SAM (no comparables directo con mIoU semántico) → trabajo futuro.

> Las superficies se reportan como **proporción de píxeles** (estimación preliminar): no se cuenta con la escala
> real (GSD) de las imágenes.

## Datasets

| Dataset | Rol | Imágenes | Clases | Licencia |
|---|---|---|---|---|
| [FloodNet Supervised v1.0](https://github.com/BinaLab/FloodNet-Supervised_v1.0) | train / val / test | 2343 (4000×3000) | 10 | CDLA-Permissive 1.0 |
| [AIFloodSense](https://www.kaggle.com/datasets/cpanag/aifloodsense) | generalización | 470 (1024×768) | bg / flood / sky / building | CC BY-NC 4.0 |
| [Flood Area Segmentation](https://www.kaggle.com/datasets/faizalkarim/flood-area-segmentation) | generalización | 290 (283 usadas) | agua (binario) | CC0 |
| [Flood Semantic Segmentation](https://www.kaggle.com/datasets/lihuayang111265/flood-semantic-segmentation-dataset) | generalización | 663 (512×512) | agua (binario) | CC BY-NC-SA 4.0 |

Estos tres datasets no se usan para entrenar, así que se evalúan con **todos sus splits**. De Flood Area se excluyen
7 pares cuya máscara no coincide en tamaño con la imagen (algunas están intercambiadas, p. ej. `14.jpg`/`15.jpg`); no se
detectaron duplicados (pHash) entre FloodNet y estos datasets. Todo se evalúa a 512×384 (las imágenes se reescalan).

### Compatibilidad de clases

Los modelos predicen las 10 clases de FloodNet. Para evaluar en los otros datasets, predicción y ground truth se
proyectan a un esquema común (`src/flood/classes.py`):

| FloodNet | esquema `water` | esquema AIFloodSense |
|---|---|---|
| road-flooded, water | water | flood |
| building-flooded, building-non-flooded | no-water | building |
| background, road-non-flooded, tree, vehicle, pool, grass | no-water | background |
| — (sky, sólo AIFloodSense) | ignorado | ignorado |

## Resultados

Entrenamiento de ambos modelos con la misma receta (30 epochs, AdamW lr 1e-4, batch 8, 512×384, CE con pesos) en una
RTX 5080. **Una sola corrida (semilla 42)**: diferencias de pocos puntos de mIoU no son concluyentes.

**In-domain (FloodNet test, 448 imágenes):**

| Modelo | mIoU | road-flooded | building-flooded | water | Params | Latencia* |
|---|---|---|---|---|---|---|
| U-Net (ResNet-50) | 0,665 | 0,610 | 0,665 | 0,751 | 32,5 M | 4,5 ms (224 FPS) |
| DeepLabV3 (ResNet-50) | 0,667 | 0,616 | 0,634 | 0,780 | 39,6 M | 10,8 ms (92 FPS) |

\* batch 1, 512×384, RTX 5080 (no es una T4).

**Generalización (mIoU, esquemas comunes de la sección anterior):**

| Dataset | Imágenes | U-Net | DeepLabV3 |
|---|---|---|---|
| AIFloodSense | 470 | 0,448 | 0,408 |
| Flood Area Segmentation | 283 | 0,513 | 0,459 |
| Flood Semantic Segmentation | 663 | 0,441 | 0,450 |

Ambos modelos empatan en FloodNet (U-Net es ~2,4× más rápida). El mIoU de generalización no es comparable 1:1 con el
in-domain (esquemas de 2–3 clases en vez de 10); lo relevante es el orden entre modelos y que ninguno domina en todos los datasets.
Detalle por clase, curvas y demo en `notebooks/tp_inundaciones.ipynb`; historiales en `outputs/`.

## Instalación

Requiere Python 3.12. Con [uv](https://docs.astral.sh/uv/) (recomendado; usa `pyproject.toml` + `uv.lock`):

```bash
git clone https://github.com/lautarovera/floodseg-uav.git
cd floodseg-uav
uv sync                              # crea .venv con las versiones exactas del lock
```

Alternativa con pip: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

Descargar los datasets (~12.6 GB en total; se puede reanudar si se corta):

```bash
uv run python scripts/download_data.py
```

**Checkpoints entrenados** (para evaluar o correr la demo sin reentrenar): bajar los 4 `.pth` del
[Release v1.0-checkpoints](https://github.com/lautarovera/floodseg-uav/releases/tag/v1.0-checkpoints) a `models/`
(`*_best.pth` = pesos que se evalúan; `*_last.pth` = estado del epoch 30, que le indica al notebook que el
entrenamiento ya terminó y lo saltea con `RUN_TRAINING = True`).

```bash
gh release download v1.0-checkpoints -R lautarovera/floodseg-uav -D models
```

## Uso

Abrir `notebooks/tp_inundaciones.ipynb` con el kernel del venv:

```bash
uv run jupyter lab notebooks/tp_inundaciones.ipynb
```

El notebook también corre en **Google Colab** (GPU T4): clona el repo, instala las dependencias faltantes y baja los
datos. Monta Google Drive y persiste ahí `models/` (checkpoints `best` y `last`, el entrenamiento se retoma solo),
`outputs/` y el cache redimensionado de FloodNet; con el cache en Drive no vuelve a bajar FloodNet crudo.
Para entrenar de verdad poner `RUN_TRAINING = True`; con `False` sólo corre un smoke test de pocos batches.

## Estructura

```
floodseg-uav/
├── notebooks/tp_inundaciones.ipynb   # pipeline completo: EDA → entrenamiento → evaluación → demo
├── src/flood/
│   ├── classes.py   # clases FloodNet, paleta, mapeos a esquemas de test
│   ├── data.py      # pares imagen/máscara por dataset, Dataset de PyTorch, cache redimensionado
│   ├── models.py    # U-Net y DeepLabV3 (smp, ResNet-50 ImageNet), DeepLabV3 torchvision alt., latencia
│   ├── metrics.py   # matriz de confusión → IoU / mIoU / F1
│   └── impact.py    # % área inundada, calles intransitables, edificios afectados
├── scripts/download_data.py
├── docs/
│   ├── conference-latex-template.zip   # template IEEE original
│   └── paper/                          # template extraído, base del paper (entregable 5.A)
├── pyproject.toml / uv.lock            # dependencias (uv); requirements.txt para pip / Colab
├── data/            # raw/ y processed/ (no versionados)
├── models/          # checkpoints (no versionados)
└── outputs/         # historiales, figuras, videos
```
