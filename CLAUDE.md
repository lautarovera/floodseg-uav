# floodseg-uav — contexto para Claude

TP Final de Visión por Computadora II (CEIA, FIUBA, cohorte 26): Matías Coulougian, Lautaro Vera, Denis Zhbankov.

## Entregables
- Paper IEEE 30 % · repo GitHub 20 % · presentación + video demo ≤2 min 50 %.
- Fecha: 7 dic 2026. Las pautas del curso dicen "20 de abril, clase 8": parece texto heredado, **confirmar con el docente**.
- Defensa (5.C): 10 min de exposición + 2 min de preguntas, exponen todos, video de ≤2 min narrado en vivo.

## Alcance acordado con el docente (no ampliar sin preguntar)
- Núcleo: **U-Net vs DeepLabV3** pre-entrenados, mIoU por clase + latencia, sobre FloodNet.
- Generalización: AIFloodSense + Flood Area + Flood Semantic, proyectando clases a esquema común (`src/flood/classes.py`).
- YOLO-seg / SAM: **descartados** (decisión del equipo, 6 dic 2026) → sólo como trabajo futuro en el paper. **Sin ByteTrack**: la demo es inferencia en video con overlay.
- Métricas de área = proporción de píxeles (estimación preliminar, sin GSD). Siempre aclararlo.

## Estado
- Entrenamiento terminado (30 epochs por modelo, una sola semilla, RTX 5080 local). Resultados finales: `README.md` → Resultados.
- Checkpoints: Release `v1.0-checkpoints` (`*_best.pth` se evalúan; `*_last.pth` marcan el entrenamiento como terminado).
- Notebook ejecutado de punta a punta, con outputs; historiales en `outputs/history_*.csv`; demo en `outputs/` (no versionada).

## Paper (entregable 5.A)
- Requisitos de las pautas: formato IEEE conference, **4–6 páginas (obligatorio)**. Secciones: Resumen, Introducción (contexto,
  objetivo y **≥1 caso real de un proyecto similar de ≤8 años**), Metodología/Diseño/Desarrollo, Resultados experimentales y
  análisis, **≥5 conclusiones**, **≥5 referencias**. Priorizar métricas y resultados por sobre la teoría básica vista en clase.
- Punto 7 de las pautas: justificar el *por qué* de cada decisión, respaldar las conclusiones con métricas y mostrar una aplicación real.
- Convenciones:
  - en español;
  - todo en `docs/paper/`, archivo principal `paper.tex` (el template `IEEE-conference-template-062824.tex` queda intacto como referencia);
  - figuras en `docs/paper/figs/`, generadas con código versionado a partir de `outputs/`, los datos y los checkpoints;
  - **ninguna cifra inventada**: todo sale de `README.md`, del notebook o de `outputs/`;
  - compilar con `latexmk -pdf` dentro de `docs/paper/`.
- Toolchain local: `pdflatex`, `latexmk`, `bibtex`, babel spanish y booktabs están instalados. **No** están `IEEEtran.bst` ni `siunitx`.

## Convenciones
- Código reutilizable en `src/flood/`; el notebook `notebooks/tp_inundaciones.ipynb` orquesta todo.
- Seguir el estilo de los notebooks de clase (notebooks de clase de VpC2, Clase 5 — segmentación semántica): PyTorch/torchvision, textos en español.
- venv: `.venv` (Python 3.12, igual que Colab). Deps fijadas en `pyproject.toml` + `uv.lock` (`uv sync`); `requirements.txt` espejado para Colab/pip.
- Datos en `data/raw/<dataset>/` (no versionados); bajar con `scripts/download_data.py`.
- Entornos: Colab (T4) para entrenar sin GPU propia; workstation con RTX 5080 (donde se entrenó); Mac con Apple Silicon (MPS) para EDA y smoke tests.
