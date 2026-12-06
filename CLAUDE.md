# TP Final VpC2 — contexto para Claude

Entrega: 7 dic 2026 (paper IEEE 4–6 págs 30%, repo 20%, presentación + video demo ≤2 min 50%).

## Alcance acordado con el docente (no ampliar sin preguntar)
- Núcleo: **U-Net vs DeepLabV3** pre-entrenados, mIoU por clase + latencia, sobre FloodNet.
- Generalización: AIFloodSense + Flood Area + Flood Semantic, proyectando clases a esquema común (`src/flood/classes.py`).
- YOLO-seg / SAM: **descartados** (decisión del equipo, 6 dic 2026) → sólo como trabajo futuro en el paper. **Sin ByteTrack**: la demo es inferencia en video con overlay.
- Métricas de área = proporción de píxeles (estimación preliminar, sin GSD). Siempre aclararlo.

## Convenciones
- Código reutilizable en `src/flood/`; el notebook `notebooks/tp_inundaciones.ipynb` orquesta todo.
- Seguir el estilo de los notebooks de clase (notebooks de clase de VpC2, Clase 5 — segmentación semántica): PyTorch/torchvision, textos en español.
- venv: `.venv` (Python 3.12, igual que Colab). Deps fijadas en `pyproject.toml` + `uv.lock` (`uv sync`); `requirements.txt` espejado para Colab/pip.
- Datos en `data/raw/<dataset>/` (no versionados); bajar con `scripts/download_data.py`.
- Entrenamiento completo pensado para Colab (T4); local (Apple M5, MPS) para EDA y smoke tests.
