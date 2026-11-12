"""Descarga y extrae los datasets del TP en TP_Final/data/raw/.

Uso (desde TP_Final/):
    python scripts/download_data.py                 # todos
    python scripts/download_data.py --only floodnet  # uno solo
    python scripts/download_data.py --keep-zip       # no borra los .zip

Sólo usa la librería estándar. Las descargas se pueden reanudar: si se corta,
volver a correr el comando continúa desde donde quedó.

Los datasets de Kaggle son públicos y se bajan sin credenciales.
FloodNet (~12.4 GB) se baja desde el Dropbox oficial de los autores.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/{}"

DATASETS = {
    # Entrenamiento / validación / test in-domain
    "floodnet": {
        "url": (
            "https://www.dropbox.com/scl/fo/k33qdif15ns2qv2jdxvhx/"
            "ANGaa8iPRhvlrvcKXjnmNRc?rlkey=ao2493wzl1cltonowjdbrnp7f&dl=1"
        ),
        "source": "https://github.com/BinaLab/FloodNet-Supervised_v1.0",
        "license": "CDLA-Permissive-1.0",
    },
    # Test de generalización (otros países / ángulos)
    "aifloodsense": {
        "url": KAGGLE.format("cpanag/aifloodsense"),
        "source": "https://www.kaggle.com/datasets/cpanag/aifloodsense",
        "license": "CC BY-NC 4.0",
    },
    "flood_area_segmentation": {
        "url": KAGGLE.format("faizalkarim/flood-area-segmentation"),
        "source": "https://www.kaggle.com/datasets/faizalkarim/flood-area-segmentation",
        "license": "CC0",
    },
    "flood_semantic_segmentation": {
        "url": KAGGLE.format("lihuayang111265/flood-semantic-segmentation-dataset"),
        "source": "https://www.kaggle.com/datasets/lihuayang111265/flood-semantic-segmentation-dataset",
        "license": "CC BY-NC-SA 4.0",
    },
}

CHUNK = 1 << 20  # 1 MB


def download(url: str, dest: Path) -> None:
    """Descarga con reanudación (HTTP Range) y progreso por consola."""
    done = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    if done:
        req.add_header("Range", f"bytes={done}-")
    try:
        resp_cm = urllib.request.urlopen(req)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # Range fuera de rango → el archivo ya está completo
            print("  ya descargado")
            return
        raise
    with resp_cm as resp:
        if done and resp.status != 206:  # el server no soporta Range → empezar de cero
            done = 0
        total = done + int(resp.headers.get("Content-Length", 0))
        mode = "ab" if done else "wb"
        t0, last = time.time(), 0.0
        with open(dest, mode) as f:
            while chunk := resp.read(CHUNK):
                f.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last > 2:
                    speed = (done / (now - t0 + 1e-9)) / CHUNK if mode == "wb" else 0
                    pct = 100 * done / total if total else 0
                    print(f"\r  {done / CHUNK:,.0f} / {total / CHUNK:,.0f} MB ({pct:.1f}%)"
                          + (f"  {speed:.1f} MB/s" if speed else ""), end="", flush=True)
                    last = now
    print()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=DATASETS, nargs="+", help="datasets a bajar (default: todos)")
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "raw")
    ap.add_argument("--keep-zip", action="store_true", help="no borrar el .zip después de extraer")
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    for name in args.only or DATASETS:
        info = DATASETS[name]
        out_dir = args.data_dir / name
        marker = out_dir / ".complete"
        if marker.exists():
            print(f"[{name}] ya descargado en {out_dir}")
            continue

        zip_path = args.data_dir / f"{name}.zip"
        print(f"[{name}] descargando  ({info['license']})  {info['source']}")
        download(info["url"], zip_path)

        print(f"[{name}] extrayendo → {out_dir}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(out_dir)
        marker.touch()
        if not args.keep_zip:
            zip_path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
