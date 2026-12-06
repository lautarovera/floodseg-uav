"""Listado de pares imagen/máscara y Dataset de PyTorch para cada fuente."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from torch.utils.data import Dataset

from . import classes as C

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def _pairs_by_stem(img_dir: Path, mask_dir: Path, mask_suffix: str = "") -> list[tuple[Path, Path]]:
    masks = {p.stem.removesuffix(mask_suffix): p for p in mask_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    pairs = [(p, masks[p.stem]) for p in sorted(img_dir.iterdir())
             if p.suffix.lower() in IMG_EXTS and p.stem in masks]
    return pairs


# ---------------------------------------------------------------- FloodNet
def floodnet_pairs(root: Path, split: str) -> list[tuple[Path, Path]]:
    """split ∈ {train, val, test}. Estructura esperada (FloodNet-Supervised_v1.0):
    <root>/**/<split>/<split>-org-img/*.jpg  y  <split>-label-img/*_lab.png
    """
    split_dirs = [d for d in root.rglob(split) if d.is_dir() and (d / f"{split}-org-img").exists()]
    if not split_dirs:
        raise FileNotFoundError(f"No encontré {split}/{split}-org-img dentro de {root}")
    d = split_dirs[0]
    return _pairs_by_stem(d / f"{split}-org-img", d / f"{split}-label-img", mask_suffix="_lab")


# ---------------------------------------------------------------- Test de generalización
def _pairs_all_splits(root: Path, splits, mask_dir: str) -> list[tuple[Path, Path]]:
    """Pares de varios splits. Estos datasets no se usan para entrenar, así que todos sirven de test."""
    pairs = []
    for split in splits:
        d = next(p for p in root.rglob(split) if (p / "images").exists())
        pairs += _pairs_by_stem(d / "images", d / mask_dir)
    return pairs


def aifloodsense_pairs(root: Path, splits=("train", "test")) -> list[tuple[Path, Path]]:
    return _pairs_all_splits(root, splits, "masks")


def flood_area_pairs(root: Path) -> list[tuple[Path, Path]]:
    return _pairs_by_stem(root / "Image", root / "Mask")


def flood_semantic_pairs(root: Path, splits=("train", "val")) -> list[tuple[Path, Path]]:
    return _pairs_all_splits(root, splits, "labels")


DECODERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "floodnet": lambda m: m.astype(np.uint8),
    "aifloodsense": C.decode_aifloodsense,
    "flood_area_segmentation": C.decode_flood_area,
    "flood_semantic_segmentation": C.decode_flood_semantic,
}


# ---------------------------------------------------------------- I/O
def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: Path) -> np.ndarray:
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def drop_misaligned(pairs) -> list[tuple[Path, Path]]:
    """Descarta pares cuya imagen y máscara tienen distinto tamaño: no se pueden comparar
    píxel a píxel (en Flood Area hay máscaras intercambiadas entre imágenes)."""
    return [(ip, mp) for ip, mp in pairs if read_image(ip).shape[:2] == read_mask(mp).shape[:2]]


class SegDataset(Dataset):
    """Dataset genérico: lee par, decodifica la máscara al índice de clase y aplica
    transform de albumentations (que debe incluir Normalize + ToTensorV2)."""

    def __init__(self, pairs, decoder: Callable = DECODERS["floodnet"], transform=None):
        self.pairs = list(pairs)
        self.decoder = decoder
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.pairs[idx]
        img = read_image(img_path)
        mask = self.decoder(read_mask(mask_path))
        if self.transform is not None:
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"].long()
        return img, mask


# ---------------------------------------------------------------- Pre-procesamiento
def cache_ready(out_dir: Path) -> bool:
    """True si `resize_pairs_to_cache` terminó para este split (marker `.complete`)."""
    return (out_dir / ".complete").exists()


def cached_pairs(out_dir: Path) -> list[tuple[Path, Path]]:
    """Pares del cache redimensionado (no necesita el FloodNet crudo)."""
    return _pairs_by_stem(out_dir / "img", out_dir / "mask")


def resize_pairs_to_cache(pairs, out_dir: Path, size_wh: tuple[int, int]) -> list[tuple[Path, Path]]:
    """FloodNet viene en 4000x3000: leer y redimensionar en cada epoch es muy lento.
    Guardamos una copia redimensionada (máscara con INTER_NEAREST) una sola vez.
    Al terminar escribe `.complete`, así se sabe que el cache sirve sin el crudo."""
    from tqdm.auto import tqdm

    (out_dir / "img").mkdir(parents=True, exist_ok=True)
    (out_dir / "mask").mkdir(parents=True, exist_ok=True)
    new_pairs = []
    for ip, mp in tqdm(pairs, desc=f"resize→{size_wh}"):
        oi, om = out_dir / "img" / f"{ip.stem}.jpg", out_dir / "mask" / f"{ip.stem}.png"
        if not (oi.exists() and om.exists()):
            img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            cv2.imwrite(str(oi), cv2.resize(img, size_wh, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(str(om), cv2.resize(m, size_wh, interpolation=cv2.INTER_NEAREST))
        new_pairs.append((oi, om))
    (out_dir / ".complete").touch()
    return new_pairs
