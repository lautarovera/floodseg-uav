"""Definición de clases de FloodNet y mapeos hacia los datasets de generalización.

FloodNet (train) tiene 10 clases. Los datasets de test usan esquemas distintos,
así que para evaluar generalización proyectamos TODO (predicciones y GT) a un
esquema común reducido. Ver tabla en README.md (sección "Compatibilidad de clases").
"""

from __future__ import annotations

import numpy as np

IGNORE_INDEX = 255

# ---------------------------------------------------------------- FloodNet (10 clases)
FLOODNET_CLASSES = [
    "background",            # 0
    "building-flooded",      # 1
    "building-non-flooded",  # 2
    "road-flooded",          # 3
    "road-non-flooded",      # 4
    "water",                 # 5
    "tree",                  # 6
    "vehicle",               # 7
    "pool",                  # 8
    "grass",                 # 9
]
NUM_CLASSES = len(FLOODNET_CLASSES)

# Paleta para visualizar (RGB)
FLOODNET_PALETTE = np.array([
    [0, 0, 0],        # background
    [255, 0, 0],      # building-flooded
    [180, 120, 120],  # building-non-flooded
    [160, 150, 20],   # road-flooded
    [140, 140, 140],  # road-non-flooded
    [61, 230, 250],   # water
    [0, 82, 255],     # tree
    [255, 0, 245],    # vehicle
    [255, 235, 0],    # pool
    [4, 250, 7],      # grass
], dtype=np.uint8)

# ---------------------------------------------------------------- Esquemas comunes
# "water": agua visible / zona inundada vs resto. Lo comparten los 3 datasets de test.
WATER_CLASSES = ["no-water", "water"]
# FloodNet → water: road-flooded + water. (building-flooded NO: el techo no es agua;
# pool NO: es agua pero no inundación.)
FLOODNET_TO_WATER = np.array([0, 0, 0, 1, 0, 1, 0, 0, 0, 0], dtype=np.uint8)

# "aifs": esquema de AIFloodSense (bg / flood / building). Sky → ignore (FloodNet es
# nadiral, nunca ve cielo).
AIFS_CLASSES = ["background", "flood", "building"]
FLOODNET_TO_AIFS = np.array([0, 2, 2, 1, 0, 1, 0, 0, 0, 0], dtype=np.uint8)


def lut_map(mask: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Aplica un look-up table respetando IGNORE_INDEX."""
    out = np.full_like(mask, IGNORE_INDEX)
    valid = mask != IGNORE_INDEX
    out[valid] = lut[mask[valid]]
    return out


# ---------------------------------------------------------------- Decoders de GT de test
def decode_aifloodsense(mask: np.ndarray) -> np.ndarray:
    """Gris {0 bg, 255 flood, 170 sky, 85 building} → esquema AIFS (sky = ignore)."""
    out = np.full(mask.shape[:2], IGNORE_INDEX, dtype=np.uint8)
    out[mask == 0] = 0
    out[mask == 255] = 1
    out[mask == 85] = 2
    return out


def decode_flood_area(mask: np.ndarray) -> np.ndarray:
    """Gris con antialiasing (0..255) → binario water."""
    if mask.ndim == 3:
        mask = mask[..., 0]
    return (mask > 127).astype(np.uint8)


def decode_flood_semantic(mask: np.ndarray) -> np.ndarray:
    """RGB blanco/negro → binario water."""
    if mask.ndim == 3:
        mask = mask[..., 0]
    return (mask > 127).astype(np.uint8)


def colorize(mask: np.ndarray, palette: np.ndarray = FLOODNET_PALETTE) -> np.ndarray:
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    valid = mask < len(palette)
    out[valid] = palette[mask[valid]]
    return out
