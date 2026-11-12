"""Métricas de impacto (más allá de mIoU) a partir de una máscara predicha FloodNet.

IMPORTANTE (feedback del docente): sin la escala real de la imagen (GSD, m/píxel,
que depende de la altura de vuelo) estos números son **proporciones de píxeles**,
es decir una estimación preliminar. Si se conoce el GSD, se puede pasar `gsd_m` para
obtener m², pero sigue siendo aproximado (perspectiva, oblicuidad, etc.).
"""

from __future__ import annotations

import cv2
import numpy as np

# índices FloodNet
B_FLOOD, B_OK, R_FLOOD, R_OK, WATER = 1, 2, 3, 4, 5


def impact_summary(mask: np.ndarray, gsd_m: float | None = None, min_building_px: int = 50) -> dict:
    total = mask.size
    px = {k: int((mask == v).sum()) for k, v in
          {"b_flood": B_FLOOD, "b_ok": B_OK, "r_flood": R_FLOOD, "r_ok": R_OK, "water": WATER}.items()}

    roads = px["r_flood"] + px["r_ok"]
    buildings_px = px["b_flood"] + px["b_ok"]

    # Edificios como componentes conexas (aprox. 1 componente ≈ 1 edificio).
    def n_components(cls: int) -> int:
        n, _, stats, _ = cv2.connectedComponentsWithStats((mask == cls).astype(np.uint8), connectivity=8)
        return int((stats[1:, cv2.CC_STAT_AREA] >= min_building_px).sum())

    n_b_flood, n_b_ok = n_components(B_FLOOD), n_components(B_OK)

    out = {
        "pct_area_inundada": 100 * (px["water"] + px["r_flood"]) / total,
        "pct_calles_intransitables": 100 * px["r_flood"] / roads if roads else float("nan"),
        "pct_edificios_afectados_px": 100 * px["b_flood"] / buildings_px if buildings_px else float("nan"),
        "n_edificios_inundados": n_b_flood,
        "n_edificios_no_inundados": n_b_ok,
    }
    if gsd_m is not None:
        out["m2_area_inundada_aprox"] = (px["water"] + px["r_flood"]) * gsd_m ** 2
    return out
