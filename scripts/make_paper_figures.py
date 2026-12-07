"""Genera las figuras del paper en docs/paper/figs/.

Uso:  uv run python scripts/make_paper_figures.py

No entrena ni reevalúa nada. Fuentes de cada figura:
  - curvas.pdf          outputs/history_{unet,deeplabv3}.csv
  - iou_por_clase.pdf   outputs/results_floodnet_test.csv (IoU de FloodNet test, celda 25 del notebook)
  - cualitativos.pdf    inferencia sobre unas pocas imágenes con models/{unet,deeplabv3}_best.pth
  - demo_frame.jpg      un frame de la demo con U-Net sobre el video de Pexels: outputs/demo_unet_pexels_*.mp4
                        (versión vieja, sólo U-Net) o el panel izquierdo de outputs/demo_unet_vs_deeplabv3_pexels_*.mp4
                        (pantalla dividida actual). Si no hay ninguno, se deja el demo_frame.jpg existente.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import albumentations as A
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flood import classes as C  # noqa: E402
from flood import data as D  # noqa: E402
from flood import models as MD  # noqa: E402

OUTPUTS = ROOT / "outputs"
MODELS_DIR = ROOT / "models"
FIGS_DIR = ROOT / "docs" / "paper" / "figs"
FN_TEST_DIR = ROOT / "data" / "processed" / "floodnet_1024" / "test"
AIFS_DIR = ROOT / "data" / "raw" / "aifloodsense"
# (video, cantidad de paneles lado a lado); se usa el primero que exista. El panel 0 es siempre U-Net.
DEMO_VIDEOS = (
    (OUTPUTS / "demo_unet_pexels_32927349_zoom1.5.mp4", 1),
    (OUTPUTS / "demo_unet_vs_deeplabv3_pexels_32927349_zoom1.5.mp4", 2),
)

SEED = 42
EVAL_HW = (384, 512)            # igual que eval_tf del notebook
COL_W, PAGE_W = 3.45, 7.1       # ancho de una columna / de la página IEEE, en pulgadas
DEMO_FRAME = 300                # de 583 frames
DEMO_WIDTH_PX = 1100

MODEL_STYLE = {"unet": ("U-Net", "#0072B2"), "deeplabv3": ("DeepLabV3", "#D55E00")}
AIFS_PALETTE = np.array([[0, 0, 0], [61, 230, 250], [255, 0, 0]], dtype=np.uint8)  # bg / flood / building
IGNORE_GRAY = np.array([190, 190, 190], dtype=np.uint8)                              # cielo (ignorado)

plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,   # fuentes TrueType incrustadas (lo exige IEEE)
})


def comma_decimals(axis) -> None:
    """Decimales con coma, como en el texto del paper."""
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


# ------------------------------------------------------------------ curvas de entrenamiento
def fig_curvas() -> None:
    fig, (ax_loss, ax_miou) = plt.subplots(1, 2, figsize=(COL_W, 1.9))
    for key, (label, color) in MODEL_STYLE.items():
        h = pd.read_csv(OUTPUTS / f"history_{key}.csv")
        ax_loss.plot(h.epoch, h.train_loss, "--", color=color, lw=1, label=f"{label} train")
        ax_loss.plot(h.epoch, h.val_loss, "-", color=color, lw=1, label=f"{label} val")
        ax_miou.plot(h.epoch, h.val_mIoU, color=color, lw=1.2, label=label)
        best = h.val_mIoU.idxmax()
        ax_miou.plot(h.epoch[best], h.val_mIoU[best], "o", color=color, ms=3)
    ax_loss.set(xlabel="Época", ylabel="Pérdida (CE ponderada)")
    ax_miou.set(xlabel="Época", ylabel="mIoU de validación")
    for ax in (ax_loss, ax_miou):
        comma_decimals(ax.yaxis)
    ax_loss.legend(frameon=False)
    ax_miou.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGS_DIR / "curvas.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ IoU por clase
def fig_iou_por_clase() -> None:
    iou = pd.read_csv(OUTPUTS / "results_floodnet_test.csv", index_col="clase")
    x = np.arange(len(iou))
    w = 0.38
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    for offset, (key, (label, color)) in zip((-w / 2, w / 2), MODEL_STYLE.items()):
        ax.bar(x + offset, iou[key], w, color=color, label=label)
    ax.set_xticks(x, iou.index, rotation=40, ha="right")
    ax.get_xticklabels()[-1].set_fontweight("bold")   # mIoU
    ax.set(ylabel="IoU", ylim=(0, 1))
    comma_decimals(ax.yaxis)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGS_DIR / "iou_por_clase.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ ejemplos cualitativos
EVAL_TF = A.Compose([A.Resize(*EVAL_HW), A.Normalize(), ToTensorV2()])


def load_model(key: str, device: torch.device) -> torch.nn.Module:
    build = {"unet": MD.build_unet, "deeplabv3": MD.build_deeplabv3}[key]
    model = build(C.NUM_CLASSES, weights=None)   # los pesos salen del checkpoint, no hay que bajar ImageNet
    model.load_state_dict(torch.load(MODELS_DIR / f"{key}_best.pth", map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def predict(model: torch.nn.Module, img_rgb: np.ndarray, device: torch.device) -> np.ndarray:
    x = EVAL_TF(image=img_rgb)["image"][None].to(device)
    return model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)


def pick_examples(pairs, decoder, keep, n: int, rng: random.Random):
    """Sortea n pares cuyo GT cumple `keep(mask)`. El sorteo usa una semilla fija."""
    candidates = [(ip, mp) for ip, mp in pairs if keep(decoder(D.read_mask(mp)))]
    print(f"  {len(candidates)}/{len(pairs)} candidatos")
    return rng.sample(candidates, n)


def has_flooded_infrastructure(mask: np.ndarray) -> bool:
    """>= 2 % de píxeles en building-flooded o road-flooded."""
    return np.isin(mask, (1, 3)).mean() >= 0.02


def has_flood_and_buildings(mask: np.ndarray) -> bool:
    """AIFloodSense: >= 15 % de inundación y >= 3 % de edificios."""
    return (mask == 1).mean() >= 0.15 and (mask == 2).mean() >= 0.03


def render(mask: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Colorea una máscara; los índices fuera de la paleta (IGNORE_INDEX) quedan en gris."""
    out = np.tile(IGNORE_GRAY, (*mask.shape, 1))
    valid = mask < len(palette)
    out[valid] = palette[mask[valid]]
    return out


def fig_cualitativos() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {key: load_model(key, device) for key in MODEL_STYLE}
    rng = random.Random(SEED)

    print("FloodNet test:")
    fn_pairs = D.cached_pairs(FN_TEST_DIR)
    fn_examples = pick_examples(fn_pairs, D.DECODERS["floodnet"], has_flooded_infrastructure, 2, rng)
    print("AIFloodSense:")
    ai_pairs = D.aifloodsense_pairs(AIFS_DIR)
    ai_examples = pick_examples(ai_pairs, D.DECODERS["aifloodsense"], has_flood_and_buildings, 1, rng)

    rows = [(p, "floodnet", C.FLOODNET_PALETTE, lambda m: m) for p in fn_examples]
    rows += [(p, "aifloodsense", AIFS_PALETTE, lambda m: C.FLOODNET_TO_AIFS[m]) for p in ai_examples]

    fig, axs = plt.subplots(len(rows), 4, figsize=(PAGE_W, 1.27 * len(rows) + 0.5))
    for r, ((img_path, mask_path), ds, palette, project) in enumerate(rows):
        print(f"  fila {r}: {ds}/{img_path.name}")
        img = D.read_image(img_path)
        gt = D.DECODERS[ds](D.read_mask(mask_path))
        gt = cv2.resize(gt, EVAL_HW[::-1], interpolation=cv2.INTER_NEAREST)
        panels = [cv2.resize(img, EVAL_HW[::-1], interpolation=cv2.INTER_AREA), render(gt, palette)]
        panels += [render(project(predict(m, img, device)), palette) for m in models.values()]
        for c, panel in enumerate(panels):
            axs[r, c].imshow(panel)
            axs[r, c].set(xticks=[], yticks=[])
            axs[r, c].grid(False)
            for side in axs[r, c].spines.values():
                side.set_visible(False)
    for c, title in enumerate(("Imagen", "Ground truth", "U-Net", "DeepLabV3")):
        axs[0, c].set_title(title)
    for r, label in enumerate(("FloodNet\ntest",) * len(fn_examples) + ("AIFlood-\nSense",) * len(ai_examples)):
        axs[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", labelpad=6)

    handles = [Patch(color=C.FLOODNET_PALETTE[i] / 255, label=name) for i, name in enumerate(C.FLOODNET_CLASSES)]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, handlelength=1.2)
    fig.subplots_adjust(left=0.1, right=0.995, top=0.95, bottom=0.11, wspace=0.03, hspace=0.04)
    fig.savefig(FIGS_DIR / "cualitativos.pdf", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ frame de la demo
def fig_demo_frame() -> None:
    found = [(path, n) for path, n in DEMO_VIDEOS if path.exists()]
    if not found:
        print(f"  sin video de demo en {OUTPUTS} (correr la sección 10 del notebook); se deja demo_frame.jpg como está")
        return
    video, n_panels = found[0]
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, DEMO_FRAME)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"No se pudo leer el frame {DEMO_FRAME} de {video}")
    frame = frame[:, : frame.shape[1] // n_panels]   # panel de U-Net
    print(f"  {video.name} (panel U-Net)")
    if n_panels > 1:
        # La figura del paper salió del video viejo (corrida en CUDA). Otra corrida/hardware puede dar indicadores
        # algo distintos en el mismo cuadro → revisar el caption de fig:demo en docs/paper/paper.tex.
        print("  OJO: revisar que los indicadores del caption de fig:demo (paper.tex) coincidan con este cuadro")
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (DEMO_WIDTH_PX, round(h * DEMO_WIDTH_PX / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(FIGS_DIR / "demo_frame.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    for name, make in (("curvas", fig_curvas), ("iou_por_clase", fig_iou_por_clase),
                       ("cualitativos", fig_cualitativos), ("demo_frame", fig_demo_frame)):
        print(f"[{name}]")
        make()
    print("Figuras en", FIGS_DIR)


if __name__ == "__main__":
    main()
