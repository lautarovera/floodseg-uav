"""Arma el video de la defensa (≤2 min, 1920×1080, sin audio: se narra en vivo).

Uso:  uv run python scripts/make_demo_video.py

Entradas (las genera la sección 10 del notebook; no se versionan):
  - outputs/flyover_floodnet_unet_vs_deeplabv3.mp4                 vuelo simulado: U-Net | DeepLabV3 | GT
  - outputs/demo_unet_vs_deeplabv3_pexels_32934528_pan3.5.mp4      crecida real con paneo: U-Net | DeepLabV3 (10.3)
  - outputs/demo_unet_vs_deeplabv3_pexels_32927349_zoom1.5.mp4     aldea con agua alrededor: U-Net | DeepLabV3 (10.2)
  - data/video/pexels_32934528.mp4                                 video original de Pexels (sin procesar)
Salida: outputs/video_defensa.mp4 (H.264 si hay ffmpeg; si no, mp4v con OpenCV).

Las cifras de las placas salen de README.md → Resultados (no se inventa ninguna).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flood import classes as C  # noqa: E402

OUTPUTS = ROOT / "outputs"
FLYOVER = OUTPUTS / "flyover_floodnet_unet_vs_deeplabv3.mp4"
PEXELS_DEMO = OUTPUTS / "demo_unet_vs_deeplabv3_pexels_32934528_pan3.5.mp4"
PEXELS_ALDEA = OUTPUTS / "demo_unet_vs_deeplabv3_pexels_32927349_zoom1.5.mp4"
PEXELS_RAW = ROOT / "data" / "video" / "pexels_32934528.mp4"
OUT = OUTPUTS / "video_defensa.mp4"

W, H, FPS = 1920, 1080, 24
FADE = 8                                   # frames de fundido a negro en cada borde de segmento
BG = (18, 22, 30)
WHITE, GRAY, ACCENT, WARN = (255, 255, 255), (170, 178, 190), (61, 230, 250), (255, 220, 120)

# Nombres en castellano para la leyenda (mismo orden que C.FLOODNET_CLASSES / C.FLOODNET_PALETTE).
CLASS_ES = ["fondo", "edificio inundado", "edificio no inundado", "calle inundada", "calle no inundada",
            "agua", "árbol", "vehículo", "pileta", "pasto"]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    families = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    path = font_manager.findfont(font_manager.FontProperties(family=families, weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def text_center(draw: ImageDraw.ImageDraw, y: int, txt: str, f, fill) -> None:
    w = draw.textlength(txt, font=f)
    draw.text(((W - w) / 2, y), txt, font=f, fill=fill)


def card(lines: list[tuple[str, int, bool, tuple]], y0: int | None = None, gap: int = 22) -> np.ndarray:
    """Placa de texto centrada. lines = [(texto, tamaño, negrita, color)]."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    fonts = [font(s, b) for _, s, b, _ in lines]
    heights = [f.size for f in fonts]
    total = sum(heights) + gap * (len(lines) - 1)
    y = (H - total) // 2 if y0 is None else y0
    for (txt, _, _, col), f, h in zip(lines, fonts, heights):
        text_center(d, y, txt, f, col)
        y += h + gap
    return np.asarray(img)


def legend_strip(width: int = W, height: int = 110) -> np.ndarray:
    """Leyenda de colores de FloodNet en 2 filas de 5."""
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    f = font(24)
    col_w = width // 5
    for i, (name, rgb) in enumerate(zip(CLASS_ES, C.FLOODNET_PALETTE)):
        r, c = divmod(i, 5)
        x, y = c * col_w + 60, 12 + r * 48
        d.rectangle([x, y + 4, x + 30, y + 30], fill=tuple(int(v) for v in rgb), outline=(90, 90, 90))
        d.text((x + 42, y + 2), name, font=f, fill=WHITE)
    return np.asarray(img)


def header(txt: str, sub: str = "", height: int = 120) -> np.ndarray:
    img = Image.new("RGB", (W, height), BG)
    d = ImageDraw.Draw(img)
    d.text((40, 22), txt, font=font(40, True), fill=WHITE)
    if sub:
        d.text((40, 74), sub, font=font(26), fill=GRAY)
    return np.asarray(img)


def compose(clip_rgb: np.ndarray, head: np.ndarray, legend: np.ndarray) -> np.ndarray:
    """Encabezado arriba, clip centrado, leyenda abajo, sobre fondo 1920×1080."""
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:] = BG
    ch, cw = clip_rgb.shape[:2]
    if cw != W:
        clip_rgb = cv2.resize(clip_rgb, (W, round(ch * W / cw)), interpolation=cv2.INTER_AREA)
        ch = clip_rgb.shape[0]
    canvas[: head.shape[0]] = head
    free = H - head.shape[0] - legend.shape[0]
    y = head.shape[0] + (free - ch) // 2
    canvas[y : y + ch] = clip_rgb
    canvas[H - legend.shape[0] :] = legend
    return canvas


def clip_frames(path: Path, seconds: float, speed: float = 1.0, start: float = 0.0):
    """Frames RGB de `path` re-muestreados a FPS de salida (speed < 1 = cámara lenta)."""
    if not path.exists():
        raise FileNotFoundError(f"Falta {path}: correr la sección 10 del notebook (o bajar el video de Pexels).")
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pos, frame = -1, None
    for k in range(round(seconds * FPS)):
        want = min(int((start + k / FPS * speed) * src_fps), n_src - 1)
        while pos < want:
            ok, f = cap.read()
            if not ok:
                break
            pos, frame = pos + 1, f
        yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()


def still(img: np.ndarray, seconds: float):
    for _ in range(round(seconds * FPS)):
        yield img


def fade_stream(frames, n: int):
    """Fundido desde/hacia negro en los primeros/últimos FADE frames de un segmento de n frames."""
    for i, f in enumerate(frames):
        a = min(1.0, (i + 1) / FADE, (n - i) / FADE)
        yield f if a >= 1 else (f.astype(np.float32) * a).astype(np.uint8)


def segments():
    """(nombre, segundos, generador de frames 1920×1080 RGB). Tiempos pensados para la narración del pitch."""
    legend = legend_strip()

    title = card([
        ("Evaluación rápida de daños por inundación", 64, True, WHITE),
        ("con imágenes de drone", 64, True, WHITE),
        ("Segmentación semántica · U-Net vs DeepLabV3 (ResNet-50)", 36, False, ACCENT),
        ("Matías Coulougian · Lautaro Vera · Denis Zhbankov", 30, False, GRAY),
        ("Visión por Computadora II · CEIA · FIUBA", 28, False, GRAY),
    ])
    yield "titulo", 5, still(title, 5)

    def raw():
        lab = header("Video real de drone sobre una zona inundada", "Pexels · crecida sobre campos y un caserío · sin procesar")
        for f in clip_frames(PEXELS_RAW, 8):
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            f[: lab.shape[0]] = (f[: lab.shape[0]] * 0.25 + lab * 0.75).astype(np.uint8)
            yield f
    yield "drone_crudo", 8, raw()

    yield "placa_1", 3.5, still(card([
        ("1 · Vuelo simulado sobre FloodNet test", 56, True, WHITE),
        ("Imágenes que el modelo no vio en el entrenamiento", 34, False, GRAY),
        ("Comparación contra la anotación humana (ground truth)", 34, False, ACCENT),
    ]), 3.5)

    def flyover():
        head = header("U-Net  |  DeepLabV3  |  Ground truth",
                      "FloodNet test (huracán Harvey) · recorrido simulado sobre fotos fijas · velocidad 0,5×")
        for f in clip_frames(FLYOVER, 20, speed=0.5):
            yield compose(f, head, legend)
    yield "vuelo_floodnet", 20, flyover()

    yield "placa_2", 3.5, still(card([
        ("2 · Inundación real, fuera de dominio", 56, True, WHITE),
        ("Otro país y otra cámara · sin anotación: prueba cualitativa", 34, False, GRAY),
        ("Inferencia cuadro a cuadro con los dos modelos", 34, False, ACCENT),
    ]), 3.5)

    def pexels():
        head = header("U-Net  |  DeepLabV3",
                      "Video de Pexels · zoom 3,5× con paneo: casas aisladas, camino y caserío")
        for f in clip_frames(PEXELS_DEMO, 24, speed=0.8):
            yield compose(f, head, legend)
    yield "drone_real", 24, pexels()

    def aldea():
        head = header("U-Net  |  DeepLabV3",
                      "Otro video de Pexels · zoom 1,5×: camino y casas con agua alrededor")
        for f in clip_frames(PEXELS_ALDEA, 16, start=4):
            yield compose(f, head, legend)
    yield "drone_aldea", 16, aldea()

    res = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(res)
    text_center(d, 150, "Misma precisión, U-Net 2,4× más rápida", font(64, True), WHITE)
    rows = [("", "mIoU", "Tiempo por cuadro"),
            ("U-Net", "0,665", "4,5 ms"),
            ("DeepLabV3", "0,667", "10,8 ms")]
    xs = [420, 900, 1260]
    for r, row in enumerate(rows):
        y = 360 + r * 110
        for x, cell in zip(xs, row):
            f = font(54 if r else 38, bold=(r == 0 or x == xs[0]))
            d.text((x, y), cell, font=f, fill=GRAY if r == 0 else WHITE)
    d.line([(400, 440), (1600, 440)], fill=(80, 88, 100), width=2)
    text_center(d, 800, "En otros países y cámaras el rendimiento baja en los dos", font(40), ACCENT)
    yield "resultados", 12, still(np.asarray(res), 12)

    yield "cierre", 6, still(card([
        ("Un primer mapa de daño en el momento del vuelo", 56, True, WHITE),
        ("Indicadores = % de píxeles: estimación preliminar, sin escala real (GSD)", 34, False, WARN),
        ("github.com/lautarovera/floodseg-uav", 32, False, GRAY),
    ]), 6)


def open_writer():
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
               "-preset", "medium", "-movflags", "+faststart", str(OUT)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        return (lambda f: proc.stdin.write(f.tobytes())), (lambda: (proc.stdin.close(), proc.wait()))
    vw = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    return (lambda f: vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))), vw.release


def main() -> None:
    write, close = open_writer()
    t = 0.0
    for name, secs, frames in segments():
        n = round(secs * FPS)
        print(f"{int(t // 60)}:{t % 60:04.1f}  {name} ({secs:g} s)")
        for f in fade_stream(frames, n):
            write(np.ascontiguousarray(f))
        t += secs
    close()
    print(f"Total {int(t // 60)}:{t % 60:04.1f} → {OUT}")


if __name__ == "__main__":
    main()
