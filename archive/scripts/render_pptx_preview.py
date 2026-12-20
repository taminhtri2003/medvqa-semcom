"""Approximate slide renderer for visual QA when LibreOffice is unavailable.

Draws every shape of a .pptx (fills, pictures, wrapped text) with matplotlib. Text is wrapped with DejaVu Sans
metrics, which are WIDER than Calibri, so text that fits here fits in PowerPoint (conservative overflow check).
Reports text boxes whose wrapped height exceeds the box.
  python scripts/render_pptx_preview.py reports/presentation.pptx
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageFont  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.util import Emu  # noqa: E402

FONT = {False: "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", True: "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"}


def wrap(text: str, pt: float, bold: bool, width_in: float) -> list[str]:
    f = ImageFont.truetype(FONT[bold], int(round(pt * 10)))  # 10 px per pt -> 720 px per inch
    maxw = width_in * 720
    lines = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split(" "):
            t = (cur + " " + w).strip()
            if f.getlength(t) <= maxw or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def main(path: str) -> None:
    prs = Presentation(path)
    W, H = Emu(prs.slide_width).inches, Emu(prs.slide_height).inches
    out = Path(path).with_suffix("")
    problems = []
    for si, slide in enumerate(prs.slides, 1):
        fig = plt.figure(figsize=(W, H), dpi=110)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        bg = slide.background.fill
        try:
            ax.add_patch(mp.Rectangle((0, 0), W, H, color="#" + str(bg.fore_color.rgb)))
        except Exception:
            pass
        for sh in slide.shapes:
            x, y = Emu(sh.left).inches, Emu(sh.top).inches
            w, h = Emu(sh.width).inches, Emu(sh.height).inches
            if sh.shape_type == 13:  # picture
                im = Image.open(io.BytesIO(sh.image.blob)).convert("RGB")
                ax.imshow(im, extent=(x, x + w, y + h, y), aspect="auto", zorder=2)
                continue
            try:
                if sh.fill.type == 1:
                    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                                   color="#" + str(sh.fill.fore_color.rgb), zorder=1))
            except Exception:
                pass
            if not sh.has_text_frame or not sh.text_frame.text.strip():
                continue
            tf = sh.text_frame
            ml = Emu(tf.margin_left).inches if tf.margin_left is not None else 0.1
            mr = Emu(tf.margin_right).inches if tf.margin_right is not None else 0.1
            mt = Emu(tf.margin_top).inches if tf.margin_top is not None else 0.05
            cy = y + mt
            for p in tf.paragraphs:
                txt = "".join(r.text for r in p.runs)
                if not p.runs:
                    cy += 0.12
                    continue
                r0 = p.runs[0]
                pt = r0.font.size.pt if r0.font.size else 18
                bold = bool(r0.font.bold)
                try:
                    col = "#" + str(r0.font.color.rgb)
                except Exception:
                    col = "#000000"
                indent = 0.22 if p.level or (p._pPr is not None and p._pPr.find(
                    "{http://schemas.openxmlformats.org/drawingml/2006/main}buChar") is not None) else 0
                for ln in wrap(txt, pt, bold, w - ml - mr - indent):
                    ax.text(x + ml + indent, cy, ln, fontsize=pt * 0.98, fontweight="bold" if bold else "normal",
                            color=col, va="top", family="DejaVu Sans", zorder=3)
                    cy += pt * 1.2 / 72
                sa = p.space_after.pt / 72 if p.space_after is not None else 0
                cy += sa
            if cy > y + h + 0.02:
                problems.append(f"slide {si}: text overflows '{sh.name}' by {cy - (y + h):.2f} in: {tf.text[:50]!r}")
            if x < 0 or y < 0 or x + w > W + 1e-3 or y + h > H + 1e-3:
                problems.append(f"slide {si}: shape '{sh.name}' outside slide")
        fig.savefig(f"{out}-preview-{si}.png")
        plt.close(fig)
    print("\n".join(problems) if problems else "no overflow detected (DejaVu metrics)")


if __name__ == "__main__":
    main(sys.argv[1])
