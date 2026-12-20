"""Minimal PowerPoint figure kit.

Technical diagrams are drawn as NATIVE PowerPoint shapes with python-pptx (editable in PowerPoint), and the same .pptx
is rendered to vector PDF/PNG with matplotlib, because LibreOffice is not available on this server. The renderer
supports exactly the subset this kit writes:
  * rect / roundRect / ellipse autoshapes: solid fill (+alpha), outline (+width, dash) or no fill/line;
  * straight connectors with optional arrowheads;
  * pictures (real SLAKE images);
  * text frames: wrapped multi-run paragraphs (bold/italic/colour/size/subscript/superscript), alignment, vertical anchor.
Fonts: Arial in the .pptx; rendered with Liberation Sans, which is metric-compatible with Arial, so line breaks and
overflow in the PDF match PowerPoint closely. Overflowing text boxes are reported.

All coordinates are inches on a Canvas with origin (x0, y0) and scale s, so a figure can be drawn at 1:1 on a
figure-sized slide (for the report) or scaled into a 13.33 x 7.5 in presentation slide.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from lxml import etree  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from PIL import Image, ImageFont  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, MSO_SHAPE_TYPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Emu, Pt  # noqa: E402

matplotlib.rcParams["pdf.fonttype"] = 42
EMU = 914400
FONT = "Arial"
LIB = "/usr/share/fonts/truetype/liberation/LiberationSans-{}.ttf"
FACE = {(False, False): "Regular", (True, False): "Bold", (False, True): "Italic", (True, True): "BoldItalic"}
ASC, LINE = 0.905, 1.17  # Arial/Liberation ascent and single line height (em)
SUB = 0.68  # rendered size of sub/superscripts relative to the run size
MATH_CHARS = "∈⊙∑≈"  # not in Arial/Liberation: Cambria Math in the .pptx, DejaVu Sans in the renderer
MATH_FONT = "Cambria Math"
DEJAVU = {False: "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", True: "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"}

# ------------------------------------------------------------------------------------------------ builder


class Canvas:
    def __init__(self, slide, x0: float = 0.0, y0: float = 0.0, s: float = 1.0):
        self.slide, self.x0, self.y0, self.s = slide, x0, y0, s

    def _x(self, v):
        return Emu(int(round((self.x0 + v * self.s) * EMU)))

    def _y(self, v):
        return Emu(int(round((self.y0 + v * self.s) * EMU)))

    def _l(self, v):
        return Emu(max(1, int(round(v * self.s * EMU))))

    # ---- shapes
    def box(self, x, y, w, h, fill=None, line=None, lw=0.75, radius=0.0, alpha=None, dash=False, shape="rect",
            text=None, size=7.0, color="1E2430", bold=False, italic=False, align="ctr", anchor="ctr", margin=0.03,
            name=None, space=0.0):
        prst = {"rect": MSO_SHAPE.RECTANGLE, "round": MSO_SHAPE.ROUNDED_RECTANGLE, "ellipse": MSO_SHAPE.OVAL}[
            "round" if radius and shape == "rect" else shape]
        sh = self.slide.shapes.add_shape(prst, self._x(x), self._y(y), self._l(w), self._l(h))
        if name:
            sh.name = name
        if prst == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = min(0.5, radius / min(w, h))
        if fill is None:
            sh.fill.background()
        else:
            sh.fill.solid()
            sh.fill.fore_color.rgb = RGBColor.from_string(fill)
            if alpha is not None:
                clr = sh.fill._xPr.find(qn("a:solidFill")).find(qn("a:srgbClr"))
                etree.SubElement(clr, qn("a:alpha")).set("val", str(int(round(alpha * 100000))))
        if line is None:
            sh.line.fill.background()
        else:
            sh.line.color.rgb = RGBColor.from_string(line)
            sh.line.width = Pt(lw * self.s)
            if dash:
                ln = sh.line._get_or_add_ln()
                etree.SubElement(ln, qn("a:prstDash")).set("val", "dash")
        sh.shadow.inherit = False
        self._fill_text(sh.text_frame, text, size, color, bold, italic, align, anchor, margin, space)
        return sh

    def text(self, x, y, w, h, text, size=7.0, color="1E2430", bold=False, italic=False, align="l", anchor="t",
             margin=0.0, name=None, space=0.0):
        tb = self.slide.shapes.add_textbox(self._x(x), self._y(y), self._l(w), self._l(h))
        if name:
            tb.name = name
        self._fill_text(tb.text_frame, text, size, color, bold, italic, align, anchor, margin, space)
        return tb

    def arrow(self, x1, y1, x2, y2, color="1E2430", lw=0.9, head=True, dash=False, tail=False):
        c = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, self._x(x1), self._y(y1), self._x(x2), self._y(y2))
        c.line.color.rgb = RGBColor.from_string(color)
        c.line.width = Pt(lw * self.s)
        ln = c.line._get_or_add_ln()
        if dash:
            etree.SubElement(ln, qn("a:prstDash")).set("val", "dash")
        if tail:
            e = etree.SubElement(ln, qn("a:headEnd"))
            e.set("type", "triangle"), e.set("w", "sm"), e.set("len", "sm")
        if head:
            e = etree.SubElement(ln, qn("a:tailEnd"))
            e.set("type", "triangle"), e.set("w", "sm"), e.set("len", "sm")
        return c

    def line(self, x1, y1, x2, y2, color="1E2430", lw=0.6, dash=False):
        return self.arrow(x1, y1, x2, y2, color, lw, head=False, dash=dash)

    def pic(self, path, x, y, w, h, name=None):
        p = self.slide.shapes.add_picture(str(path), self._x(x), self._y(y), self._l(w), self._l(h))
        if name:
            p.name = name
        return p

    # ---- text
    def _fill_text(self, tf, text, size, color, bold, italic, align, anchor, margin, space):
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "ctr": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        for side in ("left", "right", "top", "bottom"):
            setattr(tf, f"margin_{side}", self._l(margin) if margin else Emu(0))
        if text is None:
            return
        paras = text if isinstance(text, list) else [text]
        for k, p in enumerate(paras):
            para = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            para.alignment = {"l": PP_ALIGN.LEFT, "ctr": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
            para.space_after = Pt(space * self.s)
            para.space_before = Pt(0)
            para.line_spacing = 1.0
            for r in parse_runs(p):
                t, o = r
                run = para.add_run()
                run.text = t
                f = run.font
                f.name = MATH_FONT if o.get("math") else FONT
                f.size = Pt(o.get("sz", size) * self.s)
                f.bold = o.get("b", bold)
                f.italic = o.get("i", italic)
                f.color.rgb = RGBColor.from_string(o.get("c", color))
                if o.get("sub") or o.get("sup"):
                    run._r.get_or_add_rPr().set("baseline", "-25000" if o.get("sub") else "30000")


def parse_runs(p) -> list[tuple[str, dict]]:
    out = []
    for t, o in _parse_runs(p):
        for part in re.split(f"([{MATH_CHARS}])", t):
            if part:
                out.append((part, {**o, "math": True} if part in MATH_CHARS else o))
    return out


def _parse_runs(p) -> list[tuple[str, dict]]:
    """A paragraph is a str with light markup, or a list of str/(str, opts).
    Markup in str: *italic*, **bold**, _{sub}, ^{sup}. opts: b, i, c (hex), sz, sub, sup."""
    if isinstance(p, tuple):
        p = [p]
    if isinstance(p, list):
        out = []
        for r in p:
            if isinstance(r, tuple):
                for t, o in _parse_runs(r[0]):
                    out.append((t, {**r[1], **o}))
            else:
                out.extend(_parse_runs(r))
        return out
    out = []
    for m in re.finditer(r"\*\*(.+?)\*\*|\*(.+?)\*|_\{(.+?)\}|\^\{(.+?)\}|([^*_^]+|[*_^])", p):
        b, i, sub, sup, plain = m.groups()
        if b is not None:
            out.append((b, {"b": True}))
        elif i is not None:
            out.append((i, {"i": True}))
        elif sub is not None:
            out.append((sub, {"sub": True}))
        elif sup is not None:
            out.append((sup, {"sup": True}))
        else:
            out.append((plain, {}))
    return out


def new_presentation(w_in: float, h_in: float):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(int(w_in * EMU)), Emu(int(h_in * EMU))
    return prs


def blank(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    return s


# ------------------------------------------------------------------------------------------------ renderer
_FONTS: dict = {}


def _path(bold, italic, math=False):
    return DEJAVU[bool(bold)] if math else LIB.format(FACE[(bool(bold), bool(italic))])


def _pil(bold, italic, math=False):
    k = (bool(bold), bool(italic), bool(math))
    if k not in _FONTS:
        _FONTS[k] = ImageFont.truetype(_path(*k), 1000)
    return _FONTS[k]


def _fp(bold, italic, size, math=False):
    return FontProperties(fname=_path(bold, italic, math), size=size)


def _width_in(t, bold, italic, size, math=False):
    return _pil(bold, italic, math).getlength(t) / 1000 * size / 72


def _hex(el):
    if el is None:
        return None, None
    c = el.find(qn("a:srgbClr"))
    if c is None:
        return None, None
    a = c.find(qn("a:alpha"))
    return "#" + c.get("val"), (int(a.get("val")) / 100000 if a is not None else 1.0)


def _line_props(spPr):
    ln = spPr.find(qn("a:ln")) if spPr is not None else None
    if ln is None or ln.find(qn("a:noFill")) is not None:
        return None
    col, _ = _hex(ln.find(qn("a:solidFill")))
    w = int(ln.get("w", "9525")) / 12700
    dash = ln.find(qn("a:prstDash")) is not None
    return {"color": col or "#000000", "lw": w, "dash": dash, "head": ln.find(qn("a:tailEnd")) is not None,
            "tail": ln.find(qn("a:headEnd")) is not None}


def _layout_text(sh, x, y, w, h, ax, problems, si, z=5):
    tf = sh.text_frame
    body = tf._txBody.find(qn("a:bodyPr"))
    ins = {k: int(body.get(k, d)) / EMU for k, d in (("lIns", 91440), ("tIns", 45720), ("rIns", 91440), ("bIns", 45720))}
    anchor = body.get("anchor", "t")
    avail = w - ins["lIns"] - ins["rIns"]
    lines, heights = [], []  # each line: (list of (text, b, i, size, color, base), align, width)
    for p in tf.paragraphs:
        algn = {"ctr": "ctr", "r": "r"}.get(p._p.pPr.get("algn") if p._p.pPr is not None else None, "l")
        sa = p.space_after.pt / 72 if p.space_after is not None else 0
        frags = []
        for r in p.runs:
            rp = r._r.find(qn("a:rPr"))
            size = r.font.size.pt if r.font.size else 18
            col, _ = _hex(rp.find(qn("a:solidFill")) if rp is not None else None)
            base = int(rp.get("baseline", "0")) if rp is not None else 0
            math = r.font.name == MATH_FONT
            for tok in re.split(r"(\s+)", r.text):
                if tok:
                    frags.append((tok, bool(r.font.bold), bool(r.font.italic), size, col or "#000000", base, math))
        if not frags:
            lines.append(([], algn, 0.0))
            heights.append(LINE * 7 / 72 + sa)
            continue
        # group fragments into words (fragments not separated by whitespace stay together)
        words, cur = [], []
        for f in frags:
            if f[0].isspace():
                if cur:
                    words.append(cur)
                    cur = []
                words.append([f])
            else:
                cur.append(f)
        if cur:
            words.append(cur)

        def wlen(word):
            return sum(_width_in(t, b, i, s * (SUB if bl else 1), m) for t, b, i, s, c, bl, m in word)
        line, lw_ = [], 0.0
        plines = []
        for word in words:
            ww = wlen(word)
            if word[0][0].isspace():
                if line:
                    line.append(word)
                    lw_ += ww
                continue
            if line and lw_ + ww > avail + 1e-6:
                while line and line[-1][0][0].isspace():
                    lw_ -= wlen(line.pop())
                plines.append((line, lw_))
                line, lw_ = [], 0.0
            if ww > avail + 1e-6:
                problems.append(f"slide {si}: word wider than box '{''.join(t[0] for t in word)}' in '{sh.name}'")
            line.append(word)
            lw_ += ww
        while line and line[-1][0][0].isspace():
            lw_ -= wlen(line.pop())
        plines.append((line, lw_))
        for k, (ln_, lw_) in enumerate(plines):
            fr = [f for wd in ln_ for f in wd]
            mx = max(f[3] for f in fr) if fr else 7
            lines.append((fr, algn, lw_))
            heights.append(LINE * mx / 72 + (sa if k == len(plines) - 1 else 0))
    total = sum(heights)
    if lines and heights:  # space after the last paragraph does not count
        pass
    inner_h = h - ins["tIns"] - ins["bIns"]
    if total > inner_h + 0.01:
        problems.append(f"slide {si}: text overflows '{sh.name}' by {total - inner_h:.3f} in: {tf.text[:40]!r}")
    if anchor == "ctr":
        cy = y + ins["tIns"] + (inner_h - total) / 2
    elif anchor == "b":
        cy = y + h - ins["bIns"] - total
    else:
        cy = y + ins["tIns"]
    for (fr, algn, lw_), hh in zip(lines, heights):
        if not fr:
            cy += hh
            continue
        mx = max(f[3] for f in fr)
        base_y = cy + ASC * mx / 72 + (LINE - 1.0) * 0 * mx / 72
        x0 = x + ins["lIns"] + {"l": 0, "ctr": (avail - lw_) / 2, "r": avail - lw_}[algn]
        cx = x0
        for t, b, i, s, col, bl, m in fr:
            ss = s * (SUB if bl else 1)
            dy = (-bl / 100000) * s / 72 * (0.9 if bl < 0 else 1.0)
            if not t.isspace():
                ax.text(cx, base_y + dy, t, fontproperties=_fp(b, i, ss, m), color=col, va="baseline", ha="left", zorder=z + 0.5)
            cx += _width_in(t, b, i, ss, m)
        cy += hh


def render(pptx_path: str | Path, stems: list[str | Path], dpi: int = 300) -> list[str]:
    prs = Presentation(str(pptx_path))
    W, H = Emu(prs.slide_width).inches, Emu(prs.slide_height).inches
    problems: list[str] = []
    for si, (slide, stem) in enumerate(zip(prs.slides, stems), 1):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        z = 1
        for sh in slide.shapes:
            z += 1
            x, y = Emu(sh.left).inches, Emu(sh.top).inches
            w, h = Emu(sh.width).inches, Emu(sh.height).inches
            if x < -1e-3 or y < -1e-3 or x + w > W + 1e-3 or y + h > H + 1e-3:
                problems.append(f"slide {si}: shape '{sh.name}' outside slide")
            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                im = Image.open(io.BytesIO(sh.image.blob))
                gray = im.mode in ("L", "I;16", "I")
                im = im.convert("L" if gray else "RGB")
                ax.imshow(im, extent=(x, x + w, y + h, y), aspect="auto", cmap="gray" if gray else None, vmin=0, vmax=255,
                          interpolation="nearest" if min(im.size) < 64 else "antialiased", zorder=z)
                continue
            if sh.shape_type == MSO_SHAPE_TYPE.LINE or sh.element.tag == qn("p:cxnSp"):
                lp = _line_props(sh.element.find(qn("p:spPr")))
                if lp:
                    bx, by, ex, ey = (Emu(v).inches for v in (sh.begin_x, sh.begin_y, sh.end_x, sh.end_y))
                    style = ("<|-|>" if lp["tail"] else "-|>") if lp["head"] else ("<|-" if lp["tail"] else "-")
                    hl = 2.2 + 1.2 * lp["lw"]
                    ax.add_patch(mp.FancyArrowPatch((bx, by), (ex, ey), arrowstyle=f"{style},head_length={hl},head_width={hl * 0.75}"
                                                    if style != "-" else "-", mutation_scale=1, color=lp["color"],
                                                    lw=lp["lw"], linestyle=(0, (4, 2.5)) if lp["dash"] else "-",
                                                    shrinkA=0, shrinkB=0, zorder=z, capstyle="butt", joinstyle="miter"))
                continue
            spPr = sh.element.find(qn("p:spPr"))
            geom = spPr.find(qn("a:prstGeom")) if spPr is not None else None
            prst = geom.get("prst") if geom is not None else "rect"
            fc, fa = _hex(spPr.find(qn("a:solidFill")) if spPr is not None else None)
            lp = _line_props(spPr)
            if sh.shape_type == MSO_SHAPE_TYPE.TEXT_BOX:
                lp = None if lp is None or lp["color"] is None else lp
            if fc or lp:
                kw = dict(facecolor=fc if fc else "none", alpha=None, edgecolor=lp["color"] if lp else "none",
                          lw=lp["lw"] if lp else 0, linestyle=(0, (4, 2.5)) if lp and lp["dash"] else "-", zorder=z)
                if fc and fa is not None and fa < 1:
                    kw["facecolor"] = matplotlib.colors.to_rgba(fc, fa)
                if prst == "roundRect":
                    adj = 0.16667
                    gd = geom.find(qn("a:avLst"))
                    if gd is not None and len(gd):
                        adj = int(gd[0].get("fmla").split()[1]) / 100000
                    rs = adj * min(w, h)
                    patch = mp.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rs}", **kw)
                elif prst == "ellipse":
                    patch = mp.Ellipse((x + w / 2, y + h / 2), w, h, **kw)
                else:
                    patch = mp.Rectangle((x, y), w, h, **kw)
                ax.add_patch(patch)
            if sh.has_text_frame and sh.text_frame.text.strip():
                _layout_text(sh, x, y, w, h, ax, problems, si, z)
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{stem}.pdf")
        fig.savefig(f"{stem}.png", dpi=dpi)
        plt.close(fig)
    return problems
