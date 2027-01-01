"""Vector typesetting for the Fiber-JEPA technical report. Distances are PDF points."""

from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

W, H = 612, 842
L, R = 52, W - 52
SPAN = R - L
INK = "#14283E"
BODY = "#253D4D"
MUTED = "#455F72"
TEAL = "#006F69"
TINT = "#EAF5F2"
ORANGE = "#AF451D"
COOL = "#EFF3F6"
LIGHT = "#CFDBDF"
WHITE = "#FFFFFF"
BLUE = "#245587"
GOLD = "#EDB77D"
FADE = "#9EDBD2"

URL = "https://github.com/tomdif/FiberJepa"
TREE = URL + "/blob/main/"
MM = TREE + "benchmarks/multimodal/"


def fonts():
    folder = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for kind, family in (
        ("Sans", "DejaVuSans"),
        ("Text", "DejaVuSerif"),
        ("Code", "DejaVuSansMono"),
    ):
        italic = "Italic" if kind == "Text" else "Oblique"
        for key, suffix in (
            ("", ""),
            ("B", "-Bold"),
            ("I", "-" + italic),
            ("BI", "-Bold" + italic),
        ):
            pdfmetrics.registerFont(TTFont(kind + key, folder / f"{family}{suffix}.ttf"))
        pdfmetrics.registerFontFamily(
            kind, normal=kind, bold=kind + "B", italic=kind + "I", boldItalic=kind + "BI"
        )


def link(text, url, color=TEAL):
    return f'<link href="{escape(url)}" color="{color}">{escape(text)}</link>'


def fixed(name):
    return f'<font face="Code" size="9.3">{escape(name)}</font>'


class Book:
    def __init__(self, file, title="Fiber-JEPA"):
        fonts()
        file.parent.mkdir(exist_ok=True, parents=True)
        self.c = canvas.Canvas(
            str(file), pagesize=(W, H), invariant=1, pageCompression=1, lang="en-US"
        )
        self.c.setTitle(title)
        self.c.setAuthor("Thomas DiFiore")
        self.c.setCreator("Fiber-JEPA research project")
        self.c.setSubject("Ordered action paths and multimodal predictive learning")
        self.c.setKeywords("Fiber-JEPA, predictive learning, robotics, multimodal models")
        self.n = 0
        self.targets = set()
        self.used = set()
        self.label = ""

    def rect(self, x, y, w, h, fill, *, stroke=None, line=0.7, radius=0):
        c = self.c
        c.setLineWidth(line)
        if fill:
            c.setFillColor(HexColor(fill))
        if stroke:
            c.setStrokeColor(HexColor(stroke))
        c.roundRect(x, H - y - h, w, h, radius, fill=int(bool(fill)), stroke=int(bool(stroke)))

    def line(self, x, y, u, v, color=LIGHT, width=0.7, dash=()):
        c = self.c
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.setLineCap(1)
        c.setDash(list(dash))
        c.line(x, H - y, u, H - v)
        c.setDash([])

    def trace(self, points, color=INK, width=1.35, dash=()):
        c = self.c
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.setLineCap(1)
        c.setLineJoin(1)
        c.setDash(list(dash))
        p = c.beginPath()
        p.moveTo(points[0][0], H - points[0][1])
        for i, j in points[1:]:
            p.lineTo(i, H - j)
        c.drawPath(p)
        c.setDash([])

    def dot(self, x, y, r, fill, stroke=None, width=1):
        c = self.c
        c.setFillColor(HexColor(fill))
        if stroke:
            c.setStrokeColor(HexColor(stroke))
        c.setLineWidth(width)
        c.circle(x, H - y, r, fill=1, stroke=int(bool(stroke)))

    def arrow(self, x, y, u, v, color=TEAL, width=1.3, size=5):
        self.line(x, y, u, v, color, width)
        a = math.atan2(v - y, u - x)
        for angle in (a - 0.55, a + 0.55):
            self.line(u, v, u - size * math.cos(angle), v - size * math.sin(angle), color, width)

    def text(self, x, y, s, sz=10, font="Sans", color=INK, align="left", maxw=None, to=None):
        s = str(s)
        w = pdfmetrics.stringWidth(s, font, sz)
        left = x - w * (1 if align == "right" else 0.5 if align == "center" else 0)
        if (maxw and w > maxw + 0.05) or left < 0 or left + w > W + 0.05 or not 0 < y < H:
            raise ValueError((self.n, s, round(w, 2), maxw, x, y))
        self.c.setFont(font, sz)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(left, H - y, s)
        if to:
            bbox = (left, H - y - 2, left + w, H - y + sz)
            if to.startswith("#"):
                self.used.add(to[1:])
                self.c.linkRect("", to[1:], bbox, thickness=0)
            else:
                self.c.linkURL(to, bbox, relative=0, thickness=0)
        return w

    def para(self, y, s, x=L, w=SPAN, sz=10.1, lead=14.45, font="Sans", color=BODY, limit=778):
        st = ParagraphStyle(
            "p",
            fontName=font,
            fontSize=sz,
            leading=lead,
            textColor=HexColor(color),
            spaceBefore=0,
            spaceAfter=0,
            splitLongWords=0,
            allowWidows=1,
            allowOrphans=1,
        )
        label = Paragraph(s, st)
        _, h = label.wrap(w, H)
        if y + h > limit + 0.1 or label.minWidth() > w + 0.1:
            raise ValueError((self.n, s[:80], y, h, y + h, limit, w, label.minWidth()))
        label.drawOn(self.c, x, H - y - h)
        return y + h

    def heading(self, y, title, x=L, color=INK, sz=14, maxw=SPAN):
        self.text(x, y + sz, title, sz, "SansB", color, maxw=maxw)
        return y + sz + 7

    def small(self, y, s, x=L, w=SPAN, limit=778):
        return self.para(y, s, x, w, 8.6, 12.5, color=MUTED, limit=limit)

    def tag(self, x, y, s, color=TEAL, maxw=SPAN):
        self.text(x, y, s.upper(), 8.6, "SansB", color, maxw=maxw)

    def table(
        self,
        y,
        widths,
        labels,
        rows,
        *,
        x=L,
        highlight=(),
        left=(0,),
        size=9.35,
        row_height=23,
        head=8.4,
    ):
        total = sum(widths)
        assert total + x <= R + 0.02 and len(widths) == len(labels)
        bottom = y + (len(rows) + 1) * row_height
        if bottom > 778:
            raise ValueError((self.n, labels, bottom))
        for i, entry in enumerate((labels, *rows)):
            shade = i - 1 in highlight
            if i == 0 or shade:
                self.rect(x, y, total, row_height, INK if not i else TINT)
            else:
                self.line(x, y, x + total, y, LIGHT, 0.4)
            pos = x
            for j, (width, value) in enumerate(zip(widths, entry, strict=True)):
                align = j in left
                color = WHITE if not i else TEAL if shade else INK if j == 0 else BODY
                font = "SansB" if not i or (shade and j == 0) else "Sans"
                fs = head if not i else size
                self.text(
                    pos + 6 if align else pos + width - 6,
                    y + row_height * 0.5 + fs * 0.34,
                    value,
                    fs,
                    font,
                    color,
                    "left" if align else "right",
                    width - 11.4,
                )
                pos += width
            y += row_height
        self.line(x, y, x + total, y, MUTED, 0.75)
        return y

    def band(self, y, head, s, *, height=65):
        self.rect(L, y, SPAN, height, TINT)
        self.rect(L, y, 3, height, TEAL)
        self.tag(L + 14, y + 17, head)
        self.para(y + 24, s, L + 14, SPAN - 28, 9.5, 13.45, limit=y + height - 6)
        return y + height

    def mark(self, x, y, scale=1, dark=False):
        color = FADE if dark else TEAL
        for sign in (-1, 0, 1):
            pts = [
                (x + 27 * scale * i / 20, y + scale * sign * 6.5 * math.sin(math.pi * i / 20))
                for i in range(21)
            ]
            self.trace(pts, color if sign else (WHITE if dark else INK), 1.2 * scale)
        for u in (x, x + 27 * scale):
            self.dot(u, y, 1.7 * scale, WHITE if dark else INK)

    def start(self, key, chapter, title, lead=None):
        self.n += 1
        self.label = key
        assert key not in self.targets
        self.targets.add(key)
        self.c.bookmarkPage(key)
        self.c.addOutlineEntry(title, key)
        if chapter is None:
            return
        self.mark(L + 1, 34)
        self.text(L + 40, 37.2, "FIBER-JEPA", 9.4, "SansB")
        self.text(R, 37.2, chapter.upper(), 8.8, "SansB", MUTED, "right")
        self.line(L, 52, R, 52)
        self.text(L, 92, title, 23.2, "TextB", INK, maxw=SPAN)
        if lead:
            return self.para(106, lead, font="Text", sz=11.4, lead=16.25, color=BODY, limit=157)
        return 107

    def finish(self, links=()):
        if links:
            x = L
            x += self.text(x, 783, "EVIDENCE", 8.15, "SansB", MUTED) + 13
            for label, path in links:
                url = path if path.startswith(("https:", "#")) else MM + path
                x += self.text(x, 783, label, 8.3, "SansB", TEAL, to=url) + 14
            if x - 14 > R:
                raise ValueError(("links", self.n, x))
        self.line(L, 794, R, 794)
        self.text(L, 813, "Thomas DiFiore", 8.35, "SansB", INK)
        self.text(L + 84, 813, "Technical report   /   December 2026", 8.35, "Sans", MUTED)
        self.text(R, 813, f"{self.n:02d}", 9.5, "CodeB", INK, "right")
        self.c.showPage()

    def save(self):
        if self.used - self.targets:
            raise ValueError(self.used - self.targets)
        self.c.save()
