# -*- coding: utf-8 -*-
"""deck_kit: dựng bộ slide HTML 1280x720 theme HUST, tự chứa (không cần website hay thư mục _shared).

Dùng:
    from deck_kit import *
    d = Deck("Tên đề tài", authors=["A (mã SV)", "B (mã SV)"], course="Môn học, giảng viên X", minutes=45)
    d.cover("Tiêu đề bìa", "Phụ đề một dòng")
    d.slide("Tiêu đề là câu kết luận ngắn", tbl([...], [[...]]) + callout("info", "Nhãn", "Nội dung"), "Tên phần")
    d.end("Nhóm 1: Tên đề tài")
    d.build("out/deck.html")            # rồi: python fit_up.py out/deck.html ; python check_deck.py out/deck.html ; python render.py ...

Quy ước (rút từ nhận xét và từ lần làm thật):
  - Tiêu đề slide = câu kết luận ngắn, <= 50 ký tự (cỡ 38 px vẫn một dòng), không đặt câu hỏi.
  - Mỗi slide một ý, <= 60 chữ, bảng <= 5 dòng, chữ >= 20 px (kể cả chữ trong SVG tính theo kích thước hiển thị).
  - Hình biểu đồ vẽ ĐÚNG kích thước hiển thị (xem chart_style.py), chèn bằng img(name, w=px), không để trình duyệt thu nhỏ.
  - Số liệu và nguồn: dòng src() 20 px dưới hình hoặc bảng.
"""
import pathlib

HERE = pathlib.Path(__file__).parent
NAVY, RED, GREEN, ORANGE, GRAY = "#003366", "#ce1628", "#1f9d55", "#e08a00", "#7a8499"

# ---------------------------------------------------------------- thành phần HTML (dùng trong chuỗi nội dung slide)
def tbl(head, rows, cls=""):
    """Bảng có hàng tiêu đề navy; cls = "dense" cho bảng 4-5 dòng, "refs" cho danh mục tài liệu."""
    h = "".join(f"<th>{x}</th>" for x in head)
    r = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><tr>{h}</tr>{r}</table>'

def callout(kind, label, text):
    """kind: info (navy) | good (xanh lá) | warn (cam). Một ý kết luận hoặc cảnh báo, không quá hai dòng."""
    return f'<div class="callout {kind}"><div class="lbl">{label}</div>{text}</div>'

def src(text):
    """Dòng nguồn hoặc ghi chú, 20 px, màu xám."""
    return f'<p class="src">{text}</p>'

def code(text):
    return f'<pre class="code">{text}</pre>'

def img(name, w=1000, folder="img"):
    """Ảnh biểu đồ đặt trong out/img/. w = chiều rộng hiển thị (px) = chiều rộng đã vẽ, để chữ trong hình giữ cỡ gốc."""
    return f'<img class="chart" src="{folder}/{name}" style="width:calc({w}px*var(--ik,1))" alt="">'

def cols(a, b, ratio="1fr 1fr"):
    return f'<div style="display:grid;grid-template-columns:{ratio};gap:30px;align-items:start">{a}<div>{b}</div></div>'

# ---------------------------------------------------------------- SVG tự vẽ (sơ đồ kiến trúc, luồng)
def svg(w, h, inner):
    mk = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
                 f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in (NAVY, RED, GRAY, GREEN, ORANGE, "#000000"))
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" style="display:block;margin:0 auto;font-family:inherit">'
            f'<defs>{mk}</defs>{inner}</svg>')

def box(x, y, w, h, lines, fill="#e8f0fb", stroke=NAVY, fs=26, bold=True, color="#1b2433", sw=2.5):
    """Hộp có chữ nhiều dòng căn giữa; dòng đầu in đậm. fs >= 24 để chữ SVG >= 20 px khi hiển thị 1:1."""
    lh = fs * 1.28
    y0 = y + h / 2 - (len(lines) - 1) * lh / 2 + fs * 0.34
    t = "".join(f'<text x="{x + w / 2}" y="{y0 + i * lh:.1f}" text-anchor="middle" font-size="{fs}" fill="{color}" '
                f'font-weight="{700 if (i == 0 and bold) else 400}">{l}</text>' for i, l in enumerate(lines))
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>{t}'

def arrow(x1, y1, x2, y2, color=GRAY, w=3, dash=False):
    """Mũi tên: nét đậm cho luồng dữ liệu, nét mảnh cho điều khiển, nét đứt cho yêu cầu."""
    d = ' stroke-dasharray="8,6"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"{d} marker-end="url(#a{color[1:]})"/>'

def txt(x, y, s, fs=24, color="#1b2433", anchor="middle", bold=False, bg=True):
    """Nhãn có nền trắng mờ để đường nối chạy sau không cắt chữ."""
    wd = len(s) * fs * 0.5 + 10
    x0 = x - wd / 2 if anchor == "middle" else (x - 5 if anchor == "start" else x - wd + 5)
    r = f'<rect x="{x0:.0f}" y="{y - fs}" width="{wd:.0f}" height="{fs + 8}" fill="#fff" opacity=".88"/>' if bg else ""
    return f'{r}<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{fs}" fill="{color}" font-weight="{700 if bold else 400}">{s}</text>'

# ---------------------------------------------------------------- bộ slide
class Deck:
    def __init__(self, title, authors=(), course="", minutes=45, katex=False, lang="vi"):
        self.title, self.authors, self.course, self.minutes, self.katex, self.lang = title, list(authors), course, minutes, katex, lang
        self.items = []          # (loại, phần, html)
        self.long_titles = []

    def cover(self, heading, subtitle="", kicker="Bài tập lớn"):
        a = "; ".join(self.authors)
        self.items.append(("cover", "", f'<div class="mdeck-slide cover"><div class="kicker">{kicker}</div><h2>{heading}</h2>'
                           f'<p>{subtitle}</p><p><b>{a}</b></p><p class="src">{self.course} · __N__ slide · {self.minutes} phút</p></div>'))

    def slide(self, title, body, sect="", smax=None):
        assert "?" not in title, f"tiêu đề không đặt câu hỏi: {title}"
        if len(title) > 50:
            self.long_titles.append((len(title), title))
        ds = f' data-smax="{smax}"' if smax else ""
        self.items.append(("slide", sect, f'<div class="mdeck-slide th0"{ds}><h2>{title}</h2>{body}</div>'))

    def end(self, heading, note="Hỏi đáp."):
        a = "<br>".join(self.authors)
        self.items.append(("end", "", f'<div class="mdeck-slide endcard"><div class="kicker">Cảm ơn đã theo dõi</div><h2>{heading}</h2>'
                           f'<p>{a}</p><p class="src">{self.course}. {note}</p></div>'))

    def build(self, out="out/deck.html"):
        out = pathlib.Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        n = len(self.items)
        parts = []
        for i, (kind, sect, h) in enumerate(self.items):
            if kind == "cover":
                parts.append(h.replace("__N__", str(n)))
            elif kind in ("slide", "divider"):
                tag = f'<a class="ssect" data-go="muc-luc">{sect}</a><div class="snum">{i + 1}/{n}</div>'
                parts.append(h[: h.rindex("</div>")] + tag + "</div>")
            else:
                parts.append(h)
        deck = ('<div class="mdeck"><div class="mdeck-canvas-wrap"><div class="mdeck-viewport">' + "".join(parts) + '</div></div>'
                '<div class="mdeck-bar"><button class="mdeck-prev">◀ Trước</button><button class="mdeck-next">Sau ▶</button>'
                '<span class="mdeck-count"></span><div class="mdeck-dots"></div><button class="mdeck-fs">⛶ Toàn màn hình</button></div></div>')
        katex = ('<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">'
                 '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>'
                 '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>') if self.katex else ""
        css = "\n".join((HERE / f).read_text(encoding="utf-8") for f in ("base.css", "deck.css", "theme_hust.css"))
        js = (HERE / "deck.js").read_text(encoding="utf-8")
        page = (f'<!doctype html><html lang="{self.lang}"><head><meta charset="utf-8">'
                f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{self.title}</title>{katex}<style>{css}</style></head>'
                f'<body><div class="wrap"><h1>{self.title}</h1>{deck}</div><script>{js}</script></body></html>')
        out.write_text(page, encoding="utf-8")
        print(f"Đã sinh {out} ({n} slide)")
        for L, t in self.long_titles:
            print(f"  tiêu đề dài ({L} ký tự), rút ngắn cho vừa một dòng: {t}")
        return out
