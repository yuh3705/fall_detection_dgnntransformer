# -*- coding: utf-8 -*-
"""Xuất deck HTML bảo vệ ra PowerPoint SỬA ĐƯỢC (không phải ảnh chụp từng slide).

    python3 xuat_pptx.py out_bv/deck.html ../../Slide_bao_ve.pptx [../../Kich_ban_bao_ve.md]

Cách làm: mở deck bằng Chrome (Playwright), đo vị trí thật của từng phần tử trên khung 1280x720 rồi dựng lại bằng
python-pptx:
  - chữ (tiêu đề, dòng dẫn, đoạn, gạch đầu dòng, callout, ô KPI) thành hộp chữ, giữ màu, đậm, cỡ chữ;
  - bảng HTML thành bảng PowerPoint thật;
  - sơ đồ draw.io H2 đến H7 KHÔNG chèn ảnh mà vẽ lại từ file docs/so-do/*.drawio thành hình khối, chữ và mũi tên
    của PowerPoint (gom thành một nhóm, bấm đúp để sửa từng khối);
  - hình SVG lộ trình (slide 6) vẽ lại thành chấm, đường, chữ của PowerPoint;
  - biểu đồ matplotlib và lưới ảnh sinh giữ dạng ảnh (dữ liệu thật, sửa thì chạy lại hinh_bao_ve.py);
  - lời nói trong kịch bản đưa vào phần ghi chú (notes) của từng slide.
Nền slide (băng navy, logo) là ảnh nền của theme HUST, đặt dưới cùng.
"""
import html as H
import os
import re
import sys
import xml.etree.ElementTree as ET

from lxml import etree
from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CHROME = "/usr/bin/google-chrome"   # Linux; macOS: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PX = 9525                      # EMU mỗi px (96 dpi): khung 1280x720 px = 13,333 x 7,5 inch
FONT = "Arial"
SLACK = 1.05                   # nới bề rộng hộp chữ: Arial của PowerPoint khác font hệ thống của Chrome


def E(v):
    return Emu(int(round(v * PX)))


def pt(px):
    return Pt(px * 0.75)


# ----------------------------------------------------------------------------------------------- đo bằng trình duyệt
JS = r"""
(i) => {
  const slide = document.querySelectorAll('.mdeck-slide')[i];
  const sr = slide.getBoundingClientRect();
  const R = r => ({x: r.left - sr.left, y: r.top - sr.top, w: r.width, h: r.height});
  const cs = e => getComputedStyle(e);
  const vis = e => { const s = cs(e); return s.display != 'none' && s.visibility != 'hidden' && parseFloat(s.opacity) > 0; };
  const items = [];
  const clear = c => !c || c == 'transparent' || /rgba\(.*,\s*0\)$/.test(c);
  const isInline = n => {
    if (n.nodeType == 3) return true;
    if (n.nodeType != 1) return false;
    const t = n.tagName;
    if (t == 'BR') return true;
    if (t == 'IMG' || t == 'svg' || t == 'TABLE') return false;
    return cs(n).display.startsWith('inline') && !n.querySelector('img,svg,table,div,p,ul,ol');
  };
  function runsOf(nodes, pre) {
    const runs = [];
    const walk = n => {
      if (n.nodeType == 3) {
        let t = n.textContent; if (!pre) t = t.replace(/\s+/g, ' ');
        if (t) { const p = n.parentElement, s = cs(p);
          if (s.textTransform == 'uppercase') t = t.toUpperCase();
          runs.push({t, c: s.color, b: parseInt(s.fontWeight) >= 600, it: s.fontStyle == 'italic', fs: parseFloat(s.fontSize),
                     va: p.closest('sub') ? 'sub' : (p.closest('sup') ? 'sup' : ''), mono: /mono|menlo|courier/i.test(s.fontFamily)}); }
        return;
      }
      if (n.nodeType != 1) return;
      if (n.tagName == 'BR') { runs.push({t: '\n'}); return; }
      if (!vis(n)) return;
      n.childNodes.forEach(walk);
    };
    nodes.forEach(walk);
    if (!pre) {   // bỏ khoảng trắng đầu, cuối
      while (runs.length && runs[0].t.trim() === '' ) runs.shift();
      while (runs.length && runs[runs.length-1].t.trim() === '') runs.pop();
      if (runs.length) { runs[0].t = runs[0].t.replace(/^\s+/, ''); runs[runs.length-1].t = runs[runs.length-1].t.replace(/\s+$/, ''); }
    }
    return runs;
  }
  function boxOf(e) {
    const s = cs(e), bg = s.backgroundColor, hasBg = !clear(bg);
    const bw = k => (s['border' + k + 'Style'] != 'none' && !clear(s['border' + k + 'Color'])) ? parseFloat(s['border' + k + 'Width']) : 0;
    const b = {L: bw('Left'), T: bw('Top'), R: bw('Right'), B: bw('Bottom')};
    if (!hasBg && !(b.L || b.T || b.R || b.B)) return null;
    return Object.assign({k: 'box', bg: hasBg ? bg : null, b,
      bc: {L: s.borderLeftColor, T: s.borderTopColor, R: s.borderRightColor, B: s.borderBottomColor},
      rad: parseFloat(s.borderTopLeftRadius) || 0}, R(e.getBoundingClientRect()));
  }
  function textItem(e, seg, whole) {
    const s = cs(e), pre = s.whiteSpace.startsWith('pre');
    const runs = runsOf(seg, pre);
    if (!runs.map(r => r.t).join('').trim()) return;
    const rg = document.createRange(); rg.setStartBefore(seg[0]); rg.setEndAfter(seg[seg.length - 1]);
    const tr = R(rg.getBoundingClientRect());
    let box = tr;
    if (whole) {   // cả phần tử chỉ chứa chữ: lấy hộp nội dung (trừ padding, viền) để giữ đúng chỗ xuống dòng
      const r = R(e.getBoundingClientRect());
      const pl = parseFloat(s.paddingLeft) + parseFloat(s.borderLeftWidth), pr = parseFloat(s.paddingRight) + parseFloat(s.borderRightWidth);
      box = {x: r.x + pl, y: tr.y, w: r.w - pl - pr, h: tr.h};
    }
    let marker = null;
    if (e.tagName == 'LI') {
      const bf = getComputedStyle(e, '::before').content;
      if (bf && bf != 'none' && bf != 'normal') marker = {t: bf.replace(/^"|"$/g, ''), c: getComputedStyle(e, '::before').color, inside: true};
      else if (s.listStyleType != 'none' && s.display == 'list-item') {
        const mk = getComputedStyle(e, '::marker');
        const ol = e.parentElement.tagName == 'OL';
        marker = {t: ol ? ([...e.parentElement.children].indexOf(e) + 1) + '.' : '•', c: mk.color, b: true};
      }
    }
    items.push(Object.assign({k: 'text', runs, al: s.textAlign, lh: parseFloat(s.lineHeight) || parseFloat(s.fontSize) * 1.25,
      fs: parseFloat(s.fontSize), pre, marker, tag: e.tagName}, box));
  }
  function tableOf(t) {
    const rows = [...t.rows].map(tr => ({h: tr.getBoundingClientRect().height, cells: [...tr.cells].map(td => {
      const s = cs(td);
      return Object.assign({runs: runsOf([...td.childNodes], false), bg: clear(s.backgroundColor) ? null : s.backgroundColor,
        al: s.textAlign, va: s.verticalAlign, fs: parseFloat(s.fontSize), lh: parseFloat(s.lineHeight) || parseFloat(s.fontSize)*1.25,
        pl: parseFloat(s.paddingLeft), pr: parseFloat(s.paddingRight), pt: parseFloat(s.paddingTop), pb: parseFloat(s.paddingBottom),
        bc: s.borderBottomColor, bw: s.borderBottomStyle == 'none' ? 0 : parseFloat(s.borderBottomWidth),
        cspan: td.colSpan, rspan: td.rowSpan}, R(td.getBoundingClientRect())); })}));
    items.push(Object.assign({k: 'table', rows}, R(t.getBoundingClientRect())));
  }
  function svgOf(svg) {
    const P = (el, x, y) => { const m = el.getScreenCTM(); const p = new DOMPoint(x, y).matrixTransform(m); return [p.x - sr.left, p.y - sr.top]; };
    const sc = el => el.getScreenCTM().a;
    const out = [];
    svg.querySelectorAll('line,rect,circle,ellipse,polygon,polyline,text').forEach(el => {
      if (el.closest('defs,marker')) return;
      const s = cs(el), A = n => el.getAttribute(n);
      const st = {fill: s.fill, stroke: s.stroke, sw: parseFloat(s.strokeWidth) * sc(el), dash: s.strokeDasharray != 'none',
                  op: parseFloat(s.opacity) * parseFloat(s.fillOpacity), arrow: (A('marker-end') || '') != ''};
      const t = el.tagName;
      if (t == 'line') out.push(Object.assign({t, p: [P(el, +A('x1'), +A('y1')), P(el, +A('x2'), +A('y2'))]}, st));
      else if (t == 'rect') { const r = R(el.getBoundingClientRect()); out.push(Object.assign({t, r, rx: (+A('rx') || 0) * sc(el)}, st)); }
      else if (t == 'circle' || t == 'ellipse') out.push(Object.assign({t: 'circle', r: R(el.getBoundingClientRect())}, st));
      else if (t == 'polygon' || t == 'polyline') {
        const pts = [...el.points].map(q => P(el, q.x, q.y)); out.push(Object.assign({t, pts}, st));
      } else if (t == 'text') {
        out.push(Object.assign({t, s: el.textContent, r: R(el.getBoundingClientRect()), anchor: s.textAnchor,
          fs: parseFloat(s.fontSize) * sc(el), b: parseInt(s.fontWeight) >= 600}, st));
      }
    });
    items.push(Object.assign({k: 'svg', els: out}, R(svg.getBoundingClientRect())));
  }
  function visit(e) {
    if (!vis(e)) return;
    const t = e.tagName;
    if (t == 'TABLE') return tableOf(e);
    if (t == 'IMG') return items.push(Object.assign({k: 'img', src: e.getAttribute('src')}, R(e.getBoundingClientRect())));
    if (t == 'svg') return svgOf(e);
    if (e !== slide) { const b = boxOf(e); if (b) items.push(b); }
    const kids = [...e.childNodes];
    const allInline = kids.every(isInline);
    let seg = [];
    const flush = () => { if (seg.length) textItem(e, seg, allInline && e !== slide); seg = []; };
    for (const n of kids) { if (isInline(n)) seg.push(n); else { flush(); if (n.nodeType == 1) visit(n); } }
    flush();
  }
  visit(slide);
  const bgi = cs(slide).backgroundImage;
  return {bg: bgi && bgi != 'none' ? bgi.replace(/^url\("?|"?\)$/g, '') : null, items};
}
"""


def measure(deck):
    data = []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME)
        pg = b.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=1)
        pg.goto("file://" + os.path.abspath(deck), wait_until="networkidle")
        pg.wait_for_timeout(1200)
        n = pg.evaluate("document.querySelectorAll('.mdeck-slide').length")
        pg.add_style_tag(content=".topbar,.mdeck-bar,header,footer{display:none!important}")
        for i in range(n):
            pg.evaluate("""i=>{const v=document.querySelector('.mdeck-viewport');v.style.transform='none';v.style.position='fixed';
              v.style.top='0';v.style.left='0';v.style.zIndex=99999;
              document.querySelectorAll('.mdeck-slide').forEach((s,k)=>s.classList.toggle('active',k==i));}""", i)
            pg.wait_for_function("i=>{const s=document.querySelectorAll('.mdeck-slide')[i];return getComputedStyle(s).display!='none'&&s.getBoundingClientRect().width>1000}", arg=i)
            pg.wait_for_timeout(200)
            d = pg.evaluate(JS, i)
            for _ in range(5):          # slide chưa hiện kịp thì đo lại
                if len(d["items"]) > 2:
                    break
                pg.wait_for_timeout(500)
                d = pg.evaluate(JS, i)
            data.append(d)
        b.close()
    return data


# ----------------------------------------------------------------------------------------------- tiện ích PowerPoint
def rgb(c):
    """'rgb(1, 2, 3)' hoặc 'rgba(...)' hoặc '#abc' -> (RGBColor, alpha)."""
    if not c or c in ("none", "transparent"):
        return None, 0
    if c.startswith("#"):
        c = c[1:]
        if len(c) == 3:
            c = "".join(ch * 2 for ch in c)
        return RGBColor.from_string(c[:6].upper()), 1.0
    v = [float(x) for x in re.findall(r"[\d.]+", c)]
    a = v[3] if len(v) > 3 else 1.0
    return RGBColor(*[int(round(x)) for x in v[:3]]), a


def set_fill(shape, c):
    col, a = rgb(c)
    if col is None or a == 0:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = col
        if a < 1:   # màu bán trong suốt (ô trên nền slide mở chương): giữ độ trong suốt
            clr = shape.fill._xPr.find(qn("a:solidFill")).find(qn("a:srgbClr"))
            etree.SubElement(clr, qn("a:alpha")).set("val", str(int(a * 100000)))


def set_line(shape, c=None, w=None, dash=False, arrow=False):
    col, a = rgb(c) if c else (None, 0)
    if col is None or not w:
        shape.line.fill.background()
        return
    shape.line.color.rgb = col
    shape.line.width = pt(w)
    ln = shape.line._get_or_add_ln()
    if dash:
        d = etree.SubElement(ln, qn("a:prstDash"))
        d.set("val", "dash")
    if arrow:
        t = etree.SubElement(ln, qn("a:tailEnd"))
        t.set("type", "triangle")
        t.set("w", "med")
        t.set("len", "med")


def no_shadow(shape):
    sp = shape._element.spPr
    if sp.find(qn("a:effectLst")) is None:
        etree.SubElement(sp, qn("a:effectLst"))


def add_runs(par, runs, scale=1.0, default_color=None):
    for r in runs:
        if r["t"] == "\n":
            par.add_line_break()
            continue
        parts = r["t"].split("\n")
        for k, piece in enumerate(parts):
            if k:
                par.add_line_break()
            if not piece:
                continue
            run = par.add_run()
            run.text = piece
            f = run.font
            f.name = "Menlo" if r.get("mono") else FONT
            f.size = pt(r.get("fs", 20) * scale * (1.5 if r.get("va") else 1))   # PowerPoint tự thu nhỏ chữ chỉ số
            f.bold = bool(r.get("b"))
            f.italic = bool(r.get("it"))
            col, _ = rgb(r.get("c") or default_color)
            if col is not None:
                f.color.rgb = col
            if r.get("va"):
                run._r.get_or_add_rPr().set("baseline", "-25000" if r["va"] == "sub" else "30000")


ALIGN = {"center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT, "end": PP_ALIGN.RIGHT, "justify": PP_ALIGN.LEFT}


def textbox(shapes, x, y, w, h, runs, al="left", lh=None, wrap=True, marker=None, anchor=MSO_ANCHOR.TOP, fill=None,
            margins=(0, 0, 0, 0)):
    extra = w * (SLACK - 1) + 2 if wrap else 0
    if al == "center":
        x -= extra / 2
    elif al in ("right", "end"):
        x -= extra
    indent = 0
    if marker and not marker.get("inside"):
        indent = 30
    tb = shapes.add_textbox(E(x - indent), E(y), E(w + extra + indent), E(max(h, 4)))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.auto_size = None
    tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = [E(m) for m in margins]
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = ALIGN.get(al, PP_ALIGN.LEFT)
    if lh:
        p.line_spacing = pt(lh)
    if marker:
        mr = dict(t=(marker["t"] + ("\t" if indent else "")), c=marker.get("c"), b=marker.get("b", False),
                  fs=runs[0].get("fs", 20) if runs else 20)
        add_runs(p, [mr])
        if indent:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(indent * PX)))
            pPr.set("indent", str(int(-indent * PX)))
    add_runs(p, runs)
    if fill:
        set_fill(tb, fill)
    return tb


def box(shapes, it):
    x, y, w, h = it["x"], it["y"], it["w"], it["h"]
    b, bc = it["b"], it["bc"]
    uniform = b["L"] and b["L"] == b["T"] == b["R"] == b["B"]
    if it["bg"] or uniform:
        shp = shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if it["rad"] > 1 else MSO_SHAPE.RECTANGLE, E(x), E(y), E(w), E(h))
        if it["rad"] > 1:
            shp.adjustments[0] = min(.5, it["rad"] / max(1, min(w, h)))
        set_fill(shp, it["bg"])
        if uniform:
            set_line(shp, bc["L"], b["L"])
        else:
            set_line(shp)
        no_shadow(shp)
        shp.text_frame.text = ""
    if not uniform:   # viền một phía (thanh đỏ của dòng dẫn, viền trái callout, viền trên ô vào/ra)
        for k, (bx, by, bw, bh) in {"L": (x, y, b["L"], h), "T": (x, y, w, b["T"]), "R": (x + w - b["R"], y, b["R"], h),
                                    "B": (x, y + h - b["B"], w, b["B"])}.items():
            if b[k] >= 1:
                s = shapes.add_shape(MSO_SHAPE.RECTANGLE, E(bx), E(by), E(bw), E(bh))
                set_fill(s, bc[k])
                set_line(s)
                no_shadow(s)


def cell_border(cell, color, w=1.0):
    tcPr = cell._tc.get_or_add_tcPr()
    col, _ = rgb(color)
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        ln = etree.SubElement(tcPr, qn(tag))
        ln.set("w", str(int(w * PX)))
        sf = etree.SubElement(ln, qn("a:solidFill"))
        c = etree.SubElement(sf, qn("a:srgbClr"))
        c.set("val", str(col) if col is not None else "D5DAE6")


def table(shapes, it):
    rows = it["rows"]
    nc = max(sum(c["cspan"] for c in r["cells"]) for r in rows)
    nr = len(rows)
    gf = shapes.add_table(nr, nc, E(it["x"]), E(it["y"]), E(it["w"]), E(it["h"]))
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"     # "No Style, No Grid": màu ô tự đặt bên dưới
    # độ rộng cột từ hàng có đủ ô đơn
    widths = None
    for r in rows:
        if len(r["cells"]) == nc:
            widths = [c["w"] for c in r["cells"]]
            break
    widths = widths or [it["w"] / nc] * nc
    tot = sum(widths)
    for j, wv in enumerate(widths):
        tbl.columns[j].width = E(wv * it["w"] / tot)
    for i, r in enumerate(rows):
        tbl.rows[i].height = E(r["h"])
        j = 0
        for c in r["cells"]:
            cell = tbl.cell(i, j)
            if c["cspan"] > 1:
                cell.merge(tbl.cell(i, j + c["cspan"] - 1))
            cell.margin_left, cell.margin_right = E(c["pl"]), E(c["pr"])
            cell.margin_top, cell.margin_bottom = E(c["pt"] * .6), E(c["pb"] * .6)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE if c["va"] == "middle" else MSO_ANCHOR.TOP
            if c["bg"]:
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(c["bg"])[0]
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(255, 255, 255)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = ALIGN.get(c["al"], PP_ALIGN.LEFT)
            p.line_spacing = pt(c["lh"])
            add_runs(p, c["runs"])
            cell_border(cell, c["bc"] if c["bw"] else "#D5DAE6", max(c["bw"], 1))
            j += c["cspan"]


# ----------------------------------------------------------------------------------------------- sơ đồ draw.io -> hình PowerPoint
def _style(s):
    d = {}
    for part in (s or "").split(";"):
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            d[k] = v
        else:
            d[part] = "1"
    return d


def _value_runs(v, st, s):
    """Giá trị ô draw.io (có thể là HTML) -> các đoạn chữ, giữ <b> và xuống dòng."""
    v = v or ""
    v = re.sub(r"<br\s*/?>|</div>|</p>", "\n", v, flags=re.I)
    fs = float(st.get("fontSize", 12)) * s
    style = int(st.get("fontStyle", 0) or 0)
    col = st.get("fontColor", "#000000")
    runs = []
    for k, piece in enumerate(re.split(r"</?b>", v, flags=re.I)):
        piece = H.unescape(re.sub(r"<[^>]+>", "", piece))
        if piece:
            runs.append({"t": piece, "fs": fs, "b": bool(style & 1) or k % 2 == 1, "it": bool(style & 2), "c": col})
    return runs


def drawio_native(shapes, path, rect):
    root = ET.parse(path).getroot()
    gm = root.find(".//mxGraphModel")
    PH = float(gm.get("pageHeight", 827))
    y_lo, y_hi = PH * 96 / 827, PH * 784 / 827        # cùng vùng cắt như bao_ve_them.diagram_slides
    cells = {}
    for c in root.iter("mxCell"):
        cells[c.get("id")] = c
    verts, edges = {}, []
    for cid, c in cells.items():
        g = c.find("mxGeometry")
        if g is None:
            continue
        if c.get("vertex") == "1":
            x, y, w, h = (float(g.get(k, 0)) for k in ("x", "y", "width", "height"))
            if y >= y_lo - 1 and y + h <= y_hi + 1:
                verts[cid] = (x, y, w, h, c)
        elif c.get("edge") == "1":
            edges.append(c)
    # đường nối: tính các điểm gấp khúc
    paths = []
    for c in edges:
        st = _style(c.get("style"))
        g = c.find("mxGeometry")
        pts = [(float(p.get("x")), float(p.get("y"))) for p in g.findall("./Array/mxPoint")]
        sp, tp = g.find("./mxPoint[@as='sourcePoint']"), g.find("./mxPoint[@as='targetPoint']")
        s, t = verts.get(c.get("source")), verts.get(c.get("target"))
        if c.get("source") and s is None or c.get("target") and t is None:
            continue
        if s is None and sp is not None:
            a = (float(sp.get("x")), float(sp.get("y")))
        else:
            a = _port(s, st, "exit", pts[0] if pts else _center(t))
        if t is None and tp is not None:
            b = (float(tp.get("x")), float(tp.get("y")))
        else:
            b = _port(t, st, "entry", pts[-1] if pts else _center(s))
        if not (y_lo - 1 <= a[1] <= y_hi + 1 and y_lo - 1 <= b[1] <= y_hi + 1):
            continue
        seq = _ortho([a] + pts + [b], st.get("edgeStyle") == "orthogonalEdgeStyle")
        paths.append((seq, st, c.get("value", "")))
    xs = [v[0] for v in verts.values()] + [p[0] for q in paths for p in q[0]]
    ys = [v[1] for v in verts.values()] + [p[1] for q in paths for p in q[0]]
    x2 = [v[0] + v[2] for v in verts.values()] + xs
    y2 = [v[1] + v[3] for v in verts.values()] + ys
    pad = 6
    bx, by, bw, bh = min(xs) - pad, min(ys) - pad, max(x2) - min(xs) + 2 * pad, max(y2) - min(ys) + 2 * pad
    s = min(rect["w"] / bw, rect["h"] / bh)
    ox = rect["x"] + (rect["w"] - bw * s) / 2 - bx * s
    oy = rect["y"] + (rect["h"] - bh * s) / 2 - by * s
    T = lambda x, y: (ox + x * s, oy + y * s)
    grp = shapes.add_group_shape()
    gs = grp.shapes
    for cid, (x, y, w, h, c) in verts.items():           # khối trước, mũi tên sau (mũi tên nằm trên)
        st = _style(c.get("style"))
        X, Y = T(x, y)
        W, Hh = w * s, h * s
        is_text = "text" in st
        if is_text and st.get("fillColor", "none") == "none":
            shp = gs.add_textbox(E(X), E(Y), E(W), E(Hh))
        else:
            kind = MSO_SHAPE.OVAL if "ellipse" in st else MSO_SHAPE.DIAMOND if "rhombus" in st else \
                MSO_SHAPE.ROUNDED_RECTANGLE if st.get("rounded") == "1" else MSO_SHAPE.RECTANGLE
            shp = gs.add_shape(kind, E(X), E(Y), E(W), E(Hh))
            if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
                shp.adjustments[0] = min(.5, float(st.get("arcSize", 15)) / 100)
            set_fill(shp, st.get("fillColor", "#ffffff"))
            sc = st.get("strokeColor", "#000000")
            set_line(shp, None if sc == "none" else sc, float(st.get("strokeWidth", 1)) * s, st.get("dashed") == "1")
            no_shadow(shp)
        tf = shp.text_frame
        tf.word_wrap = st.get("whiteSpace") == "wrap" or not is_text
        tf.auto_size = None
        sp_all = float(st.get("spacing", 2))
        tf.margin_left = E((sp_all + float(st.get("spacingLeft", 0))) * s)
        tf.margin_right = E((sp_all + float(st.get("spacingRight", 0))) * s)
        tf.margin_top = E((sp_all + float(st.get("spacingTop", 0))) * s)
        tf.margin_bottom = E((sp_all + float(st.get("spacingBottom", 0))) * s)
        tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "bottom": MSO_ANCHOR.BOTTOM}.get(st.get("verticalAlign"), MSO_ANCHOR.MIDDLE)
        p = tf.paragraphs[0]
        p.alignment = ALIGN.get(st.get("align", "center"), PP_ALIGN.CENTER if st.get("align", "center") == "center" else PP_ALIGN.LEFT)
        add_runs(p, _value_runs(c.get("value"), st, s * 0.75 / 0.75))
    for seq, st, val in paths:
        P = [T(*q) for q in seq]
        fb = gs.build_freeform(E(P[0][0]), E(P[0][1]), scale=1.0)
        fb.add_line_segments([(E(x), E(y)) for x, y in P[1:]], close=False)
        shp = fb.convert_to_shape()
        shp.fill.background()
        set_line(shp, st.get("strokeColor", "#4B5563"), float(st.get("strokeWidth", 1)) * s, st.get("dashed") == "1",
                 arrow=st.get("endArrow", "classic") != "none")
        no_shadow(shp)
        if val:
            # nhãn đặt giữa đoạn dài nhất
            segs = list(zip(P, P[1:]))
            (x1, y1), (x2_, y2_) = max(segs, key=lambda q: abs(q[1][0] - q[0][0]) + abs(q[1][1] - q[0][1]))
            runs = _value_runs(val, st, s)
            wv = max(40, len(H.unescape(val)) * float(st.get("fontSize", 12)) * s * .55)
            hv = float(st.get("fontSize", 12)) * s * 1.4
            textbox(gs, (x1 + x2_) / 2 - wv / 2, (y1 + y2_) / 2 - hv / 2, wv, hv, runs, al="center", wrap=False,
                    fill="#ffffff")
    return grp


def _center(v):
    x, y, w, h, _ = v
    return (x + w / 2, y + h / 2)


def _port(v, st, kind, toward):
    """Điểm ra/vào trên cạnh khối: theo exitX/Y (entryX/Y) nếu có, không thì hướng về điểm kế tiếp."""
    x, y, w, h, _ = v
    if kind + "X" in st:
        return (x + float(st[kind + "X"]) * w, y + float(st[kind + "Y"]) * h)
    tx, ty = toward
    if x <= tx <= x + w:                       # điểm kế nằm trên hoặc dưới khối: ra dọc
        return (tx, y if ty < y else y + h)
    if y <= ty <= y + h:                       # nằm bên trái hoặc phải: ra ngang
        return (x if tx < x else x + w, ty)
    cx, cy = x + w / 2, y + h / 2
    if abs(tx - cx) / max(w, 1) > abs(ty - cy) / max(h, 1):
        return (x if tx < x else x + w, cy)
    return (cx, y if ty < y else y + h)


def _ortho(seq, ortho):
    if not ortho:
        return seq
    out = [seq[0]]
    for q in seq[1:]:
        px, py = out[-1]
        if abs(q[0] - px) > .5 and abs(q[1] - py) > .5:
            out.append((q[0], py) if len(out) > 1 or True else (px, q[1]))
        out.append(q)
    return out


# ----------------------------------------------------------------------------------------------- SVG -> hình PowerPoint
def svg_native(shapes, it):
    grp = shapes.add_group_shape()
    gs = grp.shapes
    for el in it["els"]:
        t = el["t"]
        if t == "line":
            (x1, y1), (x2, y2) = el["p"]
            c = gs.add_connector(MSO_CONNECTOR.STRAIGHT, E(x1), E(y1), E(x2), E(y2))
            set_line(c, el["stroke"], el["sw"], el["dash"], el["arrow"])
        elif t in ("rect", "circle"):
            r = el["r"]
            kind = MSO_SHAPE.OVAL if t == "circle" else (MSO_SHAPE.ROUNDED_RECTANGLE if el.get("rx", 0) > 1 else MSO_SHAPE.RECTANGLE)
            s = gs.add_shape(kind, E(r["x"]), E(r["y"]), E(r["w"]), E(r["h"]))
            if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
                s.adjustments[0] = min(.5, el["rx"] / max(1, min(r["w"], r["h"])))
            set_fill(s, el["fill"])
            set_line(s, el["stroke"] if el["stroke"] != "none" else None, el["sw"], el["dash"])
            no_shadow(s)
        elif t in ("polygon", "polyline"):
            P = el["pts"]
            fb = gs.build_freeform(E(P[0][0]), E(P[0][1]), scale=1.0)
            fb.add_line_segments([(E(x), E(y)) for x, y in P[1:]], close=(t == "polygon"))
            s = fb.convert_to_shape()
            set_fill(s, el["fill"] if t == "polygon" else None)
            set_line(s, el["stroke"] if el["stroke"] != "none" else None, el["sw"], el["dash"])
            no_shadow(s)
        elif t == "text":
            r = el["r"]
            al = {"middle": "center", "end": "right"}.get(el["anchor"], "left")
            w = r["w"] * 1.12 + 4
            x = r["x"] - (w - r["w"]) / 2 if al == "center" else (r["x"] - (w - r["w"]) if al == "right" else r["x"])
            textbox(gs, x, r["y"], w, r["h"], [{"t": el["s"], "fs": el["fs"], "b": el["b"], "c": el["fill"]}],
                    al=al, wrap=False, anchor=MSO_ANCHOR.MIDDLE)
    return grp


# ----------------------------------------------------------------------------------------------- ghi chú từ kịch bản
def notes_from_script(path):
    if not path or not os.path.exists(path):
        return {}
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\*\*\[(\d+)(?:\s*đến\s*(\d+))?\]\*\*\s*(.*)", line.strip())
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        txt = re.sub(r"\*+", "", m.group(3)).strip()
        for k in range(a, b + 1):
            out[k] = (out.get(k, "") + " " + txt).strip()
    return out


# ----------------------------------------------------------------------------------------------- dựng file
def build(deck, out, script=None):
    base = os.path.dirname(os.path.abspath(deck))
    data = measure(deck)
    notes = notes_from_script(script)
    prs = Presentation()
    prs.slide_width, prs.slide_height = E(1280), E(720)
    blank = prs.slide_layouts[6]
    so_do = os.path.join(REPO, "docs", "so-do")
    stats = {"text": 0, "table": 0, "img": 0, "drawio": 0, "svg": 0, "box": 0}
    for i, sd in enumerate(data):
        sl = prs.slides.add_slide(blank)
        if sd["bg"]:
            p = sd["bg"].replace("file://", "")
            p = H.unescape(re.sub(r"%([0-9A-Fa-f]{2})", lambda m: bytes.fromhex(m.group(1)).decode("latin-1"), p))
            try:
                p = p.encode("latin-1").decode("utf-8")
            except UnicodeError:
                pass
            if os.path.exists(p):
                pic = sl.shapes.add_picture(p, 0, 0, E(1280), E(720))
                pic.name = "Nền theme HUST"
        for it in sd["items"]:
            k = it["k"]
            if k == "box":
                box(sl.shapes, it)
            elif k == "text":
                textbox(sl.shapes, it["x"], it["y"], it["w"], it["h"], it["runs"], it["al"], it["lh"],
                        wrap=not it["pre"], marker=it["marker"])
            elif k == "table":
                table(sl.shapes, it)
            elif k == "svg":
                svg_native(sl.shapes, it)
            elif k == "img":
                name = os.path.basename(it["src"])
                m = re.match(r"(H\d_[\w]+)\.png$", name)
                dio = os.path.join(so_do, m.group(1) + ".drawio") if m else None
                if dio and os.path.exists(dio):
                    g = drawio_native(sl.shapes, dio, it)
                    g.name = "Sơ đồ draw.io " + m.group(1)
                    stats["drawio"] += 1
                    continue
                sl.shapes.add_picture(os.path.join(base, it["src"]), E(it["x"]), E(it["y"]), E(it["w"]), E(it["h"]))
            stats[k] = stats.get(k, 0) + 1
        if notes.get(i + 1):
            sl.notes_slide.notes_text_frame.text = notes[i + 1]
    prs.save(out)
    print(f"{out}: {len(data)} slide;", ", ".join(f"{k} {v}" for k, v in stats.items()))


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
