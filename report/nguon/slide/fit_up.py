# -*- coding: utf-8 -*-
"""Phóng chữ từng slide cho nội dung lấp tới y ~ 630 px (không để trống quá 15%, không tràn). Đo bằng Chrome thật (Playwright).
Ghi hệ số --s vào style của từng slide trong chính tệp HTML (CSS dùng calc(28px*var(--s,1))). Slide muốn giới hạn: data-smax="1.2".
Dùng: python fit_up.py out/deck.html      (chạy lại sau MỖI lần dựng lại HTML)
Cần: pip install playwright (dùng Chrome hệ thống qua executable_path), đường dẫn Chrome sửa ở CHROME nếu không phải macOS."""
import pathlib, re, sys
from playwright.sync_api import sync_playwright
CHROME = "/usr/bin/google-chrome"   # Linux; macOS: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
HTML = pathlib.Path(sys.argv[1]).resolve()
MAXS, TARGET = 1.4, 630
JS = """([i, v, k]) => {const s=document.querySelectorAll('.mdeck-slide')[i];s.classList.add('active');s.style.setProperty('--s',v);s.style.setProperty('--ik',k);
 const st=s.getBoundingClientRect();let low=0;
 s.querySelectorAll('*').forEach(e=>{const r=e.getBoundingClientRect();if(!r.width||!r.height)return;
  if(e.closest('h2')||e.classList.contains('snum')||e.classList.contains('ssect'))return;const b=r.bottom-st.top;if(b>low)low=b;});
 const ov=s.scrollHeight-s.clientHeight;s.classList.remove('active');return [low,ov];}"""
res = {}
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME)
    pg = b.new_page(viewport={"width": 1400, "height": 900}); pg.goto(HTML.as_uri(), wait_until="networkidle"); pg.wait_for_timeout(1200)
    pg.add_style_tag(content=".topbar,.mdeck-bar,header,footer{display:none!important}.mdeck-canvas-wrap{max-height:none!important;overflow:visible!important}")
    pg.evaluate("()=>{const v=document.querySelector('.mdeck-viewport');v.style.transform='none';v.style.position='fixed';v.style.top='0';v.style.left='0';}")
    n = pg.evaluate("document.querySelectorAll('.mdeck-slide').length")
    for i in range(n):
        if "th0" not in pg.evaluate("i=>document.querySelectorAll('.mdeck-slide')[i].className", i):
            continue
        sm = pg.evaluate("i=>parseFloat(document.querySelectorAll('.mdeck-slide')[i].dataset.smax||0)", i)
        lo, hi = 1.0, (sm if sm else MAXS)
        low, ov = pg.evaluate(JS, [i, 1.0, 1.0])
        if low > TARGET or ov > 2:
            # tràn ở cỡ gốc: thu ảnh (--ik, ảnh chèn bằng img() của deck_kit) tới khi vừa, chữ giữ nguyên cỡ
            klo, khi = 0.55, 1.0
            for _ in range(9):
                mid = (klo + khi) / 2
                low, ov = pg.evaluate(JS, [i, 1.0, mid])
                if low <= TARGET and ov <= 2: klo = mid
                else: khi = mid
            res[i] = (1.0, round(int(klo * 100) / 100, 2)); print(i + 1, "thu ảnh ik =", res[i][1]); continue
        for _ in range(9):                       # tìm nhị phân hệ số lớn nhất còn vừa khung
            mid = (lo + hi) / 2
            low, ov = pg.evaluate(JS, [i, mid, 1.0])
            if low <= TARGET and ov <= 2: lo = mid
            else: hi = mid
        res[i] = (round(max(1.0, int(lo * 100) / 100 - 0.02), 2), 1.0); print(i + 1, "s =", res[i][0])
    b.close()
parts = re.split(r'(<div class="mdeck-slide[^"]*"[^>]*>)', HTML.read_text(encoding="utf-8"))
out, k = [], -1
for part in parts:
    if part.startswith('<div class="mdeck-slide'):
        k += 1
        if "th0" in part and res.get(k, (1.0, 1.0)) != (1.0, 1.0):
            sv, kv = res[k]
            part = re.sub(r' style="[^"]*"', "", part)[:-1] + f' style="--s:{sv};--ik:{kv}">'
    out.append(part)
HTML.write_text("".join(out), encoding="utf-8")
print("đã ghi hệ số phóng vào", HTML)
