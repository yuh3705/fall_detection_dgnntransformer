"""Chụp từng slide của một deck HTML (canvas 1280x720) thành PNG rồi ghép PDF. Dùng: python render.py <html> <thư mục ra> <tên pdf>"""
import sys, os, pathlib, img2pdf
CHROME = "/usr/bin/google-chrome"   # Linux; macOS: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
from playwright.sync_api import sync_playwright
html, out, pdf = map(pathlib.Path, sys.argv[1:4]); out.mkdir(parents=True, exist_ok=True)
for f in out.glob("s*.png"): f.unlink()
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=CHROME)
    pg = b.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=1.5)
    pg.goto(html.resolve().as_uri(), wait_until="networkidle"); pg.wait_for_timeout(1500)
    n = pg.evaluate("document.querySelectorAll('.mdeck-slide').length"); print("slides", n)
    pg.add_style_tag(content=".topbar,.mdeck-bar,header,footer{display:none!important}.mdeck-canvas-wrap{max-height:none!important;overflow:visible!important}")
    for i in range(n):
        pg.evaluate("""i=>{const v=document.querySelector('.mdeck-viewport');v.style.transform='none';v.style.position='fixed';v.style.top='0';v.style.left='0';v.style.zIndex=99999;
          document.querySelectorAll('.mdeck-slide').forEach((s,k)=>s.classList.toggle('active',k==i));}""", i)
        pg.wait_for_timeout(350)
        pg.locator(".mdeck-viewport").screenshot(path=str(out / f"s{i+1:03d}.png"))
    b.close()
pngs = sorted(str(f) for f in out.glob("s*.png"))
pdf.write_bytes(img2pdf.convert(pngs, layout_fun=img2pdf.get_layout_fun((img2pdf.px_to_pt(1280,96), img2pdf.px_to_pt(720,96)))))
print("pdf", pdf, len(pngs))
