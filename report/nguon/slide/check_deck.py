"""Kiểm deck (canvas 1280x720): chữ < 20 px (kể cả chữ trong SVG theo kích thước hiển thị), tiêu đề tràn một dòng, nội dung chạm chân trang
(> 652 px), nội dung kết thúc quá cao (< 560 px), ảnh hỏng. Dùng: python check_deck.py out/deck.html"""
import sys, pathlib
CHROME = "/usr/bin/google-chrome"   # Linux; macOS: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
from playwright.sync_api import sync_playwright
JS="""()=>{const out=[];document.querySelectorAll('.mdeck-slide').forEach((s,i)=>{s.classList.add('active');s.style.visibility='hidden';
 const cs=s.classList.contains('cover')||s.classList.contains('endcard')||s.classList.contains('divider');
 const st=s.getBoundingClientRect(),sc=st.height/720;let minF=99,minEl='',low=0,bad=0,svgMin=99;
 s.querySelectorAll('*').forEach(e=>{const r=e.getBoundingClientRect();if(!r.width||!r.height)return;
  const own=[...e.childNodes].some(n=>n.nodeType==3&&n.textContent.trim());
  if(own&&!e.closest('svg')&&!e.closest('.katex')){const f=parseFloat(getComputedStyle(e).fontSize);if(f<minF){minF=f;minEl=e.tagName+':'+e.textContent.trim().slice(0,30);}}
  if(e.tagName=='text'&&e.closest('svg')){const svg=e.closest('svg');const k=svg.getBoundingClientRect().width/(svg.viewBox.baseVal.width||1);const f=parseFloat(getComputedStyle(e).fontSize)*k;if(f<svgMin)svgMin=f;}
  if(e.tagName=='IMG'&&(!e.complete||!e.naturalWidth))bad++;
  if(!e.closest('h2')&&!e.classList.contains('snum')&&!e.classList.contains('ssect')){const b=(r.bottom-st.top)/sc;if(b>low)low=b;}});
 const h=s.querySelector('h2');const hov=h?h.scrollWidth-h.clientWidth:0;
 out.push({i:i+1,minF:Math.round(minF*10)/10,svgMin:Math.round(svgMin*10)/10,minEl,low:Math.round(low),ov:s.scrollHeight-s.clientHeight,bad,cs,hov,t:h?h.textContent.slice(0,40):''});s.classList.remove('active');s.style.visibility='';});return out;}"""
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=CHROME)
    pg=b.new_page(viewport={"width":1400,"height":900}); pg.goto(pathlib.Path(sys.argv[1]).resolve().as_uri(),wait_until="networkidle"); pg.wait_for_timeout(1500)
    pg.add_style_tag(content=".topbar,.mdeck-bar,header,footer{display:none!important}.mdeck-canvas-wrap{max-height:none!important;overflow:visible!important}")
    pg.evaluate("()=>{const v=document.querySelector('.mdeck-viewport');v.style.transform='none';v.style.position='fixed';v.style.top='0';v.style.left='0';}")
    r=pg.evaluate(JS); n=0
    for x in r:
        fl=[]
        if x['minF']<20: fl.append(f"FONT {x['minF']} {x['minEl']}")
        if x['svgMin']<20: fl.append(f"SVGFONT {x['svgMin']}")
        if x['low']>652 and not x['cs']: fl.append(f"TRAN low={x['low']}")
        if x['ov']>2: fl.append(f"scroll+{x['ov']}")
        if x['low']<540 and not x['cs']: fl.append(f"TRONG low={x['low']}")
        if x['hov']>1: fl.append(f"TIEUDE tràn {x['hov']}px: {x['t']}")
        if x['bad']: fl.append("ANH HONG")
        if fl: n+=1; print(x['i'],"; ".join(fl))
    print("slides",len(r),"flagged",n); b.close()
