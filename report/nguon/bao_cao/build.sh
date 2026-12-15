#!/usr/bin/env sh
# Dựng báo cáo: sinh số liệu/bảng/hình từ runs/ rồi biên dịch XeLaTeX + BibTeX (3 lượt).
#   sh report/nguon/bao_cao/build.sh            (chạy từ gốc dự án hoặc từ thư mục này)
# Cần: python3 có numpy, pandas, matplotlib, torch (để đếm tham số); TeX Live có xelatex.
# Máy này chưa cài gói texlive-xetex: lệnh xelatex là ~/.local/bin/xelatex (gọi xetex với format người dùng
# ~/.texlive2021/texmf-var/web2c/xetex/xelatex.fmt). Cách chuẩn: sudo apt install texlive-xetex.
# Chỉ biên dịch lại (không vẽ lại hình, không đọc runs/): SKIP_FIGS=1 sh build.sh
# Nếu python không có đủ thư viện (numpy, pandas, matplotlib, torch) thì tự bỏ qua bước sinh số liệu và dùng
# bảng/hình/macro đã có sẵn trong generated/ và images/ (đủ để sửa chữ trong sources/*.tex rồi dựng lại PDF).
# Lưu ý: máy này thiếu tex-text.tec nên "--" KHÔNG thành gạch nối ngắn; hãy gõ thẳng ký tự "–" trong văn bản.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
PY=${PYTHON:-python3}
XELATEX=${XELATEX:-xelatex}
if [ "${SKIP_FIGS:-0}" != 1 ] && ! $PY -c "import numpy, pandas, matplotlib, torch" 2>/dev/null; then
  echo "($PY thiếu numpy/pandas/matplotlib/torch: bỏ qua bước sinh số liệu, dùng generated/ và images/ có sẵn)"
  SKIP_FIGS=1
fi
[ "${SKIP_FIGS:-0}" = 1 ] || (cd "$ROOT" && $PY report/nguon/hinh/ve_hinh.py)
cd "$HERE"
$XELATEX -interaction=nonstopmode -halt-on-error main.tex > build.log
bibtex main >> build.log
$XELATEX -interaction=nonstopmode -halt-on-error main.tex >> build.log
$XELATEX -interaction=nonstopmode -halt-on-error main.tex >> build.log
grep -E "^LaTeX Warning: (Reference|Citation)|undefined" main.log | sort -u | head -20 || true
cp main.pdf "$ROOT/report/Bao_cao_BTL_IT4653.pdf"
echo "-> $ROOT/report/Bao_cao_BTL_IT4653.pdf"
