#!/usr/bin/env bash
# Chạy lại toàn bộ thí nghiệm dùng trong báo cáo BTL (report/) trên một máy, song song theo seed.
# Mỗi đợt chạy tối đa 3 tiến trình (mỗi tiến trình ~1,5 GB RAM, chung một GPU).
#   Đợt 1: E7 (DGNN+LSTM, DGNN+Transformer) seed 0-2        -> runs/e7_s{0,1,2}.log
#   Đợt 2a: luật + TCN + ST-GCN seed 0-2 (E1), rồi ngoài miền -> runs/e1_*.log
#   Đợt 2b: E7 seed 3-4                                     -> runs/e7_s{3,4}.log
# Dùng: bash scripts/run_retrain_all.sh [all|e7|ref|e7more]   (run đã có best.pt được bỏ qua; FORCE=1 để train lại)
set -uo pipefail
cd "$(dirname "$0")/.."
export DS=safer OOD=safer_home EVAL_CAM=d04 PYTHONUNBUFFERED=1
STAGE=${1:-all}

wait_logs () {  # chờ các log có dòng "exit"
  for f in "$@"; do until grep -q "^exit" "$f" 2>/dev/null; do sleep 30; done; done
}

ood_eval () {  # $1 = run: dự đoán + đánh giá trên 3 tập ngoài miền với ngưỡng đã khóa
  for D in safer_home le2i urfd; do
    python scripts/predict.py  --run runs/$1 --dataset $D --split test
    python scripts/evaluate.py --run runs/$1 --dataset $D --split test
  done
}

e7 () {
  for S in 0 1 2; do ( SEEDS=$S bash scripts/run_experiments.sh e7 > runs/e7_s$S.log 2>&1; echo "exit $?" >> runs/e7_s$S.log ) & done
  wait
}

ref () {
  {  # luật: không có seed, dò lưới trên val rồi đánh giá
    if [ ! -f runs/e1_rule/threshold.json ] || [ "${FORCE:-0}" = 1 ]; then
      python scripts/tune_rule.py --config configs/rule.yaml --name e1_rule
      python scripts/predict.py  --run runs/e1_rule --dataset safer --split val
      python scripts/predict.py  --run runs/e1_rule --dataset safer --split test
      python scripts/evaluate.py --run runs/e1_rule --dataset safer --split val --select
      python scripts/evaluate.py --run runs/e1_rule --dataset safer --split test --camera d04
      python scripts/evaluate.py --run runs/e1_rule --dataset safer --split test
      ood_eval e1_rule
    fi
    echo "exit $?"
  } > runs/e1_rule.log 2>&1
  for S in 0 1 2; do
    ( { SEEDS=$S bash scripts/run_experiments.sh e1 && ood_eval e1_tcn_s$S && ood_eval e1_gcn_s$S; echo "exit $?"; } > runs/e1_s$S.log 2>&1 ) &
  done
  wait
}

e7more () {
  for S in 3 4; do ( SEEDS=$S bash scripts/run_experiments.sh e7 > runs/e7_s$S.log 2>&1; echo "exit $?" >> runs/e7_s$S.log ) & done
  wait
}

case $STAGE in
  e7) e7 ;;
  ref) ref ;;
  e7more) e7more ;;
  after-e7) wait_logs runs/e7_s0.log runs/e7_s1.log runs/e7_s2.log; ref; e7more ;;
  all) e7; ref; e7more ;;
  *) echo "Dùng: $0 [all|e7|ref|e7more|after-e7]"; exit 1 ;;
esac
python scripts/summarize.py --group-seeds > /dev/null
echo "xong: $STAGE"
