#!/usr/bin/env bash
# Chạy các thí nghiệm E1–E3 trên dữ liệu thật. Chạy từng nhóm: bash scripts/run_experiments.sh e1
#   DS     dataset chính (mặc định safer)
#   OOD    dataset ngoài miền (mặc định imvia)
#   SEEDS  danh sách seed (mặc định "0"; dùng "0 1 2" nếu còn thời gian)
#   EVAL_CAM  góc camera cho kết quả test CHÍNH, vd EVAL_CAM=d04 (mỗi lần ngã chỉ đếm một lần).
#             Train và chọn ngưỡng trên val dùng MỌI góc (val một góc chỉ ~0,6 giờ ADL: FA/h quá nhiễu).
#             Test mọi góc luôn được tính thêm (camera=all, số phụ).
set -euo pipefail
cd "$(dirname "$0")/.."

DS=${DS:-safer}
OOD=${OOD:-imvia}
SEEDS=${SEEDS:-0}
EVAL_CAM=${EVAL_CAM:-}
CAM=${EVAL_CAM:+--camera $EVAL_CAM}
STAGE=${1:-all}

train () {  # $1 = config, $2 = run name, còn lại = --set; bỏ qua nếu run đã train xong (FORCE=1 để train lại)
  local CFG=$1 RUN=$2; shift 2
  if [ -f runs/$RUN/best.pt ] && [ "${FORCE:-0}" != 1 ]; then echo "bỏ qua train $RUN (đã có best.pt)"; return; fi
  python scripts/train.py --config $CFG --name $RUN --set "$@"
}

eval_run () {  # $1 = run name; chọn ngưỡng trên val rồi test cùng miền
  local RUN=$1
  python scripts/predict.py  --run runs/$RUN --dataset $DS --split val
  python scripts/predict.py  --run runs/$RUN --dataset $DS --split test
  python scripts/evaluate.py --run runs/$RUN --dataset $DS --split val --select
  python scripts/evaluate.py --run runs/$RUN --dataset $DS --split test $CAM
  if [ -n "$EVAL_CAM" ]; then  # số phụ: test trên mọi góc, cùng ngưỡng đã khóa
    python scripts/evaluate.py --run runs/$RUN --dataset $DS --split test
  fi
}

e1 () {  # RQ1: luật vs TCN vs GCN, cùng split, cùng pose
  if [ -f runs/e1_rule/threshold.json ] && [ "${FORCE:-0}" != 1 ]; then echo "bỏ qua e1_rule (luật không có seed)"; else
    python scripts/tune_rule.py --config configs/rule.yaml --name e1_rule
    eval_run e1_rule
  fi
  for S in $SEEDS; do
    train configs/tcn.yaml e1_tcn_s$S train.seed=$S
    eval_run e1_tcn_s$S
    train configs/gcn.yaml e1_gcn_s$S train.seed=$S
    eval_run e1_gcn_s$S
  done
}

e2 () {  # RQ2: ngoài miền, mô hình + ngưỡng đã khóa từ E1 (không chọn lại ngưỡng)
  for RUN in e1_rule $(for S in $SEEDS; do echo e1_tcn_s$S e1_gcn_s$S; done); do
    python scripts/predict.py  --run runs/$RUN --dataset $OOD --split test
    python scripts/evaluate.py --run runs/$RUN --dataset $OOD --split test
  done
}

e3 () {  # RQ3: TCN có/không đặc trưng toàn thân  x  có/không hậu xử lý
  for S in $SEEDS; do
    train configs/tcn.yaml e3_tcn_noglobal_s$S train.seed=$S features.use_global=false
    eval_run e3_tcn_noglobal_s$S
    python scripts/predict.py  --run runs/e3_tcn_noglobal_s$S --dataset $OOD --split test   # đặc trưng toàn thân có hại ngoài miền không?
    python scripts/evaluate.py --run runs/e3_tcn_noglobal_s$S --dataset $OOD --split test
    for RUN in e1_tcn_s$S e3_tcn_noglobal_s$S; do
      python scripts/evaluate.py --run runs/$RUN --dataset $DS --split val --select --tag nopp \
        --set postprocess.k=1 postprocess.n=1 postprocess.cooldown_s=0
      python scripts/evaluate.py --run runs/$RUN --dataset $DS --split test --tag nopp $CAM \
        --set postprocess.k=1 postprocess.n=1 postprocess.cooldown_s=0
    done
  done
}

e4 () {  # Phụ: TCN train MỘT góc (TRAIN_CAM, mặc định d04) vs mọi góc (e1_tcn).
  # Chính: cùng giao thức đánh giá với E1 (ngưỡng chọn trên val mọi góc) -> chỉ khác dữ liệu train.
  # Phụ (tag valcam): ngưỡng chọn trên val chỉ góc TRAIN_CAM, như khi thật sự chỉ có một camera.
  local TC=${TRAIN_CAM:-d04}
  for S in $SEEDS; do
    train configs/tcn.yaml e4_tcn_${TC}_s$S train.seed=$S "data.train_cameras=[$TC]"
    eval_run e4_tcn_${TC}_s$S
    python scripts/predict.py  --run runs/e4_tcn_${TC}_s$S --dataset $OOD --split test
    python scripts/evaluate.py --run runs/e4_tcn_${TC}_s$S --dataset $OOD --split test
    for RUN in e1_tcn_s$S e4_tcn_${TC}_s$S; do
      python scripts/evaluate.py --run runs/$RUN --dataset $DS --split val --select --tag valcam --camera $TC
      python scripts/evaluate.py --run runs/$RUN --dataset $DS --split test --tag valcam --camera $TC
      python scripts/evaluate.py --run runs/$RUN --dataset $OOD --split test --tag valcam
    done
  done
}

e5 () {  # Phụ: TCN + augmentation mất pose cả đoạn (augment.seq_drop) vs e1_tcn; cùng giao thức E1, rồi test ngoài miền
  for S in $SEEDS; do
    train configs/tcn.yaml e5_tcn_seqdrop_s$S train.seed=$S augment.seq_drop=${SEQ_DROP:-0.3}
    eval_run e5_tcn_seqdrop_s$S
    python scripts/predict.py  --run runs/e5_tcn_seqdrop_s$S --dataset $OOD --split test
    python scripts/evaluate.py --run runs/e5_tcn_seqdrop_s$S --dataset $OOD --split test
  done
  clips
}

e6 () {  # Cải tiến: chưng cất ensemble 3 TCN + 3 GCN vào TCN (docs/improvement_distill.md); cần e1 xong
  # 1) chọn alpha, T một lần bằng PR-AUC val của seed 0 (không đụng test)
  for AL in 0.5 0.9; do for T in 1 2; do
    train configs/distill.yaml e6grid_a${AL}_T$T train.seed=0 distill.alpha=$AL distill.temperature=$T
  done; done
  local BEST
  BEST=$(python - <<'PY'
import csv, glob
def best(f): return max(float(r["val_pr_auc"]) for r in csv.DictReader(open(f)))
run = max(glob.glob("runs/e6grid_*/train_log.csv"), key=best).replace("\\", "/").split("/")[1]
a, t = run.split("_a")[1].split("_T")
print(a, t)
PY
)
  read -r AL T <<< "$(echo $BEST | tr -d '\r')"
  echo "e6: chọn alpha=$AL T=$T theo val"
  for S in $SEEDS; do
    train configs/distill.yaml e6_tcn_kd_s$S   train.seed=$S distill.alpha=$AL distill.temperature=$T
    train configs/distill.yaml e6_tcn32_kd_s$S train.seed=$S distill.alpha=$AL distill.temperature=$T model.tcn.channels=32
    train configs/tcn.yaml     e6_tcn32_s$S    train.seed=$S model.tcn.channels=32
    for RUN in e6_tcn_kd_s$S e6_tcn32_kd_s$S e6_tcn32_s$S; do
      eval_run $RUN
      for D in $OOD le2i urfd; do
        python scripts/predict.py  --run runs/$RUN --dataset $D --split test
        python scripts/evaluate.py --run runs/$RUN --dataset $D --split test
      done
    done
  done
}

e7 () {  # DGNN + Transformer vs DGNN + LSTM (docs/improvement_dgnn_transformer.md); siêu tham số cố định, không dò lưới
  for S in $SEEDS; do
    train configs/dgnn_lstm.yaml e7_dgnn_lstm_s$S train.seed=$S
    train configs/dgnn_tf.yaml   e7_dgnn_tf_s$S   train.seed=$S
    for RUN in e7_dgnn_lstm_s$S e7_dgnn_tf_s$S; do
      eval_run $RUN
      for D in $OOD le2i urfd; do
        python scripts/predict.py  --run runs/$RUN --dataset $D --split test
        python scripts/evaluate.py --run runs/$RUN --dataset $D --split test
      done
    done
  done
}

clips () {  # E2b: thêm test ngoài miền trên dataset clip ngắn (CLIP_DS, mặc định "urfd le2i"), ngưỡng đã khóa
  local RUNS="e1_rule"
  for S in $SEEDS; do RUNS="$RUNS e1_tcn_s$S e1_gcn_s$S e3_tcn_noglobal_s$S e4_tcn_${TRAIN_CAM:-d04}_s$S e5_tcn_seqdrop_s$S"; done
  for D in ${CLIP_DS:-urfd le2i}; do
    local HAVE=""
    for RUN in $RUNS; do
      [ -f runs/$RUN/threshold.json ] || continue
      python scripts/predict.py  --run runs/$RUN --dataset $D --split test
      python scripts/evaluate.py --run runs/$RUN --dataset $D --split test
      HAVE="$HAVE $RUN"
    done
    python scripts/analyze_clips.py --dataset $D --runs $HAVE
  done
}

case $STAGE in
  e1) e1 ;;
  e2) e2 ;;
  e3) e3 ;;
  e4) e4 ;;
  e5) e5 ;;
  e6) e6 ;;
  e7) e7 ;;
  clips) clips ;;
  all) e1; e2; e3 ;;
  *) echo "Dùng: $0 [e1|e2|e3|e4|e5|e6|e7|clips|all]"; exit 1 ;;
esac
python scripts/summarize.py --group-seeds
