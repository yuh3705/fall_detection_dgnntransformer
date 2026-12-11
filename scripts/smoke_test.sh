#!/usr/bin/env bash
# Chạy thử TOÀN BỘ pipeline trên dữ liệu tổng hợp (~vài phút trên CPU).
# Mục đích: kiểm tra code chạy đúng trước khi có dữ liệu thật. KHÔNG dùng số liệu này trong báo cáo.
set -euo pipefail
cd "$(dirname "$0")/.."

CFG=configs/synth.yaml
python scripts/make_synthetic.py
python scripts/make_splits.py --dataset synth
python scripts/make_splits.py --dataset synth_ood --all-test
python scripts/inspect_data.py --config $CFG --dataset synth

# Baseline luật
python scripts/tune_rule.py --config $CFG --name smoke_rule \
  --set "rule_search={th_vy: [0.3, 0.5, 0.8], th_angle: [0.25, 0.35]}"
# TCN và GCN (ít epoch)
python scripts/train.py --config $CFG --name smoke_tcn
python scripts/train.py --config $CFG --name smoke_gcn --set model.name=gcn train.batch_size=128

for RUN in smoke_rule smoke_tcn smoke_gcn; do
  python scripts/predict.py  --run runs/$RUN --dataset synth --split val
  python scripts/predict.py  --run runs/$RUN --dataset synth --split test
  python scripts/predict.py  --run runs/$RUN --dataset synth_ood --split test
  python scripts/evaluate.py --run runs/$RUN --dataset synth --split val --select
  python scripts/evaluate.py --run runs/$RUN --dataset synth --split test
  python scripts/evaluate.py --run runs/$RUN --dataset synth_ood --split test
done

python scripts/summarize.py --out results_smoke
echo "Smoke test xong. Xem results_smoke/summary.md và runs/smoke_*/curve_*.png"
