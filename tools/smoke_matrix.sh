#!/usr/bin/env bash
# Smoke 6-7: every model x dataset through the real registry, data and GPU (--smoke = 2 train batches).
# Then a real timing run (TIMING_MODEL, default dinov3_sat on burn_scars, 2 epochs) for the lane timing table.
# Output: logs/smoke/<model>_<dataset>.log and env/smoke_$(hostname).md
set -uo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-.venv}/bin/activate"
export GEOCV_DATA=${GEOCV_DATA:-$HOME/data/geocv} HF_HOME=${HF_HOME:-$HOME/hf} TORCH_HOME=${TORCH_HOME:-$HOME/hf/torch}
export GEOCV_MEM_FRAC=${GEOCV_MEM_FRAC:-0.45}
mkdir -p logs/smoke runs/smoke env
OUT=env/smoke_$(hostname).md
{
  echo "# Smoke matrix on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)) $(date -Iminutes)"
  echo; echo "| model | dataset | result | wall_min | peak_mem_gb | params | test_miou(2 batches) |"; echo "|---|---|---|---|---|---|---|"
} > "$OUT"
for m in ${MODELS:-dinov3_sat dinov3_lvd dofa_l terramind_l resnet50 prithvi_300m_tl}; do
  for d in ${DATASETS:-burn_scars flair2}; do
    j=runs/smoke/job_${m}_${d}.json
    cat > "$j" <<EOF
{"job_id":"smoke-${m}-${d}","run_id":"smoke-${m}-${d}","block":"SMOKE","model":"${m}","dataset":"${d}","condition":"clean","level":"clean","seed":1,"noise_seed":1,"overrides":{},"lane":"smoke","priority":0,"depends_on":[],"est_minutes":3,"status":"queued"}
EOF
    echo "[$(date +%H:%M:%S)] $m $d"
    if timeout 1500 python -m geocv.run --job "$j" --out "runs/smoke/out_${m}_${d}" --smoke --force > "logs/smoke/${m}_${d}.log" 2>&1; then
      python - "$m" "$d" "runs/smoke/out_${m}_${d}/metrics.json" "$OUT" <<'PY'
import json,sys; m,d,f,o=sys.argv[1:]; x=json.load(open(f))
open(o,'a').write(f"| {m} | {d} | OK | {x['wall_min']:.2f} | {x['peak_mem_gb']:.1f} | {x['n_params']/1e6:.0f}M | {x['test_miou']:.3f} |\n")
PY
    else
      err=$(grep -m1 -E "Error|error:" "logs/smoke/${m}_${d}.log" | cut -c1-120 | sed 's/|/\\|/g')
      echo "| $m | $d | FAIL: $err | | | | |" >> "$OUT"
    fi
  done
done
echo; cat "$OUT"
# --- timing run: real epochs, GB-2 batch, val every 2nd epoch ---
TM=${TIMING_MODEL:-dinov3_sat}; TD=${TIMING_DATASET:-burn_scars}; TE=${TIMING_EPOCHS:-2}
j=runs/smoke/job_timing_${TM}_${TD}.json
cat > "$j" <<EOF
{"job_id":"timing-${TM}-${TD}","run_id":"timing-${TM}-${TD}","block":"Q0","model":"${TM}","dataset":"${TD}","condition":"clean","level":"clean","seed":1,"noise_seed":1,"overrides":{"max_epochs":${TE}},"lane":"timing","priority":0,"depends_on":[],"est_minutes":30,"status":"queued"}
EOF
echo "[$(date +%H:%M:%S)] timing $TM $TD ${TE} epochs"
timeout 7200 python -m geocv.run --job "$j" --out "runs/smoke/out_timing_${TM}_${TD}" --force > "logs/smoke/timing_${TM}_${TD}.log" 2>&1
echo "exit=$?"; { echo; echo "## Timing: $TM $TD $TE epochs"; grep -E "INFO (epoch|wall|training stopped)" "logs/smoke/timing_${TM}_${TD}.log" | cut -c1-200; } | tee -a "$OUT"
echo "SMOKE_END"
