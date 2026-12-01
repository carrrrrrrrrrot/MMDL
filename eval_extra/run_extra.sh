#!/bin/bash
# MMMU test / MMMU-Pro 평가 실행기. scripts/run_mmmu_eval.sh (v1.2) 의 vllm 분기와 같은 lmms-eval 명령·model_args 를 쓰고 task 만 바꾼다.
# (v1.2 스크립트는 validation parquet 30개만 받으므로 따로 둔다. 채점 코드는 eval_tasks/mmmu_mmdl/mmdl_utils.py 를 그대로 쓴다.)
#
#   PYTHON=$(which python) bash eval_extra/run_extra.sh --bench test|pro10|pro4 --data_root <DIR> \
#       --model_path <MODEL> --run_name <이름> [--output_path results/runs] [--seed 3407] [--limit N] [--vllm_batch 2048]
#
# 환경 변수 MMMU_PRO_SUBSET: pro10/pro4 에서 쓸 문항 (보고한 결과는 test_only = MMMU val 과 겹치는 문항을 뺀 1,153문항. 기본값도 test_only)
set -euo pipefail
E="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$E/.." && pwd)"
PYTHON="${PYTHON:-python}"; OUT="${REPO_ROOT}/results/runs"
BENCH=""; DATA=""; SEED=3407; LIMIT=""; VLLM_BATCH=2048; MODEL_PATH=""; RUN_NAME=""
while [[ $# -gt 0 ]]; do case "$1" in
  --bench) BENCH="$2"; shift 2;; --data_root) DATA="$2"; shift 2;; --model_path) MODEL_PATH="$2"; shift 2;;
  --run_name) RUN_NAME="$2"; shift 2;; --output_path) OUT="$2"; shift 2;; --seed) SEED="$2"; shift 2;;
  --limit) LIMIT="$2"; shift 2;; --vllm_batch) VLLM_BATCH="$2"; shift 2;; *) echo "알 수 없는 인자: $1" >&2; exit 1;; esac; done
[[ -n "$DATA" && -n "$MODEL_PATH" && -n "$RUN_NAME" ]] || { sed -n '2,9p' "$0"; exit 1; }
DATA="$(cd "$DATA" && pwd)"
case "$BENCH" in
  test)  TASK=mmmu_test_mmdl;     TMPL="$E/mmmu_test/$TASK.yaml.tmpl"; KEY=__MMMU_DATA_ROOT__ ;;
  pro10) TASK=mmmu_pro_std_mmdl;  TMPL="$E/mmmu_pro/$TASK.yaml.tmpl";  KEY=__PRO_DATA_ROOT__ ;;
  pro4)  TASK=mmmu_pro_std4_mmdl; TMPL="$E/mmmu_pro/$TASK.yaml.tmpl";  KEY=__PRO_DATA_ROOT__ ;;
  *) echo "--bench 는 test, pro10, pro4 중 하나" >&2; exit 1 ;;
esac
RUN_DIR="$OUT/$RUN_NAME/seed_$SEED"; [[ -e "$RUN_DIR" ]] && { echo "이미 있음: $RUN_DIR" >&2; exit 1; }
mkdir -p "$RUN_DIR/task"
sed "s#${KEY}#${DATA}#g" "$TMPL" > "$RUN_DIR/task/$TASK.yaml"
cp "$REPO_ROOT/eval_tasks/mmmu_mmdl/mmdl_utils.py" "$RUN_DIR/task/"
if [[ "$BENCH" != test ]]; then cp "$E/mmmu_pro/mmmu_pro_mmdl_utils.py" "$RUN_DIR/task/"; export MMMU_PRO_SUBSET="${MMMU_PRO_SUBSET:-test_only}"; fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
CMD=("$PYTHON" -m accelerate.commands.launch --num_processes=1 --main_process_port="${MAIN_PROCESS_PORT:-12346}" -m lmms_eval
  --model vllm --model_args "model=${MODEL_PATH},is_qwen3_vl=True,gpu_memory_utilization=0.85,max_model_len=40960,limit_mm_per_prompt={\"image\":7},mm_processor_kwargs={\"min_pixels\":4096,\"max_pixels\":16777216}"
  --gen_kwargs "seed=${SEED}" --tasks "$TASK" --include_path "$RUN_DIR/task"
  --batch_size "$VLLM_BATCH" --seed "$SEED" --output_path "$RUN_DIR" --log_samples)
[[ -n "$LIMIT" ]] && CMD+=(--limit "$LIMIT")
{ echo "date: $(date -Iseconds)"; echo "repo_commit: $(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"; echo "bench: $BENCH"
  echo "model_path: $MODEL_PATH"; echo "data_root: $DATA"; echo "limit: ${LIMIT:-none}"; echo "subset: ${MMMU_PRO_SUBSET:-all}"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"; echo "command: ${CMD[*]}"; } > "$RUN_DIR/run_meta.txt"
set +e; "${CMD[@]}" 2>&1 | tee "$RUN_DIR/stdout.log"; ST=${PIPESTATUS[0]}; set -e
if [[ $ST -eq 0 ]] && ! ls "$RUN_DIR"/*/*_results.json >/dev/null 2>&1; then ST=1; fi
echo "exit_status: $ST" >> "$RUN_DIR/run_meta.txt"; exit "$ST"
