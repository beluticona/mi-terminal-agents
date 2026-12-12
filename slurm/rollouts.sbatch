#!/usr/bin/env bash
#SBATCH --job-name=rollouts
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
# Record trajectories to replay: a policy served by vLLM acts in the task sandboxes.
# Appends to $RUN_DIR/rollouts.jsonl and resumes where a previous run stopped.
#
# r500 (TMax-4B on TMax tasks 0-500; convert the task images first with mi_terminal.prepull):
#   RUN_DIR=runs/r500 sbatch slurm/rollouts.sbatch
# Endless held-out (the 2B base model on 300 held-out Endless Terminals tasks):
#   RUN_DIR=runs/endless-heldout TASK_INDEX=tmax-data/endless/tasks/index.jsonl TASK_LIST=<ids> \
#   POLICY_DIR=models/hamishivi--Qwen3.5-2B/main POLICY_REPO=hamishivi/Qwen3.5-2B SERVED=qwen35-2b \
#   MAX_STEPS=40 TEMPERATURE=0.8 VERIFY_ON_STOP=1 NUM_TASKS=300 sbatch slurm/rollouts.sbatch
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/common.sh"

POLICY_REVISION="${POLICY_REVISION:-main}"
POLICY_DIR="${POLICY_DIR:-$PROJECT_ROOT/models/allenai--tmax-4b/$POLICY_REVISION}"
POLICY_REPO="${POLICY_REPO:-allenai/tmax-4b}"
SERVED="${SERVED:-tmax-4b}"
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))
# TMax's own RL run: 2048 prompt + 65536 tokens for the whole multi-turn response.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-67584}"
test -s "$POLICY_DIR/config.json"
mkdir -p "$RUN_DIR"

ROLLOUT_ARGS=(--index "$TASK_INDEX" --out "$RUN_DIR/rollouts.jsonl"
  --base-url "http://127.0.0.1:$PORT" --model "$SERVED"
  --policy-repo "$POLICY_REPO" --policy-revision "$POLICY_REVISION"
  --max-steps "${MAX_STEPS:-64}" --temperature "${TEMPERATURE:-1.0}"
  ${VERIFY_ON_STOP:+--verify-on-stop}
  --num-tasks "${NUM_TASKS:-500}" --episodes-per-task "${EPISODES_PER_TASK:-1}"
  ${TASK_LIST:+--task-list "$TASK_LIST"}
  --concurrency "${CONCURRENCY:-8}" --max-tokens "${MAX_TOKENS_PER_TURN:-16384}"
  --sif-dir "$PROJECT_ROOT/images/tasks")

# One rollout per output file: a second copy of this job leaves instead of starting vLLM.
exec 9>"$RUN_DIR/rollouts.jsonl.lock"
if ! flock -n 9; then echo "another rollout holds $RUN_DIR/rollouts.jsonl; leaving"; exit 0; fi
export MIT_ROLLOUT_LOCK_HELD=1

PLAN=$(host_python -m mi_terminal.rollout "${ROLLOUT_ARGS[@]}" --plan-only)
echo "$PLAN"
if grep -qx 'todo=0' <<<"$PLAN"; then echo "nothing left to roll out"; exit 0; fi

# On a MIG slice Slurm sets CUDA_VISIBLE_DEVICES to the slice UUID, which vLLM parses as an int.
if [[ "${CUDA_VISIBLE_DEVICES:-}" == MIG-* ]]; then export CUDA_VISIBLE_DEVICES=0; fi
# The checkpoints carry only the language weights of the multimodal Qwen 3.5.
in_image vllm serve "$POLICY_DIR" --served-model-name "$SERVED" \
  --language-model-only \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90 \
  --host 127.0.0.1 --port "$PORT" > "$RUN_DIR/vllm-${SLURM_JOB_ID:-local}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 420); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited; see $RUN_DIR/vllm-${SLURM_JOB_ID:-local}.log"; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "vLLM did not come up in 35 min"; exit 1; }

host_python -m mi_terminal.rollout "${ROLLOUT_ARGS[@]}"
