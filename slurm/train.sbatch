#!/usr/bin/env bash
#SBATCH --job-name=train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x-%j.out
# One arm of the matched GRPO vs ECHO run on Qwen3.5-2B. The two arms differ only in
# world_model_coeff (0.0 for GRPO, 0.05 for ECHO). Resumable: SkyRL restarts from the latest
# checkpoint in $OUTPUT_DIR/ckpts, so chain 12 h segments:
#   ARM=grpo sbatch slurm/train.sbatch
#   sbatch --dependency=afterany:<previous> --export=ALL,ARM=grpo slurm/train.sbatch
#
#   ARM=grpo|echo
#   CONFIG=<name in third_party/echo-rl/configs>   default qwen35_2b_endless_stable
#   EXTRA="..."   further Hydra overrides. Held-out evaluation of a checkpoint:
#     CONFIG=qwen35_2b_endless_heldout_eval TAG=heldout \
#     EXTRA="trainer.epochs=0 trainer.resume_mode=none trainer.policy.model.path=<checkpoint>"
#
# Runs inside the SkyRL image (novaskyai/skyrl-train-ray-2.51.1-py3.12-cu12.8) with a venv at
# .venv-echo that has SkyRL (`uv sync --extra fsdp` in third_party/SkyRL) and echo-rl
# (`pip install -e third_party/echo-rl`) installed. Task containers run on the host behind
# mi_terminal.sandbox_server, which the trainer reaches on localhost, so no container is
# started inside another.
set -euo pipefail
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
[[ -n "${SITE_SETUP:-}" ]] && source "$SITE_SETUP"
IMAGE="${IMAGE:-$PROJECT_ROOT/images/skyrl-train-ray-2.51.1-py3.12-cu12.8.sif}"
[[ -d "${IMAGE%.sif}.sandbox/usr" ]] && IMAGE="${IMAGE%.sif}.sandbox"
ECHO_RL="$PROJECT_ROOT/third_party/echo-rl"
test -d "$PROJECT_ROOT/third_party/SkyRL/echo_rl" || { echo "run third_party/echo-rl/scripts/apply_hooks_to_skyrl.sh third_party/SkyRL first"; exit 1; }

ARM="${ARM:?set ARM=grpo or ARM=echo}"
case "$ARM" in
  grpo) COEFF=0.0 ;;
  echo) COEFF=0.05 ;;
  *) echo "ARM must be grpo or echo"; exit 2 ;;
esac
export OUTPUT_DIR="$PROJECT_ROOT/runs/echo/$ARM${TAG:+-$TAG}" RUN_NAME="qwen35-2b-$ARM${TAG:+-$TAG}" PROJECT_ROOT
mkdir -p "$OUTPUT_DIR" "$PROJECT_ROOT/logs"

# On a MIG slice Slurm sets CUDA_VISIBLE_DEVICES to the slice UUID, which vLLM parses as an int.
if [[ "${CUDA_VISIBLE_DEVICES:-}" == MIG-* ]]; then export CUDA_VISIBLE_DEVICES=0; fi
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-/tmp/$USER-apptainer-${SLURM_JOB_ID:-local}}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/$USER-ray-${SLURM_JOB_ID:-local}}"
mkdir -p "$APPTAINER_TMPDIR" "$RAY_TMPDIR"

# Host-side task sandboxes for echo-rl's tmax_remote environment backend.
SANDBOX_PORT=$((30000 + ${SLURM_JOB_ID:-0} % 20000))
export TMAX_SANDBOX_URL="http://127.0.0.1:$SANDBOX_PORT"
(
  cd "$PROJECT_ROOT" && exec "${HOST_PYTHON:-python3}" -m mi_terminal.sandbox_server --port "$SANDBOX_PORT" \
    --sif-dir "$PROJECT_ROOT/images/tasks"
) > "$OUTPUT_DIR/sandbox-server-${SLURM_JOB_ID:-local}.log" 2>&1 &
SANDBOX_PID=$!
for _ in $(seq 1 60); do curl -sf "$TMAX_SANDBOX_URL/health" >/dev/null && break; sleep 2; done
curl -sf "$TMAX_SANDBOX_URL/health" >/dev/null || { echo "sandbox server did not start"; cat "$OUTPUT_DIR"/sandbox-server-*.log; exit 1; }
trap 'kill $SANDBOX_PID 2>/dev/null || true; rm -rf "$APPTAINER_TMPDIR"' EXIT

# Run from echo-rl/, not SkyRL/: apply_hooks_to_skyrl.sh leaves a copy of echo_rl inside
# SkyRL that would win the import from there. Forward the pre-timeout signal so the trainer
# stops between steps; the next segment resumes from the last checkpoint.
# The bind variables are unset because a cluster-wide APPTAINER_BIND of /home hides the
# image's /home/ray, where its Python lives.
trap 'echo "USR1: time limit near"; kill -TERM "$CHILD" 2>/dev/null' USR1
env -u APPTAINER_BIND -u APPTAINER_BINDPATH -u SINGULARITY_BIND -u SINGULARITY_BINDPATH \
  apptainer exec --nv \
    --bind "$PROJECT_ROOT:$PROJECT_ROOT" \
    --env "PATH=/home/ray/anaconda3/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin" \
    --env "PROJECT_ROOT=$PROJECT_ROOT,OUTPUT_DIR=$OUTPUT_DIR,RUN_NAME=$RUN_NAME,RAY_TMPDIR=$RAY_TMPDIR,TMAX_SANDBOX_URL=$TMAX_SANDBOX_URL" \
    --pwd "$ECHO_RL" "$IMAGE" \
    "$PROJECT_ROOT/.venv-echo/bin/python" -m echo_rl.terminal_agent.entrypoint \
      --config "$ECHO_RL/configs/${CONFIG:-qwen35_2b_endless_stable}.yaml" \
      trainer.algorithm.world_model_coeff="$COEFF" ${EXTRA:-} &
CHILD=$!
wait "$CHILD"
