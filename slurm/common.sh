# shellcheck shell=bash
# Sourced by the job scripts. Not a job script.
#
# Analysis runs inside the vLLM image (vllm/vllm-openai:v0.19.1), which has a vLLM and
# transformers recent enough for Qwen 3.5. scikit-learn and pandas go in .pydeps/:
#   apptainer exec images/vllm-openai-v0.19.1.sif pip install --target .pydeps scikit-learn pandas pyarrow
#
# Site-specific setup (module loads, cache locations) goes in a file named by SITE_SETUP,
# e.g. SITE_SETUP=slurm/site.sh containing `module load apptainer`.

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJECT_ROOT"
[[ -n "${SITE_SETUP:-}" ]] && source "$SITE_SETUP"

VLLM_IMAGE="${VLLM_IMAGE:-$PROJECT_ROOT/images/vllm-openai-v0.19.1.sif}"
# Without squashfuse every `apptainer exec x.sif` unpacks the whole image first. An unpacked
# copy (`apptainer build --sandbox images/vllm-openai-v0.19.1.sandbox <sif>`) starts in seconds.
[[ -d "${VLLM_IMAGE%.sif}.sandbox/usr" ]] && VLLM_IMAGE="${VLLM_IMAGE%.sif}.sandbox"
PYDEPS="$PROJECT_ROOT/.pydeps"

CACHE_DIR="${CACHE_DIR:-$PROJECT_ROOT/.cache}"
export HF_HOME="${HF_HOME:-$CACHE_DIR/huggingface}"
# Apptainer unpacks images to APPTAINER_TMPDIR on every start: keep it on node-local disk.
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-/tmp/$USER-apptainer-${SLURM_JOB_ID:-local}}"
# Triton's kernel cache on a network file system breaks when array tasks compile at once.
export TRITON_CACHE_DIR="/tmp/$USER-triton-${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
mkdir -p "$HF_HOME" "$APPTAINER_TMPDIR" "$TRITON_CACHE_DIR"

# Python inside the vLLM image, with the project and .pydeps importable.
in_image() {
  apptainer exec --nv \
    --bind "$PROJECT_ROOT:$PROJECT_ROOT" \
    ${EXTRA_BIND:+--bind "$EXTRA_BIND"} \
    --pwd "$PROJECT_ROOT" \
    --env "PYTHONPATH=$PROJECT_ROOT:$PYDEPS,HF_HOME=$HF_HOME,TRITON_CACHE_DIR=$TRITON_CACHE_DIR" \
    "$VLLM_IMAGE" "$@"
}

# Python on the host, for the code that starts task containers itself (the rollout
# driver and the sandbox server). Standard library only, Python >= 3.8.
host_python() { "${HOST_PYTHON:-python3}" "$@"; }

TASK_INDEX="${TASK_INDEX:-$PROJECT_ROOT/datasets/tmax-15k-open-instruct/tasks_index.jsonl}"
RUN_DIR="${RUN_DIR:-$PROJECT_ROOT/runs}"
MANIFEST="$PROJECT_ROOT/models/manifest.jsonl"
