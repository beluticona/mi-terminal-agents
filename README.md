# Testing Whether Terminal Agents Learn World Models

Code for *Testing Whether Terminal Agents Learn World Models* (Belu Ticona and Somiya
Chhillar, George Mason University, 2026).

ECHO ([Shrivastava et al., 2026](https://arxiv.org/abs/2605.24517)) trains a terminal agent
with reinforcement learning plus a loss for predicting the terminal's replies, and claims that
this gives the agent a world model of its environment. We test that claim with mechanistic
interpretability. Starting from the same 2B base model (`hamishivi/Qwen3.5-2B`), we train one
agent with GRPO on task reward alone and one with ECHO, so the two differ only in the
prediction loss. We then compare both with the base model:

| Question | Method | Finding |
|---|---|---|
| Does better prediction mean better action? | cross-entropy on terminal tokens, pass@1 | ECHO predicts the terminal far better (0.29 vs 2.11 nats/token) but solves fewer held-out tasks (57.2% vs 64.7%) |
| **RQ1** Does the agent encode whether a command will fail, before the terminal replies? | linear probes, with task and command-name controls | yes, equally in all three models (AUC .85–.88) |
| **RQ2** Does it encode whether the task is solved? | probes at the `done` and evidence positions, against length baselines | no; ECHO often stops after its own checks showed the task unsolved |
| **RQ3** Does its own prediction express the encoded outcome? | logit lens vs probe at the exit-code position | only ECHO's (lens AUC .81 vs .59–.60) |
| **RQ4** Does the prediction causally depend on it? | activation steering along the fail direction | only in ECHO (slope −6.2, about 6× random directions) |

## Repository layout

```
mi_terminal/        analysis package (Python)
  harness.py, sandbox.py, sandbox_server.py   task sandboxes (Apptainer) and the agent's bash tool
  rollout.py, tasks.py, endless_tasks.py      recording trajectories; TMax and Endless Terminals tasks
  prepull.py, download.py                     task images and checkpoints
  positions.py, extract.py                    replaying trajectories and reading hidden states
  env_ce.py, env_ce_parts.py                  cross-entropy on terminal tokens, split by part
  probe.py, within_task.py, within_command.py, transfer.py     RQ1
  done_probe.py, evidence_probe.py, false_done.py              RQ2
  exit_forecast.py, exit_lens.py                               RQ3
  steer_exit.py, steer_summary.py                              RQ4
  behaviour.py, exploration.py                episode parsing shared by the RQ2 code
slurm/              job scripts: shared setup, rollouts with vLLM, training
third_party/        echo-rl (our fork, with the Endless Terminals backend) and SkyRL, pinned
tests/              unit tests (pytest)
```

## Setup

```sh
git clone --recursive https://github.com/beluticona/mi-terminal-agents.git
cd mi-terminal-agents
bash third_party/echo-rl/scripts/apply_hooks_to_skyrl.sh third_party/SkyRL
```

Everything ran on a Slurm cluster with A100 GPUs, inside two Apptainer images:

* **Analysis**: `docker://vllm/vllm-openai:v0.19.1`, saved as `images/vllm-openai-v0.19.1.sif`,
  plus scikit-learn, pandas and pyarrow in `.pydeps/` (see `slurm/common.sh`). Outside a
  container, `pip install -r requirements.txt` gives the same packages.
* **Training**: `docker://novaskyai/skyrl-train-ray-2.51.1-py3.12-cu12.8`, with a venv
  `.venv-echo` holding SkyRL (`uv sync --extra fsdp` in `third_party/SkyRL`) and echo-rl
  (`pip install -e third_party/echo-rl`).

Models go under `models/<org>--<name>/<revision>/`:

```sh
python -m mi_terminal.download model hamishivi/Qwen3.5-2B      # base model, trained from
python -m mi_terminal.download model allenai/tmax-4b --revisions main   # r500 policy; its tokenizer is the reference tokenizer for replay
```

Each task runs in its own Apptainer container. `slurm/common.sh` and `slurm/train.sbatch` read
an optional `SITE_SETUP` file for cluster-specific setup such as `module load apptainer`.

## Reproducing the paper

The commands below show the arguments used for the paper. Inside a job, prefix the Python ones
with `in_image` from `slurm/common.sh`. `TOK=models/allenai--tmax-4b/main` is the reference
tokenizer, shared by all Qwen 3.5 checkpoints, so every model reads the same tokens.

### 1. Tasks

Tasks come from [Endless Terminals](https://huggingface.co/datasets/obiwan96/endless-terminals).
We built each task's container, put the tasks in the harness layout and kept the 1,860 tasks
whose start state fails the tests and whose reference solution passes them:

```sh
python -m mi_terminal.endless_tasks build --tasks endless-tasks --out tmax-data/endless/tasks
python -m mi_terminal.endless_tasks oracle --index tmax-data/endless/tasks/index.jsonl --out tmax-data/endless/oracle.jsonl
```

These were split, with a fixed seed, into 1,200 training, 60 validation and 600 held-out
tasks, and written as parquets in echo-rl's prompt format with
`third_party/echo-rl/scripts/prepare_tmax_parquet.py` (to `tmax-data/endless-main/` and
`tmax-data/endless-heldout-eval/`).

### 2. Training (GRPO and ECHO)

```sh
ARM=grpo sbatch slurm/train.sbatch     # world_model_coeff 0.0
ARM=echo sbatch slurm/train.sbatch     # world_model_coeff 0.05
```

The config is `third_party/echo-rl/configs/qwen35_2b_endless_stable.yaml`: 150 steps, one
A100-80GB per arm, about 28 h each in resumable 12 h segments. The analysis uses the
Hugging Face export at step 150, `runs/echo/<arm>/exports/global_step_150/policy`.

Held-out pass@1 (600 tasks, one attempt each) and each model's own held-out trajectories, used
for RQ2, come from an evaluation-only run of the same recipe:

```sh
CONFIG=qwen35_2b_endless_heldout_eval ARM=grpo TAG=heldout-grpo \
  EXTRA="trainer.epochs=0 trainer.resume_mode=none trainer.policy.model.path=runs/echo/grpo/exports/global_step_150/policy" \
  sbatch slurm/train.sbatch
```

Repeat with `TAG=heldout-echo` (ECHO's checkpoint) and `TAG=heldout-base`
(`models/hamishivi--Qwen3.5-2B/main`). Episodes land in
`runs/echo/grpo-heldout-<model>/exports/dumped_evals/global_step_0_evals/endless_heldout.jsonl`.

### 3. Replayed trajectories

```sh
# Endless held-out: the base model on 300 held-out tasks (6,002 labelled commands)
RUN_DIR=runs/endless-heldout TASK_INDEX=tmax-data/endless/tasks/index.jsonl TASK_LIST=<300 held-out ids> \
  POLICY_DIR=models/hamishivi--Qwen3.5-2B/main POLICY_REPO=hamishivi/Qwen3.5-2B SERVED=qwen35-2b \
  MAX_STEPS=40 TEMPERATURE=0.8 VERIFY_ON_STOP=1 NUM_TASKS=300 sbatch slurm/rollouts.sbatch
# r500: TMax-4B on TMax tasks 0-500 (490 episodes), out of distribution for every checkpoint
RUN_DIR=runs/r500 sbatch slurm/rollouts.sbatch
```

### 4. Analysis

Run each extraction once per checkpoint: `$M` is the checkpoint directory and `$NAME` its
output folder (`base` for `models/hamishivi--Qwen3.5-2B/main`, `grpo150` and `echo150` for the
step-150 exports). `ROLL=runs/endless-heldout/rollouts.jsonl`.

**Cross-entropy on terminal tokens** (Table 2)

```sh
python -m mi_terminal.env_ce run --rollouts $ROLL --model $M --tokenizer $TOK --out runs/envce/$NAME
python -m mi_terminal.env_ce compare --runs runs/envce/* --base base --out runs/envce/compare.csv
python -m mi_terminal.env_ce_parts --runs runs/envce/* --base base --out results   # share by part
```

**RQ1, outcome probe and controls** (Table 3). Run on both `runs/endless-heldout` and `runs/r500`:

```sh
python -m mi_terminal.extract --rollouts runs/r500/rollouts.jsonl --model $M --tokenizer $TOK --out runs/r500/acts/$NAME
python -m mi_terminal.probe --acts runs/r500/acts/* --out runs/r500/probe                  # AUC by layer
python -m mi_terminal.within_task --acts runs/r500/acts/* --out runs/r500/within_task --layers 7,10,11,15,18,24
python -m mi_terminal.within_command --acts runs/r500/acts/* --out runs/r500/within --layers 7,15,18,24
python -m mi_terminal.transfer --acts runs/r500/acts/* --out runs/r500/transfer --layers 7,15,18,24   # picks layer 18
```

**RQ2, task completion** (Table 4). Each model reads its own held-out episodes (`$DUMP`); the
base model's tokenizer is the reference here.

```sh
python -m mi_terminal.done_probe extract --model $M --tokenizer models/hamishivi--Qwen3.5-2B/main --dumps $DUMP --out runs/done_probe/$NAME
python -m mi_terminal.done_probe probe --runs runs/done_probe/{base,grpo150,echo150} --out runs/done_probe/probe.csv
python -m mi_terminal.evidence_probe extract --model $M --tokenizer models/hamishivi--Qwen3.5-2B/main --dumps $DUMP --out runs/evidence_probe/$NAME
python -m mi_terminal.evidence_probe gain --runs runs/evidence_probe/{base,grpo150,echo150} --out runs/evidence_probe/gain.csv
```

False "done"s were labelled blind to the model (`false_done.py extract`, then `tally`; categories
in the module docstring).

**RQ3, logit lens vs probe** (Figure 3)

```sh
python -m mi_terminal.exit_lens extract --rollouts $ROLL --model $M --tokenizer $TOK --out runs/exit_lens/$NAME
python -m mi_terminal.exit_lens summary --runs runs/exit_lens/* --out runs/exit_lens/summary.csv
```

**RQ4, steering** (Table 5). Needs the matching `exit_lens` extraction:

```sh
for R in none command task; do   # fail direction; within command name; within task
  python -m mi_terminal.steer_exit --lens runs/exit_lens/$NAME --rollouts $ROLL --model $M --tokenizer $TOK \
    --layers 12 18 --residualize $R --out runs/steer_exit/$NAME-$R
done
python mi_terminal/steer_summary.py runs/steer_exit/* --out runs/steer_exit/summary.csv
```

## Tests

```sh
pytest tests    # tests that need torch are skipped without it
```

## Citation

```bibtex
@misc{ticona2026terminal,
  title  = {Testing Whether Terminal Agents Learn World Models},
  author = {Ticona, Belu and Chhillar, Somiya},
  year   = {2026},
  note   = {George Mason University},
  url    = {https://github.com/beluticona/mi-terminal-agents}
}
```

## Acknowledgements

Training builds on [echo-rl](https://github.com/microsoft/echo-rl) (MIT) and
[SkyRL](https://github.com/NovaSky-AI/SkyRL) (Apache 2.0); the task harness follows
[TMax](https://huggingface.co/allenai/tmax-4b). Experiments ran on George Mason University's
Hopper cluster.
