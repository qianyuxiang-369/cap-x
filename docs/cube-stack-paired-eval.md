# Paired Cube Stack evaluation

Use this branch to compare S3 and Plain M4 with the non-privileged Robosuite
environment and the same reduced API and base prompt. Both groups use NoMolmo.
S3 executes one generated program. Plain M4 adds initial-scene and per-turn visual
feedback and can execute up to 11 programs. Each trial has a 1,500-step horizon.
Both code and visual requests go to Pyromind using
`deepseek-v4.1-flash-1017`, a 65,536-token output limit and requested reasoning
effort `low`. Image attachments use JPEG quality 90 at the rendered resolution.

Set up Python 3.10, initialize the Git submodules and install Robosuite and the
grasp-planning extra from the checkout. For a live run, prepare SAM3 and
Contact-GraspNet weights as described in [Development](development.md). The
YAML configurations select SAM3, Contact-GraspNet and PyRoKi on ports 8114–8116.

```bash
git submodule update --init --recursive
uv sync --locked --extra robosuite --extra contactgraspnet
```

Run a local smoke test with real simulation and canned model responses.

```bash
MUJOCO_GL=egl uv run --no-sync python -m scripts.cube_stack_paired_eval \
  --output outputs/cube_stack_paired_smoke --workers 2
```

Set `PYROMIND_API_KEY` through your environment before requesting live inference.
Check that the endpoint returns an ordered description of two synthetic images,
then run the pilot on ten paired seeds. Use a separate directory for each command.

```bash
uv run --no-sync python -m scripts.cube_stack_paired_eval \
  --probe --output outputs/pyromind_two_image_probe

MUJOCO_GL=egl uv run --no-sync python -m scripts.cube_stack_paired_eval \
  --live --seeds 10 --workers 4 --output outputs/cube_stack_paired_pilot
```

For an interrupted batch, rerun the same command at the same commit. The driver
checks the protocol and initial simulator state hashes before dispatch, then
skips existing group/seed checkpoints. A completed trial with a timeout or
service error counts as an outcome and is kept. Review `scene_hashes.json`,
`results/<group>/<seed>.json`, per-attempt `requests.jsonl` and `metrics.json`
for pairings, per-turn outcomes and step counts, termination reasons, and provider
usage. Reasoning share is reported over completion tokens for calls where the
provider returned reasoning usage. The driver uses token reporting from the
provider and does not calculate billing.
