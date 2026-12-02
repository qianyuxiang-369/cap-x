"""Run the S3/Plain M4 Cube Stack comparison from a repository checkout."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import io
import json
import multiprocessing
import os
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests
from PIL import Image

from capx.envs import runner, trial
from capx.envs.configs.instantiate import instantiate
from capx.envs.launch import LaunchArgs
from capx.utils.launch_utils import _load_config, _validate_vdm_feedback

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "S3": "franka_robosuite_cube_stack_reduced_api",
    "M4": "franka_robosuite_cube_stack_multiturn_vdm_reduced_api",
}
MODEL = "deepseek-v4.1-flash-1017"
ENDPOINT = "https://token-plan-cn-east-1.pyromind-asia.cn/v1/chat/completions"
MAX_TOKENS = 65536


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def trial_config(group, directory):
    path = ROOT / "env_configs" / "cube_stack" / (CONFIGS[group] + ".yaml")
    args = LaunchArgs(
        config_path=str(path), model=MODEL, server_url=ENDPOINT,
        visual_differencing_model=MODEL, visual_differencing_model_server_url=ENDPOINT,
        output_dir=str(directory), max_tokens=MAX_TOKENS, reasoning_effort="low",
        use_img_differencing=group == "M4", use_visual_feedback=False,
        use_video_differencing=False, use_parallel_ensemble=False, use_oracle_code=False,
    )
    factory, config, services = _load_config(args)
    return args, factory, config, services


def reset_scene(env, seed, options=None):
    backend = env.low_level_env.robosuite_env
    # Update the existing RNG so samplers retaining the reference see the new state.
    backend.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
    np.random.seed(seed)
    obs, info = env.reset(seed=seed, options=options or {"trial": seed})
    state = np.concatenate((backend.sim.data.qpos, backend.sim.data.qvel))
    return obs, info, hashlib.sha256(state.tobytes()).hexdigest()


def jpeg_data_url(url):
    header, data = url.split(",", 1)
    if not header.startswith("data:image/") or not header.endswith(";base64"):
        raise ValueError("Expected an inline image")
    with Image.open(io.BytesIO(base64.b64decode(data))) as image:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "JPEG", quality=90, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def request_payload(messages):
    converted = [
        {
            **message,
            "content": [
                {**part, "image_url": {**part["image_url"], "url": jpeg_data_url(part["image_url"]["url"])}}
                if part.get("type") == "image_url" else part
                for part in message["content"]
            ] if isinstance(message["content"], list) else message["content"],
        }
        for message in messages
    ]
    images = sum(
        part.get("type") == "image_url"
        for message in converted if isinstance(message["content"], list)
        for part in message["content"]
    )
    return {
        "model": MODEL, "max_tokens": MAX_TOKENS, "temperature": 1.0,
        "reasoning_effort": "low", "thinking": {"type": "enabled"}, "messages": converted,
    }, images


def query(directory, offline, messages, *, attempts=2):
    payload, images = request_payload(messages)
    for attempt in range(1, attempts + 1):
        event = {key: value for key, value in payload.items() if key != "messages"}
        event.update(images=images, attempt=attempt, offline=offline is not None)
        started = time.monotonic()
        try:
            if offline is not None:
                content = offline(messages, images)
                choice = {"message": {"content": content}, "finish_reason": "stop"}
                usage = {}
            else:
                response = requests.post(
                    ENDPOINT, json=payload, timeout=(10, 300),
                    headers={"Authorization": "Bearer " + os.environ["PYROMIND_API_KEY"]},
                )
                event["http"] = response.status_code
                response.raise_for_status()
                data = response.json()
                choice = (data.get("choices") or [{}])[0]
                usage = data.get("usage") or {}
            message = choice.get("message") or {}
            content = message.get("content") or ""
            finish = choice.get("finish_reason")
            event.update(
                finish_reason=finish, usage=usage, has_content=bool(content.strip()),
                vdm_usable=bool(_validate_vdm_feedback(content)) if images else None,
            )
            if images:
                event["visual_reply"] = content
            if finish != "length" and content.strip():
                return {"content": content, "reasoning": message.get("reasoning_content")}
        except (requests.RequestException, ValueError) as exc:
            event["error"] = type(exc).__name__
            raise
        finally:
            event["seconds"] = round(time.monotonic() - started, 3)
            with (directory / "requests.jsonl").open("a") as log:
                log.write(json.dumps(event) + "\n")
    raise requests.RequestException(f"Empty or truncated response after {attempts} attempt(s)")


def checkpoint(directory, group, seed):
    return directory / "results" / group / f"{seed:02}.json"


def run_trial(directory, group, seed, expected, offline):
    import tempfile

    attempts = directory / "attempts" / group / f"{seed:02}"
    attempts.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(dir=attempts))
    (attempt / "requests.jsonl").touch()
    args, factory, config, _ = trial_config(group, attempt)
    env = instantiate(factory)
    backend = env.low_level_env.robosuite_env
    turns = []
    original_reset, original_step = env.reset, env.step

    def reset(*, seed, options):
        with patch.object(env, "reset", original_reset):
            obs, info, digest = reset_scene(env, seed, options)
        if digest != expected:
            raise RuntimeError(f"Reset state changed for {group} seed {seed}")
        return obs, info

    def step(code):
        obs, reward, terminated, truncated, info = original_step(code)
        previous_steps = turns[-1]["simulation_steps"] if turns else 0
        turns.append({
            "steps_this_round": backend.timestep - previous_steps,
            "reward": float(reward), "task_completed": bool(info.get("task_completed")),
            "sandbox_rc": int(info["sandbox_rc"]), "simulation_steps": backend.timestep,
        })
        return obs, reward, terminated, truncated, info

    def canned_reply(messages, images):
        if images:
            return "The scene contains two cubes."
        if "EXACTLY ONE" in str(messages[-1]["content"]):
            return "Continuing.\n```python\npass\n```" if len(turns) == 1 else "FINISH"
        return "pass"

    started = time.monotonic()
    record = {
        "group": group, "seed": seed, "initial_state_sha256": expected,
        "turns": turns, "attempt": str(attempt.relative_to(directory)),
    }
    try:
        with (
            patch.object(env, "reset", reset),
            patch.object(env, "step", step),
            patch.object(
                trial, "_query_model",
                lambda _args, prompt: query(attempt, canned_reply if offline else None, prompt),
            ),
            patch.object(trial, "VLM_MODELS", [*trial.VLM_MODELS, MODEL]),
        ):
            outcome = runner._run_single_trial_with_timeout(
                env, seed, args, config, env.cfg.multi_turn_prompt, runner.TRIAL_TIMEOUT_SECONDS,
            )
        if re.match(r"Trial \d+ timed out", outcome.log):
            reason = "timeout"
        elif outcome.task_completed:
            reason = "task_completed"
        elif turns and turns[-1]["simulation_steps"] >= backend.horizon:
            reason = "simulation_horizon"
        elif outcome.decision_format_error:
            reason = "decision_format_error"
        elif outcome.num_finishes:
            reason = "finish_on_failure"
        elif len(turns) >= trial.MULTITURN_LIMIT + 1:
            reason = "round_limit"
        else:
            reason = "unsuccessful"
        record["format_fallback_count"] = outcome.format_fallback_count
    except requests.RequestException as exc:
        reason = "timeout" if isinstance(exc, requests.Timeout) else "service_error"
        record["error"] = type(exc).__name__
    finally:
        backend.close()
    record.update(stop_reason=reason, success=reason == "task_completed", seconds=round(time.monotonic() - started, 3))
    save_json(checkpoint(directory, group, seed), record)
    return record


def verify_pairs(seeds, directory):
    by_group = {}
    prompts = {}
    for group in CONFIGS:
        _, factory, _, _ = trial_config(group, directory)
        env = instantiate(factory)
        try:
            prompt_hashes = {}
            hashes = {}
            if env.cfg.privileged or env.low_level_env.robosuite_env.horizon != 1500:
                raise RuntimeError(f"{group} has an unexpected observation or horizon configuration")
            for seed in seeds:
                obs, _, hashes[str(seed)] = reset_scene(env, seed)
                prompt = obs["full_prompt"]
                if "point_prompt_molmo" in str(prompt):
                    raise RuntimeError("The configured API exposes Molmo")
                prompt_hashes[str(seed)] = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
            prompts[group] = prompt_hashes
            by_group[group] = hashes
        finally:
            env.low_level_env.robosuite_env.close()
    if by_group["S3"] != by_group["M4"] or prompts["S3"] != prompts["M4"]:
        raise RuntimeError("S3 and M4 differ in the initial simulation state or base prompt")
    return by_group


def summarize(directory, seeds):
    groups = {}
    paired = {}
    for group in CONFIGS:
        rows = {}
        for seed in seeds:
            path = checkpoint(directory, group, seed)
            if path.is_file():
                rows[seed] = json.loads(path.read_text())
        paired[group] = rows
        first = [row for row in rows.values() if row["turns"] and row["turns"][0]["task_completed"]]
        failed_first = [row for row in rows.values() if row["turns"] and not row["turns"][0]["task_completed"]]
        calls = [
            json.loads(line)
            for row in rows.values()
            for line in (directory / row["attempt"] / "requests.jsonl").read_text().splitlines()
        ]
        turns = [turn for row in rows.values() for turn in row["turns"]]
        usages = [call.get("usage", {}) for call in calls]
        reasoning = [
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", usage.get("reasoning_tokens"))
            for usage in usages
        ]
        reported_reasoning = sum(value for value in reasoning if value is not None)
        reported_completion = sum(
            usage.get("completion_tokens") or 0
            for usage, value in zip(usages, reasoning) if value is not None
        )
        groups[group] = {
            "trials": len(rows), "successes": sum(row["success"] for row in rows.values()),
            "executed_first_round": len(first) + len(failed_first),
            "first_round_successes": len(first), "first_round_failures": len(failed_first),
            "rescued": sum(row["success"] for row in failed_first),
            "succeeded_then_failed": sum(
                any(turn["task_completed"] for turn in row["turns"][:-1])
                and not row["turns"][-1]["task_completed"] for row in rows.values() if row["turns"]
            ),
            "stop_reasons": dict(Counter(row["stop_reason"] for row in rows.values())),
            "format_fallback_count": sum(row.get("format_fallback_count", 0) for row in rows.values()),
            "rounds": len(turns),
            "error_free_rounds": sum(turn["sandbox_rc"] == 0 for turn in turns),
            "executable_trials": sum(
                bool(row["turns"]) and all(turn["sandbox_rc"] == 0 for turn in row["turns"])
                for row in rows.values()
            ),
            "mean_rounds": len(turns) / len(rows) if rows else None,
            "mean_seconds": sum(row["seconds"] for row in rows.values()) / len(rows) if rows else None,
            "model_calls": len(calls),
            "truncated_responses": sum(call.get("finish_reason") == "length" for call in calls),
            "reasoning_tokens": reported_reasoning if any(value is not None for value in reasoning) else None,
            "reasoning_share_of_completion": reported_reasoning / reported_completion if reported_completion else None,
            "calls_reporting_reasoning": sum(value is not None for value in reasoning),
            "total_tokens": sum(usage.get("total_tokens") or 0 for usage in usages),
            "invalid_visual_replies": sum(call.get("vdm_usable") is False for call in calls),
        }
    both = paired["M4"].keys() & paired["S3"].keys()
    table = {str(seed): {group: paired[group][seed]["success"] for group in CONFIGS} for seed in sorted(both)}
    save_json(directory / "metrics.json", {"groups": groups, "paired_outcomes": table})


def run_batch(args):
    seeds = list(range(1, args.seeds + 1))
    services = trial_config("M4", args.output)[-1]
    if services != trial_config("S3", args.output)[-1]:
        raise RuntimeError("S3 and M4 select different perception services")
    protocol = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "offline": not args.live, "workers": args.workers, "groups": CONFIGS, "seeds": seeds,
        "code_model": MODEL, "vdm": MODEL, "endpoint": ENDPOINT,
        "max_tokens": MAX_TOKENS, "reasoning_effort": "low", "jpeg_quality": 90,
        "horizon": 1500, "max_rounds": trial.MULTITURN_LIMIT + 1,
    }
    if args.live and subprocess.check_output(["git", "status", "--porcelain"], text=True):
        raise SystemExit("Commit tracked and untracked changes before recording live results.")
    path = args.output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise SystemExit("This directory belongs to another evaluation protocol.")
    save_json(path, protocol)
    paired = verify_pairs(seeds, args.output)
    hash_path = args.output / "scene_hashes.json"
    if hash_path.exists() and json.loads(hash_path.read_text()) != paired:
        raise SystemExit("Initial simulator state changed since the previous run.")
    save_json(hash_path, paired)

    pending = [
        (group, seed, paired[group][str(seed)])
        for seed in seeds for group in CONFIGS if not checkpoint(args.output, group, seed).exists()
    ]
    if not pending:
        summarize(args.output, seeds)
        return
    servers = runner._start_api_servers(services, wait_timeout=420) if args.live else []
    try:
        if args.live:
            for service in services:
                requests.get(
                    f"http://{service['host']}:{service['port']}/openapi.json", timeout=10,
                ).raise_for_status()
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [
                pool.submit(run_trial, args.output, group, seed, digest, not args.live)
                for group, seed, digest in pending
            ]
            for job in as_completed(jobs):
                row = job.result()
                summarize(args.output, seeds)
                print(f"{row['group']} seed={row['seed']} {row['stop_reason']}", flush=True)
    finally:
        runner._stop_api_servers(servers)


def probe(directory):
    parts = [{"type": "text", "text": (
        "Name the colors of the two images in order. Reply in a short sentence."
    )}]
    for color in ("red", "blue"):
        buffer = io.BytesIO()
        Image.new("RGB", (96, 96), color).save(buffer, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": url}})
    response = query(directory, None, [{"role": "user", "content": parts}], attempts=1)
    content = _validate_vdm_feedback(response["content"])
    correct_order = content and re.search(r"\bred\b.*\bblue\b", content, re.IGNORECASE | re.DOTALL)
    save_json(directory / "probe.json", {"passed": bool(correct_order), "content": response["content"]})
    if not correct_order:
        raise SystemExit("Double-image probe did not describe both images in order.")
    print(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Send real Pyromind requests and run local services.")
    mode.add_argument("--probe", action="store_true", help="Send one real two-image request without simulation.")
    args = parser.parse_args()
    args.seeds = args.seeds if args.seeds is not None else (10 if args.live else 1)
    if args.seeds < 1 or args.workers < 1:
        parser.error("--seeds and --workers must be positive")
    if (args.live or args.probe) and not os.environ.get("PYROMIND_API_KEY"):
        parser.error("set PYROMIND_API_KEY for --live or --probe")
    args.output = args.output.resolve()
    os.chdir(ROOT)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.probe:
            probe(args.output)
        else:
            run_batch(args)


if __name__ == "__main__":
    main()
