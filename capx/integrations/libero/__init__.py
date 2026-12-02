from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"


@dataclass
class LiberoHandle:
    env: Any
    suite_name: str
    task_id: int
    task_language: str
    init_states: Any

    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.env.seed(seed)
        obs = self.env.reset()
        if self.init_states is not None and len(self.init_states):
            # Benchmark trial IDs are one-based. Without a seed, use the first state.
            index = 0 if seed is None else (seed - 1) % len(self.init_states)
            obs = self.env.set_init_state(self.init_states[index])
        return obs, {}

    def step(self, action: list[float]) -> tuple[Any, float, bool, dict[str, Any]]:
        obs, reward, done, info = self.env.step(action)
        return obs, float(reward), bool(done), info


def _extract_language_from_bddl(bddl_path: str) -> str | None:
    try:
        with open(bddl_path, "r") as f:
            content = f.read()
        match = re.search(r"\(:language\s+(.*?)\)", content, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    except Exception as e:
        print(f"Warning: Could not extract language from {bddl_path}: {e}")
    return None


_VENDORED_LIBERO = Path(__file__).resolve().parents[2] / "third_party" / "LIBERO-PRO" / "libero"
_TASK_DATA = Path(__file__).with_name("task_data")


def _resolve_task_file(configured_root: str, data_dir: str, folder: str, filename: str) -> Path:
    relative = Path(folder) / filename
    candidates = (
        Path(configured_root) / relative,
        _VENDORED_LIBERO / "libero" / data_dir / relative,
        _TASK_DATA / data_dir / relative,
    )
    for path in candidates:
        if path.is_file():
            return path
    checked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"LIBERO task file {filename!r} was not found. Checked {checked}")


def load_libero_init_states(task_suite: Any, task_id: int) -> Any:
    """Load initial states for both the simulator and batch planning."""
    try:
        return task_suite.get_task_init_states(task_id)
    except FileNotFoundError:
        import torch
        from libero.utils import get_libero_path

        task = task_suite.get_task(task_id)
        path = _resolve_task_file(
            get_libero_path("init_states"), "init_files", task.problem_folder, task.init_states_file,
        )
        return torch.load(path, weights_only=False)


def load_libero_task(
    suite_name: str,
    task_id: int,
    cam_w: int = 128,
    cam_h: int = 128,
    controller: str = "OSC_POSE",
    horizon: int = 1000,
    control_freq: int = 20,
    camera_depths: bool = True,
) -> LiberoHandle:
    """Load a LIBERO task using OffScreenRenderEnv.

    Reference: https://github.com/Lifelong-Robot-Learning/LIBERO
    """
    import sys

    vendor_root = str(_VENDORED_LIBERO)
    if _VENDORED_LIBERO.is_dir() and vendor_root not in sys.path:
        sys.path.append(vendor_root)
    try:
        from libero import benchmark  # type: ignore[import-not-found]
        from libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
        from libero.utils import get_libero_path  # type: ignore[import-not-found]
    except Exception as e:  # pragma: no cover - optional dependency
        raise ModuleNotFoundError(
            "LIBERO not available; add submodule or run `uv sync --extra libero`."
        ) from e
    # setting help=True will print the available benchmarks
    benchmark_dict = benchmark.get_benchmark_dict(help=False)
    task_suite = benchmark_dict[suite_name]()
    task = task_suite.get_task(task_id)

    bddl_file_path = str(_resolve_task_file(
        get_libero_path("bddl_files"), "bddl_files", task.problem_folder, task.bddl_file,
    ))
    init_states = load_libero_init_states(task_suite, task_id)

    env_args = {
        "bddl_file_name": bddl_file_path,
        "camera_heights": cam_h,
        "camera_widths": cam_w,
        "controller": controller,
        "horizon": horizon,
        "control_freq": control_freq,
        "camera_depths": camera_depths,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)

    # Try to extract language from BDDL file directly
    task_language = _extract_language_from_bddl(bddl_file_path)
    if not task_language:
        task_language = task.language

    handle = LiberoHandle(
        env=env,
        suite_name=suite_name,
        task_id=task_id,
        task_language=task_language,
        init_states=init_states,
    )
    return handle
