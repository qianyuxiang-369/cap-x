from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from capx.envs import trial
from capx.utils.launch_utils import (
    _build_multi_turn_decision_prompt,
    _get_vdm_task_context,
    _validate_vdm_feedback,
)


@pytest.mark.parametrize(
    "code_instruction",
    [
        "Write ONLY executable Python code (no code fences). Import numpy if needed.",
        "You may write python code comments for reasoning but ONLY write the "
        "executable Python code and do not write it in code fences.",
    ],
)
def test_vdm_context_keeps_task_and_api_reference(code_instruction):
    task = "Goal: stack the red cube on the green cube.\nRelease it gently."
    api_reference = "\nAPIs:\nopen_gripper(): release the held object.\n"
    prompt = f"{task}\n{code_instruction}{api_reference}"

    assert _get_vdm_task_context(prompt) == f"{task}\n{api_reference}"


def test_vdm_context_keeps_custom_prompt_without_code_instruction():
    prompt = "Stack the cubes.\n\nOnly move the red cube."
    assert _get_vdm_task_context(prompt) == prompt


def test_cli_uses_filtered_context_without_changing_the_code_prompt(monkeypatch):
    task = "Goal: open the drawer."
    prompt = f"{task}\nWrite ONLY executable Python code (no code fences)."
    obs = {"full_prompt": [{"role": "user", "content": [{"type": "text", "text": prompt}]}]}
    env = SimpleNamespace(render=lambda: None)
    model = next(iter(trial.VLM_MODELS))
    args = SimpleNamespace(model=model, debug=False)
    query = Mock(side_effect=[
        {"content": "The drawer is closed."},
        {"content": "The drawer is now open."},
    ])
    monkeypatch.setattr(trial, "_get_visual_feedback", lambda env: ("initial-frame", None))
    monkeypatch.setattr(trial, "_query_model", query)

    _, frames, context = trial._capture_initial_visual_feedback(
        env, obs, {"use_visual_feedback": False, "use_img_differencing": True}, args, args,
    )
    trial._get_visual_differencing_feedback(args, context, [*frames, "current-frame"])
    assert query.call_count == 2
    for call in query.call_args_list:
        vdm_prompt = call.args[1]
        assert vdm_prompt[-1]["content"][0]["text"].strip() == task

    code_prompt = obs["full_prompt"][0]["content"][0]["text"]
    assert code_prompt == (
        f"{prompt}\n\nThe initial state of the environment is described as follows:\n"
        "The drawer is closed."
    )


@pytest.mark.parametrize("description", [
    "The drawer is closed.",
    "Done",
    "- The red cube moved.\n- The gripper is open.",
])
def test_vdm_accepts_scene_text(description):
    assert _validate_vdm_feedback(description) == description


def test_vdm_rejects_python_code_fence():
    assert _validate_vdm_feedback("Proposed fix:\n```python\nopen_gripper()\n```") is None


def test_cli_never_forwards_archived_vdm_python_to_coder(monkeypatch):
    # Opening lines from the archived Cube Stack seed 7 VDM reply.
    reply = (
        'import numpy as np\n\n'
        'obs = get_observation()\n'
        'rgb = obs["robot0_robotview"]["images"]["rgb"]\n'
    )
    obs = {"full_prompt": [{"role": "user", "content": [{"type": "text", "text": "Stack the cubes."}]}]}
    args = SimpleNamespace(model=next(iter(trial.VLM_MODELS)), debug=False)
    env = SimpleNamespace(render=lambda: None)
    monkeypatch.setattr(trial, "_get_visual_feedback", lambda env: ("first-frame", None))
    monkeypatch.setattr(trial, "_query_model", lambda *args: {"content": reply})

    _, frames, context = trial._capture_initial_visual_feedback(
        env, obs, {"use_visual_feedback": False, "use_img_differencing": True}, args, args,
    )
    assert obs["full_prompt"][-1]["content"][0]["text"] == "Stack the cubes."
    changes = trial._get_visual_differencing_feedback(args, context, [*frames, "second-frame"])
    assert changes is None
    prompt = _build_multi_turn_decision_prompt(obs, "Review the execution.", None, changes)
    assert "import numpy" not in str(prompt)
