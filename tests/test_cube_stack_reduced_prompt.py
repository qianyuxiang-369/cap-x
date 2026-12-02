import ast
import builtins
import doctest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from capx.envs import trial
from capx.envs.configs.instantiate import instantiate
from capx.envs.launch import LaunchArgs
from capx.envs.tasks.base import CodeExecutionEnvBase
from capx.integrations.franka import control_reduced
from capx.utils.launch_utils import _load_config


CONFIG_DIR = Path(__file__).resolve().parents[1] / "env_configs" / "cube_stack"


@pytest.fixture
def offline_environment(monkeypatch):
    low_level = SimpleNamespace(
        reset=lambda **kwargs: ({}, {}),
        get_observation=lambda: {},
    )
    monkeypatch.setattr(CodeExecutionEnvBase, "_build_low_level", lambda *args: low_level)

    def forbid_molmo():
        pytest.fail("NoMolmo config initialized the Molmo client")

    monkeypatch.setattr(control_reduced, "init_molmo", forbid_molmo)


def load_config(suffix, output_dir):
    path = CONFIG_DIR / f"franka_robosuite_cube_stack_{suffix}.yaml"
    args = LaunchArgs(config_path=str(path), output_dir=str(output_dir))
    factory, config, servers = _load_config(args)
    return args, instantiate(factory), config, servers


def test_s3_and_plain_m4_send_the_same_initial_task_and_api_docs(
    offline_environment, monkeypatch, tmp_path
):
    s3_dir, m4_dir = tmp_path / "s3", tmp_path / "m4"
    s3_dir.mkdir()
    m4_dir.mkdir()
    s3_args, s3, s3_config, s3_servers = load_config("reduced_api", s3_dir)
    m4_args, m4, m4_config, m4_servers = load_config("multiturn_vdm_reduced_api", m4_dir)
    assert s3_servers == m4_servers
    assert s3.cfg.low_level == m4.cfg.low_level
    assert not s3.cfg.privileged and not m4.cfg.privileged
    assert s3.cfg.apis == m4.cfg.apis
    assert not s3.cfg.multi_turn_prompt and m4.cfg.multi_turn_prompt
    assert not s3_config["use_img_differencing"] and m4_config["use_img_differencing"]

    requests = []

    def capture(args, messages):
        requests.append(deepcopy(messages))
        return {"content": "The cubes are separate.", "reasoning": None}

    monkeypatch.setattr(trial, "_query_model", capture)
    monkeypatch.setattr(trial, "_get_visual_feedback", lambda env: ("initial-frame", None))
    vdm = SimpleNamespace(model=m4_args.visual_differencing_model)
    for args, env, config in ((s3_args, s3, s3_config), (m4_args, m4, m4_config)):
        obs, _ = env.reset(seed=1)
        trial._capture_initial_visual_feedback(env, obs, config, args, vdm)
        trial._query_initial_code(args, config, obs)

    s3_request, vdm_request, m4_request = requests
    assert s3_request[0] == m4_request[0]
    s3_text = s3_request[-1]["content"][0]["text"]
    m4_text = m4_request[-1]["content"][0]["text"]
    assert m4_text == (
        f"{s3_text}\n\nThe initial state of the environment is described as follows:\n"
        "The cubes are separate."
    )
    vdm_text = vdm_request[-1]["content"][0]["text"]
    assert "Goal: place the red cube on top of the green cube and then open the gripper." in vdm_text
    assert "Write ONLY executable Python" not in vdm_text


@pytest.mark.parametrize("suffix", [
    "reduced_api", "reduced_api_exampleless",
    "multiturn_vdm_reduced_api", "multiturn_vdm_reduced_api_skill_lib",
])
def test_cube_stack_reduced_examples_call_registered_functions(
    offline_environment, tmp_path, suffix
):
    _, env, _, _ = load_config(suffix, tmp_path)
    obs, _ = env.reset()
    prompt = obs["full_prompt"][-1]["content"][0]["text"]
    for name in ("get_object_pose", "sample_grasp_pose", "point_prompt_molmo"):
        assert name not in prompt
        assert name not in env._exec_globals
    assert {"get_observation", "plan_grasp", "segment_sam3_text_prompt", "solve_ik", "move_to_joints"} <= env._exec_globals.keys()

    examples = doctest.DocTestParser().get_examples(prompt)
    assert bool(examples) is ("exampleless" not in suffix)
    for example in examples:
        for node in ast.walk(ast.parse(example.source)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id in env._exec_globals or hasattr(builtins, node.func.id)
