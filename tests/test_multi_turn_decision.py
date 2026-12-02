from types import SimpleNamespace

import pytest

from capx.utils.launch_utils import _parse_multi_turn_decision


@pytest.mark.parametrize(
    "response,expected",
    [
        ("FINISH", ("finish", None, False)),
        ("Done.\n FINISH ", ("finish", None, False)),
        ("FINISH\n```python\nprint(42)\n```", ("finish", None, False)),
        ("REGENERATE\n```python\nprint('REGENERATE')\n```", ("regenerate", "print('REGENERATE')", False)),
        ("REGENERATE\nprint(42)", ("regenerate", "print(42)", False)),
        ("Try again.\n```python\nprint(42)\n```", ("regenerate", "print(42)", True)),
        ("Do not FINISH.\r\n~~~PY\r\nprint(42)\r\n~~~", ("regenerate", "print(42)", True)),
        ("```text\nFINISH\n```\n```python\nprint(42)\n```", ("regenerate", "print(42)", True)),
        ("```python\nFINISH\n```", ("regenerate", "FINISH", True)),
        ("I suggest FINISH.", ("invalid", None, False)),
        ("REGENERATE\n```python\nprint(42)", ("invalid", None, False)),
        (None, ("invalid", None, False)),
    ],
)
def test_parse_multi_turn_decision(response, expected):
    assert _parse_multi_turn_decision(response) == expected


@pytest.mark.parametrize("use_ensemble", [False, True])
def test_later_turn_uses_same_fallback_for_single_query_and_ensemble(monkeypatch, use_ensemble):
    from capx.envs import trial

    result = {"content": "Try again.\n```python\nprint(42)\n```", "reasoning": None}
    if use_ensemble:
        def query(args, prompt, model, *, is_multiturn):
            assert is_multiturn
            return result
        monkeypatch.setattr(trial, "_query_single_model_ensemble", query)
    else:
        monkeypatch.setattr(trial, "_query_model", lambda args, prompt: result)
    monkeypatch.setattr(trial, "_build_multi_turn_decision_prompt", lambda *args, **kwargs: [])

    decision, code, _, _, _, fallback = trial._handle_multi_turn_step(
        object(),
        {},
        SimpleNamespace(model="test", use_legacy_multi_turn_decision_prompt=False),
        {"use_parallel_ensemble": use_ensemble, "use_visual_feedback": False, "use_img_differencing": False},
        SimpleNamespace(model="test"),
        "{executed_code}\n{console_stdout}\n{console_stderr}",
        ["old_code"],
        1,
        {"stdout": "", "stderr": ""},
        "",
        [],
        [],
        [],
    )
    assert (decision, code, fallback) == ("regenerate", "print(42)", True)
