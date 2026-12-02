import sys
from types import SimpleNamespace

import pytest

from capx.envs.simulators import _make_behavior_env


def test_missing_behavior_dependency_reports_the_pinned_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "capx.envs.simulators.r1pro_b1k", None)

    with pytest.raises(ModuleNotFoundError, match=r"submodule update.*b1k.*behavior-tasks\.md") as error:
        _make_behavior_env(privileged=False)

    assert isinstance(error.value.__cause__, ImportError)


def test_behavior_factory_forwards_the_environment_options(monkeypatch):
    factory = SimpleNamespace(R1ProBehaviourLowLevel=lambda **options: options)
    monkeypatch.setitem(sys.modules, "capx.envs.simulators.r1pro_b1k", factory)

    assert _make_behavior_env(privileged=False, enable_render=True) == {
        "privileged": False, "enable_render": True,
    }
