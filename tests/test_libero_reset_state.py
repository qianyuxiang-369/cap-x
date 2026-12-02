from unittest.mock import Mock, call

import pytest

from capx.integrations.libero import LiberoHandle


@pytest.mark.parametrize("seed, state", [(None, "first"), (1, "first"), (2, "second"), (3, "first")])
def test_reset_applies_the_selected_libero_state_after_reset(seed, state):
    backend = Mock()
    backend.reset.return_value = {"state": "reset"}
    backend.set_init_state.side_effect = lambda selected: {"state": selected}
    handle = LiberoHandle(backend, "test-suite", 0, "test goal", ["first", "second"])

    assert handle.reset(seed) == ({"state": state}, {})
    assert backend.method_calls == [call.seed(seed), call.reset(), call.set_init_state(state)]


@pytest.mark.parametrize("states", [None, []])
def test_reset_returns_backend_observation_when_no_saved_states_exist(states):
    backend = Mock()
    backend.reset.return_value = {"state": "reset"}
    handle = LiberoHandle(backend, "test-suite", 0, "test goal", states)

    assert handle.reset(2) == ({"state": "reset"}, {})
    assert backend.method_calls == [call.seed(2), call.reset()]
