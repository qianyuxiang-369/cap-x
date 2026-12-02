import pytest

from capx.integrations import libero


@pytest.mark.parametrize("suite", [
    "libero_object_task", "libero_goal_swap", "libero_goal_task", "libero_spatial_task",
])
def test_fallback_supplies_bddl_and_initial_states(suite, tmp_path):
    bddl_root = libero._TASK_DATA / "bddl_files" / suite
    state_root = libero._TASK_DATA / "init_files" / suite
    tasks = {file.stem for file in bddl_root.glob("*.bddl")}
    assert len(tasks) == 10
    assert tasks == {file.stem for file in state_root.glob("*.pruned_init")}
    for name in tasks:
        path = libero._resolve_task_file(str(tmp_path), "bddl_files", suite, f"{name}.bddl")
        assert libero._extract_language_from_bddl(str(path))
        assert libero._resolve_task_file(
            str(tmp_path), "init_files", suite, f"{name}.pruned_init",
        ).is_file()


def test_configured_file_takes_precedence_over_fallback(tmp_path):
    path = next((libero._TASK_DATA / "bddl_files").glob("*/*.bddl"))
    configured = tmp_path / path.parent.name / path.name
    configured.parent.mkdir()
    configured.touch()
    assert libero._resolve_task_file(
        str(tmp_path), "bddl_files", path.parent.name, path.name,
    ) == configured


def test_absent_task_reports_the_locations_checked(tmp_path):
    with pytest.raises(FileNotFoundError, match="was not found"):
        libero._resolve_task_file(str(tmp_path), "bddl_files", "unknown", "missing.bddl")
