import os
from unittest.mock import Mock

import numpy as np
import pytest

if not os.environ.get("DISPLAY") and os.environ.get("MUJOCO_GL") not in {"egl", "osmesa"}:
    pytest.skip("Robosuite camera tests require a display or an offscreen MuJoCo backend", allow_module_level=True)

pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_cube_lift import FrankaRobosuiteCubeLiftLowLevel
from capx.envs.simulators.robosuite_cubes import FrankaRobosuiteCubesLowLevel
from capx.envs.simulators.robosuite_cubes_restack import FrankaRobosuiteCubesRestackLowLevel
from capx.envs.simulators.robosuite_handover import RobosuiteHandoverEnv
from capx.envs.simulators.robosuite_nut_assembly import FrankaRobosuiteNutAssemblyVisual
from capx.envs.simulators.robosuite_spill_wipe import FrankaRobosuiteSpillWipeLowLevel
from capx.envs.simulators.robosuite_two_arm_lift import RobosuiteTwoArmLiftEnv


@pytest.mark.parametrize("env_type", [
    FrankaRobosuiteCubesLowLevel,
    FrankaRobosuiteCubeLiftLowLevel,
    FrankaRobosuiteCubesRestackLowLevel,
    FrankaRobosuiteSpillWipeLowLevel,
    FrankaRobosuiteNutAssemblyVisual,
    RobosuiteTwoArmLiftEnv,
    RobosuiteHandoverEnv,
])
def test_robot_motion_refreshes_rgbd_with_or_without_video(env_type, monkeypatch):
    env = env_type(privileged=False)
    backend = env.robosuite_env
    update = Mock(wraps=backend._update_observables)
    monkeypatch.setattr(backend, "_update_observables", update)

    def snapshot():
        update.reset_mock()
        obs = env.get_observation()
        update.assert_called_once_with(force=True)
        images = obs["robot0_robotview"]["images"]
        return (
            np.concatenate((backend.sim.data.qpos, backend.sim.data.qvel)),
            images["rgb"].copy(),
            images["depth"].copy(),
        )

    def move(record_video):
        env.enable_video_capture(False)
        seed = 7
        backend.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
        env.reset(seed=seed)
        env.enable_video_capture(record_video)
        before = snapshot()
        initial_joints = env.get_observation()["robot0_joint_pos"]
        target = initial_joints.copy()
        target[:2] += (0.4, 0.4)
        update.reset_mock()
        env.move_to_joints_blocking(target, tolerance=0, max_steps=2 * env._subsample_rate + 2)
        assert update.called
        assert all(call.kwargs.get("skip_render_images") for call in update.call_args_list)
        after = snapshot()

        # Ensure a visible change even when the moving arm is outside the camera view.
        camera_id = backend.sim.model.camera_name2id(env.save_camera_name)
        backend.sim.model.cam_fovy[camera_id] *= 0.9
        zoomed = snapshot()
        assert bool(env.get_video_frames()) is record_video
        return before, after, zoomed

    try:
        off = move(False)
        on = move(True)
        for off_snapshot, on_snapshot in zip(off, on):
            for off_value, on_value in zip(off_snapshot, on_snapshot):
                np.testing.assert_array_equal(off_value, on_value)
        before, after, zoomed = off
        assert not np.array_equal(before[0], after[0])
        assert not np.array_equal(after[1], zoomed[1])
        assert not np.array_equal(after[2], zoomed[2])
    finally:
        backend.close()
