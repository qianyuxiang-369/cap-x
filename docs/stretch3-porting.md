# Porting CaP-X to Stretch 3

CaP-X's existing real-robot adapter is built for a Franka Panda. A Stretch 3
port needs a low-level backend and an API for the robot's mobile-base and
manipulation controls. Start with the
[Stretch AI SDK](https://github.com/hello-robot/stretch_ai)
and the [CaP-X environment](adding-environments.md) and [API](adding-apis.md)
integration guides.

1. Wrap base motion, lift, arm extension, wrist rotation and gripper commands
   behind a Stretch-specific API. Define blocking behavior, timeouts and
   feedback in the adapter, using the calibrated robot model and controller
   limits for workspace and collision checks.
2. Expose synchronized RGB-D, camera intrinsics and camera-to-base transforms.
   Track base pose when moving between observations and keep command targets
   in an explicit coordinate frame.
3. Compute reachability with the base, lift, extension and wrist together.
   Stretch's wrist targets cannot generally be reached by applying a fixed
   offset to the Panda's seven-joint IK commands. Reject poses outside the
   calibrated workspace and plan base repositioning when needed.
4. Register a new backend and API and supply examples for their commands.
   Verify observation shapes, transforms and unreachable-target handling
   using recorded inputs or simulation before testing the hardware.

This is a porting guide for [Issue #16](https://github.com/capgym/cap-x/issues/16).
A Stretch 3 adapter and hardware validation are still required.
