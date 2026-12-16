"""The teleoperated episode: operator commands in, robot motion and frames out."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

import mujoco
import numpy as np
from pyquaternion import Quaternion

from bigym.const import HandSide
from bigym.loco import make
from bigym.loco.agent.cli import EnvToolsConfig
from bigym.loco.agent.envtools import EnvTools, quat_to_yaw
from bigym.loco.eval.protocol import is_success
from bigym.loco.tasks import task_config
from bigym.loco.teleop.cameras import FRAME_SIZE, OUTSIDE_VIEWS, Cameras
from bigym.loco.teleop.recorder import Recorder
from bigym.utils.physics_utils import get_quaternion

Side = Literal["left", "right"]
SIDES = {"left": HandSide.LEFT, "right": HandSide.RIGHT}

CONTROL_HZ = 50
EPISODE_STEPS = 30 * 60 * CONTROL_HZ

# One frame every other control step, so a recording plays in real time.
STEPS_PER_FRAME = 2
FRAME_FPS = CONTROL_HZ // STEPS_PER_FRAME

# Slow enough for an operator who reacts to screenshots.
ARM_SPEED = 0.08  # m/s
WRIST_SPEED = math.radians(25.0)  # rad/s
JOINT_SPEED = 1.0  # rad/s
JOINT_ACCELERATION = 0.006  # rad/step^2
JOINT_LOWPASS = 0.18

# A goal never starts further than this from the measured wrist, so clicks
# against an obstacle do not pile up. The arms sag by about 2.5 cm on their own.
MAX_GOAL_LEAD = 0.05  # m
MAX_REACH = 0.85  # m from the pelvis
WRIST_HEIGHT_RANGE = (0.35, 1.55)  # m

# (vx, vy, wz) in m/s and rad/s.
WALK_VELOCITIES = {
    "forward": (0.22, 0.0, 0.0),
    "back": (-0.22, 0.0, 0.0),
    "left": (0.0, 0.20, 0.0),
    "right": (0.0, -0.20, 0.0),
    "turn_left": (0.0, 0.0, 0.40),
    "turn_right": (0.0, 0.0, -0.40),
}
# Steps at full speed: 18 move the robot about 13 cm, 6 barely lift a foot.
WALK_STEPS = 18
# Covers the rate limiter's ramp down from the fastest walk command.
WALK_SETTLE_STEPS = 35
POSTURE_SETTLE_STEPS = 20
HOME_STEPS = 60
# GR00T-WBC locks the knees and stops stepping above this pelvis height.
MAX_PELVIS_HEIGHT = 0.80  # m

# Commands that move the robot: they need a running episode and end a pause.
MOTION_COMMANDS = frozenset(
    {
        "move_arm",
        "rotate_arm",
        "set_gripper",
        "home_arms",
        "walk",
        "change_height",
        "change_pitch",
    }
)
COMMANDS = MOTION_COMMANDS | {
    "reset",
    "set_task",
    "set_paused",
    "set_view",
    "lock_orientation",
    "sync_arms",
    "start_recording",
    "stop_recording",
    "delete_recording",
}


def bounded(value: float, limit: float) -> float:
    """Clip a number from the page to ``[-limit, limit]``."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"expected a finite number, got {value!r}")
    return min(max(float(value), -limit), limit)


def check_choice(value: str, choices: Iterable[str]) -> None:
    """Refuse a value from the page that is not one of ``choices``."""
    if value not in tuple(choices):
        raise ValueError(f"{value!r} is not one of {', '.join(choices)}")


@dataclass(kw_only=True)
class ArmTarget:
    """A wrist goal and the target that glides towards it, in the world frame."""

    position: np.ndarray
    orientation: Quaternion
    goal_position: np.ndarray
    goal_orientation: Quaternion

    def glide(self) -> None:
        """Move the target one control step closer to the goal."""
        offset = self.goal_position - self.position
        distance = float(np.linalg.norm(offset))
        step = ARM_SPEED / CONTROL_HZ
        self.position = self.position + offset * min(1.0, step / max(distance, step))
        angle = abs((self.orientation.inverse * self.goal_orientation).angle)
        turn = WRIST_SPEED / CONTROL_HZ
        self.orientation = Quaternion.slerp(
            self.orientation, self.goal_orientation, min(1.0, turn / max(angle, turn))
        )


class TeleopSession:
    """One simulated robot under teleoperation. Not thread-safe."""

    def __init__(
        self,
        *,
        tasks: list[str],
        task: str,
        seed: int,
        recordings_dir: Path,
        allow_outside_view: bool = False,
    ) -> None:
        """Load ``task``; ``tasks`` are the ones the page may switch to."""
        self.tasks = tasks
        self.allow_outside_view = allow_outside_view
        self.recorder = Recorder(recordings_dir, FRAME_SIZE, FRAME_FPS)
        self.view = "onboard"
        self.command_count = 0
        self.last_command = ""
        self.load(task)
        self.reset(seed)

    def load(self, task: str) -> None:
        """Build the task's official environment with a 30-minute episode."""
        config = EnvToolsConfig(
            interface="tools",
            slew=True,
            joint_vmax=JOINT_SPEED,
            accel=JOINT_ACCELERATION,
            lowpass=JOINT_LOWPASS,
        )
        sample_rate = task_config(task).demo_down_sample_rate
        env = make(task, episode_length=EPISODE_STEPS * sample_rate)
        self.tools = EnvTools(task, config, env=env)
        self.cameras = Cameras(self.tools)

    def execute(self, name: str, arguments: Mapping[str, Any]) -> None:
        """Run one command from the page.

        Raises:
            ValueError: The command is unknown, malformed or not possible now.
        """
        check_choice(name, COMMANDS)
        command = getattr(self, name)
        try:
            inspect.signature(command).bind(**arguments)
        except TypeError as error:
            raise ValueError(f"{name}: {error}") from error
        if name in MOTION_COMMANDS:
            if self.done:
                raise ValueError("the episode is over, press Reset")
            self.paused = False
        command(**arguments)

    def report(self, message: str) -> None:
        """Show ``message`` on the page as the last action."""
        self.command_count += 1
        self.last_command = f"#{self.command_count} {message}"

    def reset(self, seed: int | None = None) -> None:
        """Start a new episode; a running recording continues."""
        if seed is not None:
            if not isinstance(seed, int) or seed < 0:
                raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
            self.seed = seed
        self.tools.reset(self.seed)
        self.done = False
        self.paused = False
        self.orientation_locked = True
        self.velocity = (0.0, 0.0, 0.0)
        self.walk_steps = 0
        self.settle_steps = 0
        hold = self.tools.hold_action()
        slots = self.tools.base_slot
        self.height = float(hold[slots["height"]])
        self.pitch = float(hold[slots["pitch"]]) if "pitch" in slots else 0.0
        self.home_joints = hold[self.tools.n_base : -2].copy()
        self.joints = self.home_joints
        self.grippers = {"left": 0.0, "right": 0.0}
        self.hold_joints()
        self.report(f"Reset {self.tools.task}, seed {self.seed}")

    def set_task(self, task: str) -> None:
        """Switch to another task; a running recording is saved first."""
        check_choice(task, self.tasks)
        if self.recorder.active_name:
            self.stop_recording()
        tools, cameras = self.tools, self.cameras
        self.load(task)
        cameras.close()
        tools.close()
        self.reset()

    def set_paused(self, paused: bool) -> None:
        """Freeze or resume the simulation."""
        self.paused = bool(paused)
        self.report("Paused" if self.paused else "Resumed")

    def set_view(self, view: str) -> None:
        """Show the onboard cameras only, or add an outside camera."""
        check_choice(view, ("onboard", *OUTSIDE_VIEWS))
        if view != "onboard" and not self.allow_outside_view:
            raise ValueError("outside views need bigym-teleop --allow-outside-view")
        self.view = view
        self.report(f"View {view}")

    def wrist_position(self, side: str) -> np.ndarray:
        """The measured wrist position in the world frame."""
        return self.tools.robot.grippers[SIDES[side]].wrist_position

    def set_targets(self, data: mujoco.MjData) -> None:
        """Set both arm targets to the wrist poses in ``data``."""
        self.targets: dict[str, ArmTarget] = {}
        for side, hand in SIDES.items():
            site = self.tools.robot.grippers[hand].wrist_site
            position = data.bind(site).xpos.copy()
            orientation = Quaternion(get_quaternion(data, site))
            self.targets[side] = ArmTarget(
                position=position,
                orientation=orientation,
                goal_position=position,
                goal_orientation=orientation,
            )

    def hold_joints(self) -> None:
        """Set both arm targets to what the commanded joints aim for.

        The measured wrists sag below that, so targeting them instead would
        lower the arms by 2 cm after every walk.
        """
        model = self.tools.model
        data = mujoco.MjData(model)
        mujoco.mj_copyData(data, model, self.tools.data)
        namespace = self.tools.robot.namespace
        for name, angle in zip(self.tools.limb_names, self.joints, strict=True):
            data.joint(namespace + name).qpos = angle
        mujoco.mj_kinematics(model, data)
        self.set_targets(data)

    def sync_arms(self) -> None:
        """Drop the arm goals that were not reached."""
        self.set_targets(self.tools.data)
        self.report("Arms synced")

    def lock_orientation(self, locked: bool) -> None:
        """Hold the wrist orientations, or leave them to the arm solver."""
        if locked and not self.orientation_locked:
            self.hold_joints()
        self.orientation_locked = bool(locked)
        self.report("Wrists " + ("locked" if locked else "free"))

    def begin_arm_motion(self, side: str) -> ArmTarget:
        """Return the target of ``side``, taking over from a settling posture."""
        check_choice(side, SIDES)
        if self.walk_steps:
            raise ValueError("the robot is walking, try again when it stops")
        if self.settle_steps:
            self.settle_steps = 0
            self.hold_joints()
        return self.targets[side]

    def heading_axes(self) -> np.ndarray:
        """Robot forward, left and up in the world frame, one per row."""
        yaw = quat_to_yaw(self.tools.pelvis_pose()[1])
        cos, sin = math.cos(yaw), math.sin(yaw)
        return np.array([[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]])

    def move_arm(
        self, side: Side, forward: float = 0.0, left: float = 0.0, up: float = 0.0
    ) -> None:
        """Move a wrist goal by metres along the robot's heading."""
        offset = np.array([bounded(value, 0.15) for value in (forward, left, up)])
        target = self.begin_arm_motion(side)
        wrist = self.wrist_position(side)
        lead = target.goal_position - wrist
        lead *= min(1.0, MAX_GOAL_LEAD / max(float(np.linalg.norm(lead)), 1e-9))
        requested = wrist + lead + offset @ self.heading_axes()

        pelvis = self.tools.pelvis_pose()[0]
        reach = requested - pelvis
        distance = float(np.linalg.norm(reach))
        goal = pelvis + reach * min(1.0, MAX_REACH / max(distance, MAX_REACH))
        goal[2] = np.clip(goal[2], *WRIST_HEIGHT_RANGE)
        target.goal_position = goal

        parts = []
        for value, positive, negative in zip(
            offset, ("forward", "left", "up"), ("back", "right", "down"), strict=True
        ):
            if value:
                direction = positive if value > 0 else negative
                parts.append(f"{direction} {abs(value) * 100:.1f} cm")
        limit = "" if np.allclose(goal, requested) else ", at its limit"
        self.report(f"{side.capitalize()} arm {', '.join(parts)}{limit}")

    def rotate_arm(
        self, side: Side, axis: Literal["roll", "pitch", "yaw"], degrees: float
    ) -> None:
        """Rotate a wrist goal about an axis of the robot's heading."""
        degrees = bounded(degrees, 45.0)
        check_choice(axis, ("roll", "pitch", "yaw"))
        target = self.begin_arm_motion(side)
        if not self.orientation_locked:
            self.hold_joints()
            target = self.targets[side]
            self.orientation_locked = True
        direction = self.heading_axes()[("roll", "pitch", "yaw").index(axis)]
        rotation = Quaternion(axis=direction, degrees=degrees)
        target.goal_orientation = (rotation * target.goal_orientation).normalised
        self.report(f"{side.capitalize()} wrist {axis} {degrees:+.0f}°")

    def set_gripper(self, side: Side, closed: bool) -> None:
        """Open or close a gripper."""
        check_choice(side, SIDES)
        self.grippers[side] = 1.0 if closed else 0.0
        self.report(f"{side.capitalize()} gripper " + ("grab" if closed else "open"))

    def home_arms(self) -> None:
        """Return both arms to their pose at reset."""
        self.joints = self.home_joints
        self.settle_steps = max(self.settle_steps, HOME_STEPS)
        self.report("Arms home")

    def walk(self, direction: str) -> None:
        """Take one step or turn, holding the arm joints."""
        check_choice(direction, WALK_VELOCITIES)
        self.velocity = WALK_VELOCITIES[direction]
        speed_per_step = self.tools.slew_base_per_s / CONTROL_HZ
        ramp_steps = math.ceil(max(map(abs, self.velocity)) / speed_per_step)
        self.walk_steps = ramp_steps + WALK_STEPS
        self.settle_steps = max(self.settle_steps, WALK_SETTLE_STEPS)
        self.report("Walk " + direction.replace("_", " "))

    def height_range(self) -> tuple[float, float]:
        """The lowest and highest pelvis height the robot is commanded to."""
        slot = self.tools.base_slot["height"]
        high = min(float(self.tools.raw_high[slot]), MAX_PELVIS_HEIGHT)
        return float(self.tools.raw_low[slot]), high

    def change_height(self, delta: float) -> None:
        """Raise or lower the pelvis by metres."""
        requested = self.height + bounded(delta, 0.10)
        self.height = float(np.clip(requested, *self.height_range()))
        self.settle_steps = max(self.settle_steps, POSTURE_SETTLE_STEPS)
        limit = ", at its limit" if self.height in self.height_range() else ""
        self.report(f"Height {self.height:.2f} m{limit}")

    def change_pitch(self, delta: float) -> None:
        """Lean the torso by radians, on the tasks whose action includes it."""
        if "pitch" not in self.tools.base_slot:
            raise ValueError(f"{self.tools.task} has no torso pitch command")
        slot = self.tools.base_slot["pitch"]
        low, high = self.tools.raw_low[slot], self.tools.raw_high[slot]
        self.pitch = float(np.clip(self.pitch + bounded(delta, 0.35), low, high))
        self.settle_steps = max(self.settle_steps, POSTURE_SETTLE_STEPS)
        self.report(f"Torso {math.degrees(self.pitch):+.0f}°")

    def tick(self) -> None:
        """Advance the simulation by one control step."""
        velocity = (0.0, 0.0, 0.0)
        if self.walk_steps:
            self.walk_steps -= 1
            velocity = self.velocity
        elif self.settle_steps:
            self.settle_steps -= 1
            if not self.settle_steps:
                self.hold_joints()
        else:
            left, right = self.targets["left"], self.targets["right"]
            left.glide()
            right.glide()
            locked = self.orientation_locked
            self.joints = self.tools.ik(
                left_pos=left.position,
                left_quat=left.orientation.elements if locked else None,
                right_pos=right.position,
                right_quat=right.orientation.elements if locked else None,
                iters=2,
            )

        slots = self.tools.base_slot
        action = self.tools.hold_action()
        action[[slots["vx"], slots["vy"], slots["wz"]]] = velocity
        action[slots["height"]] = self.height
        if "pitch" in slots:
            action[slots["pitch"]] = self.pitch
        action[self.tools.n_base : -2] = self.joints
        action[-2:] = self.grippers["left"], self.grippers["right"]
        timestep = self.tools.step(
            np.clip(action, self.tools.raw_low, self.tools.raw_high)
        )
        self.done = timestep.last() or self.tools.step_count >= self.tools.time_limit

    def render(self) -> np.ndarray:
        """Render the cameras of the current view into one frame."""
        return self.cameras.frame(self.view)

    def start_recording(self) -> None:
        """Record the page's frames to a new mp4."""
        self.recorder.start(f"{self.tools.task}_seed{self.seed}", self.render())
        self.report(f"Recording {self.recorder.active_name}")

    def stop_recording(self) -> None:
        """Finish the running recording."""
        self.report(f"Saved {self.recorder.stop()}")

    def delete_recording(self, name: str) -> None:
        """Delete a finished recording."""
        self.recorder.delete(name)
        self.report(f"Deleted {name}")

    def status(self) -> Literal["running", "success", "fell", "time_limit", "ended"]:
        """The state of the episode."""
        if self.tools.outer.episode_fell():
            return "fell"
        if is_success(self.tools.outer):
            return "success"
        if not self.done:
            return "running"
        timed_out = self.tools.step_count >= self.tools.time_limit
        return "time_limit" if timed_out else "ended"

    def state(self) -> dict[str, Any]:
        """Everything the page shows besides the frame, ready for JSON."""
        arms = {}
        for side, target in self.targets.items():
            wrist = self.wrist_position(side)
            error = float(np.linalg.norm(target.position - wrist))
            arms[side] = {
                "position": wrist.tolist(),
                "error": error,
                "blocked": error > MAX_GOAL_LEAD,
                "closed": bool(self.grippers[side]),
            }
        return {
            "task": self.tools.task,
            "tasks": self.tasks,
            "seed": self.seed,
            "step": self.tools.step_count,
            "step_limit": self.tools.time_limit,
            "status": self.status(),
            "done": self.done,
            "paused": self.paused,
            "view": self.view,
            "allow_outside_view": self.allow_outside_view,
            "height": self.height,
            "height_range": self.height_range(),
            "pitch": self.pitch if "pitch" in self.tools.base_slot else None,
            "orientation_locked": self.orientation_locked,
            "arms": arms,
            "command_count": self.command_count,
            "last_command": self.last_command,
            "recording": self.recorder.active_name,
            "recorded_seconds": self.recorder.frame_count / FRAME_FPS,
            "recording_error": self.recorder.error,
            "recordings": self.recorder.finished,
        }

    def close(self) -> None:
        """Finish a running recording and close the environment."""
        if self.recorder.active_name:
            self.stop_recording()
        self.cameras.close()
        self.tools.close()
