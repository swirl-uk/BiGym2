"""The page's picture: the robot's cameras and an outside view in one frame."""

from __future__ import annotations

import copy

import mujoco
import numpy as np

from bigym.loco.agent.envtools import EnvTools

FRAME_SIZE = (960, 640)
HEAD_HEIGHT = 360
OUTSIDE_VIEWS = ("rec_third", "rec_side", "front")

VISUAL_GROUP = 1
# MuJoCo renders geom groups 0 to 2 by default.
HIDDEN_GROUP = 3


def without_duplicate_meshes(model: mujoco.MjModel) -> mujoco.MjModel:
    """Copy ``model`` and hide the collision meshes of bodies with visual ones.

    The two coincide on the gripper's fingers and shadow each other in stripes
    that flicker as the gripper moves.
    """
    shown = copy.copy(model)
    visual_bodies = model.geom_bodyid[model.geom_group == VISUAL_GROUP]
    duplicates = (
        (model.geom_group == 0)
        & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        & np.isin(model.geom_bodyid, visual_bodies)
    )
    shown.geom_group[duplicates] = HIDDEN_GROUP
    return shown


class Cameras:
    """Renders an environment's cameras from a display copy of its model."""

    def __init__(self, tools: EnvTools) -> None:
        """Show the episode of ``tools``."""
        self.tools = tools
        self.model = without_duplicate_meshes(tools.model)
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = FRAME_SIZE
        self.renderers: dict[tuple[int, int], mujoco.Renderer] = {}

    def robot_image(self, camera: str, width: int, height: int) -> np.ndarray:
        """Render a camera mounted on the robot."""
        size = (width, height)
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.model, height, width)
        renderer = self.renderers[size]
        renderer.update_scene(
            self.tools.data, int(self.tools.inner.cameras_map[camera][0])
        )
        return renderer.render()

    def frame(self, view: str) -> np.ndarray:
        """Render ``"onboard"`` or an outside view with the robot's cameras."""
        width, height = FRAME_SIZE
        half = width // 2
        if view == "onboard":
            top = self.robot_image("head", width, HEAD_HEIGHT)
        else:
            outside = self.tools.render(view, half, height // 2)
            top = np.hstack((self.robot_image("head", half, height // 2), outside))
        wrists = [
            self.robot_image(name, half, height - top.shape[0])
            for name in ("left_wrist", "right_wrist")
        ]
        return np.vstack((top, np.hstack(wrists)))

    def close(self) -> None:
        """Free the rendering contexts."""
        for renderer in self.renderers.values():
            renderer.close()
