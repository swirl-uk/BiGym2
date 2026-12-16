"""``bigym-teleop``: drive a benchmark task from a web page."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import tyro

from bigym.cli import usage_error
from bigym.loco.tasks import DATA_DERIVED_BUDGET_TASKS, all_task_names
from bigym.loco.teleop.server import LOOPBACK_HOSTS, TeleopServer
from bigym.loco.teleop.session import TeleopSession


@dataclass(frozen=True, kw_only=True)
class TeleopConfig:
    """One teleoperation server; each field is a flag."""

    task: str = "move_plate"
    """Task to start with; the page switches between the 20 benchmark tasks."""
    seed: int = 1
    """Reset seed of the first episode."""
    host: str = "127.0.0.1"
    """Address to listen on. The page has no login, so reach a remote machine
    through an SSH tunnel rather than a public address."""
    port: int = 8765
    """Port to listen on."""
    recordings_dir: Path = Path("bigym_teleop")
    """Directory of the recorded mp4 files."""
    allow_outside_view: bool = False
    """Offer the Outside view button. It shows a camera and wrist positions
    that a policy does not get, and an agent that drives the page would click
    it, so leave it off for agents."""


def main(argv: Sequence[str] | None = None) -> None:
    """Serve the teleoperation page until interrupted."""
    config = tyro.cli(TeleopConfig, args=argv, prog="bigym-teleop")
    if config.task not in all_task_names():
        usage_error(f"unknown task {config.task!r}")
    session = TeleopSession(
        tasks=sorted(DATA_DERIVED_BUDGET_TASKS | {config.task}),
        task=config.task,
        seed=config.seed,
        recordings_dir=config.recordings_dir.expanduser().resolve(),
        allow_outside_view=config.allow_outside_view,
    )
    server = TeleopServer((config.host, config.port), session)
    print(f"Teleoperation page: http://{config.host}:{config.port}", flush=True)
    if config.host not in LOOPBACK_HOSTS:
        print("Anyone who can reach this address can drive the robot.", flush=True)
    server.run()
