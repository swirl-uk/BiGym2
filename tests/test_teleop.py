"""Web teleoperation: the operator's commands and the HTTP server around them."""

from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest

from bigym.loco.teleop import session as teleop
from bigym.loco.teleop.recorder import Recorder
from bigym.loco.teleop.server import TeleopServer
from bigym.loco.teleop.session import TeleopSession


@pytest.fixture(scope="module")
def robot(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TeleopSession]:
    """One move_plate session shared by the module."""
    session = TeleopSession(
        tasks=["move_plate"],
        task="move_plate",
        seed=1,
        recordings_dir=tmp_path_factory.mktemp("recordings"),
    )
    yield session
    session.close()


@pytest.fixture
def session(robot: TeleopSession) -> TeleopSession:
    """The shared session at the start of an episode."""
    robot.reset(1)
    return robot


def run(session: TeleopSession, steps: int) -> None:
    for _ in range(steps):
        session.tick()


def test_an_arm_command_moves_the_wrist_along_the_heading(session):
    run(session, 60)
    before = session.wrist_position("left")
    session.execute("move_arm", {"side": "left", "left": 0.03})
    run(session, 100)
    moved = session.heading_axes() @ (session.wrist_position("left") - before)
    np.testing.assert_allclose(moved, [0.0, 0.03, 0.0], atol=0.012)


def test_walking_advances_and_keeps_the_arms_up(session):
    start = session.tools.pelvis_pose()[0]
    height = session.wrist_position("left")[2]
    for _ in range(3):
        session.execute("walk", {"direction": "back"})
        run(session, 100)
    assert -0.6 < session.tools.pelvis_pose()[0][0] - start[0] < -0.2
    assert session.wrist_position("left")[2] == pytest.approx(height, abs=0.03)
    assert session.status() == "running"


def test_an_arm_command_is_refused_while_walking(session):
    session.execute("walk", {"direction": "forward"})
    with pytest.raises(ValueError, match="walking"):
        session.execute("move_arm", {"side": "left", "up": 0.02})


def test_goals_stay_within_reach(session):
    for forward in (0.15, -0.15):
        wrist = session.wrist_position("left") + [2.0 * np.sign(forward), 0.0, 0.0]
        session.wrist_position = lambda side, wrist=wrist: wrist
        session.execute("move_arm", {"side": "left", "forward": forward})
        del session.wrist_position
        reach = session.targets["left"].goal_position - session.tools.pelvis_pose()[0]
        assert np.linalg.norm(reach) <= teleop.MAX_REACH + 1e-6
        assert session.last_command.endswith("at its limit")


@pytest.mark.parametrize(("delta", "end"), [(-0.1, 0), (0.1, 1)])
def test_height_stops_at_the_range_shown_on_the_page(session, delta, end):
    for _ in range(5):
        session.execute("change_height", {"delta": delta})
    state = session.state()
    assert state["height"] == state["height_range"][end]
    assert session.last_command.endswith("at its limit")


def test_the_gripper_is_drawn_once_and_the_environment_keeps_its_model(session):
    model, shown = session.tools.model, session.cameras.model
    hidden = np.flatnonzero(shown.geom_group != model.geom_group)
    names = {model.body(model.geom_bodyid[geom]).name for geom in hidden}
    assert any("dex1" in name for name in names)
    assert np.all(model.geom_group[hidden] == 0)
    assert np.all(model.geom_contype[hidden] == shown.geom_contype[hidden])


def test_motion_needs_a_running_episode_and_ends_a_pause(session):
    session.execute("set_paused", {"paused": True})
    session.execute("set_gripper", {"side": "left", "closed": True})
    assert not session.paused
    session.done = True
    with pytest.raises(ValueError, match="Reset"):
        session.execute("home_arms", {})
    session.execute("reset", {})
    assert not session.done
    assert session.grippers["left"] == 0.0


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("close", {}),
        ("__init__", {}),
        ("walk", {"direction": "up"}),
        ("walk", {"speed": 9.0}),
        ("move_arm", {"side": "left", "up": float("nan")}),
        ("move_arm", {"side": "left", "up": "0.1"}),
        ("rotate_arm", {"side": "left", "axis": "w", "degrees": 5}),
        ("set_gripper", {"side": ["left"], "closed": True}),
        ("change_pitch", {"delta": 0.1}),
        ("reset", {"seed": -1}),
        ("set_task", {"task": "os:getcwd"}),
        ("delete_recording", {"name": "../secret.mp4"}),
    ],
)
def test_bad_commands_are_refused(session, name, arguments):
    with pytest.raises(ValueError):
        session.execute(name, arguments)


def test_outside_views_need_the_flag(session):
    session.allow_outside_view = False
    with pytest.raises(ValueError):
        session.execute("set_view", {"view": "rec_third"})


@pytest.mark.slow
def test_views_render_at_the_recorded_size(session):
    session.allow_outside_view = True
    for view in (*teleop.OUTSIDE_VIEWS, "onboard"):
        session.execute("set_view", {"view": view})
        assert session.render().shape == (640, 960, 3)


@pytest.mark.slow
def test_a_recording_continues_across_a_reset(session):
    session.execute("start_recording", {})
    name = session.recorder.active_name
    session.execute("reset", {})
    assert session.recorder.active_name == name
    session.execute("stop_recording", {})
    assert [file["name"] for file in session.recorder.finished] == [name]
    session.execute("delete_recording", {"name": name})
    assert session.recorder.finished == []


class FakeSession:
    """A session without a simulator that keeps the commands it is sent."""

    def __init__(self, recordings_dir: Path) -> None:
        self.paused = True
        self.done = False
        self.recorder = Recorder(recordings_dir, (4, 4), 25)
        self.commands: list[tuple[str, dict[str, Any]]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> None:
        if name == "refused":
            raise ValueError("not now")
        self.commands.append((name, arguments))

    def render(self) -> np.ndarray:
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def state(self) -> dict[str, Any]:
        return {"count": len(self.commands), "recordings": self.recorder.finished}


@pytest.fixture
def server(tmp_path: Path) -> Iterator[Any]:
    """A server on a free port with a fake session and one saved video."""
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    (recordings / "take.mp4").write_bytes(b"video")
    (tmp_path / "secret.mp4").write_bytes(b"secret")
    fake: Any = FakeSession(recordings)
    server = TeleopServer(("127.0.0.1", 0), fake)
    threads = [
        threading.Thread(target=target)
        for target in (server.simulate, server.serve_forever)
    ]
    for thread in threads:
        thread.start()
    yield server
    server.request_stop()
    server.shutdown()
    server.server_close()
    for thread in threads:
        thread.join()


def request(
    server: TeleopServer,
    method: str,
    path: str,
    body: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request(method, path, body, headers or {})
    response = connection.getresponse()
    reply = response.status, response.read()
    connection.close()
    return reply


def test_the_page_and_its_files_are_served(server):
    for path in ("/", "/app.js", "/style.css"):
        assert request(server, "GET", path)[0] == 200
    assert request(server, "GET", "/session.py")[0] == 404


def test_a_command_reaches_the_session_and_returns_the_state(server):
    body = json.dumps({"type": "walk", "direction": "forward"})
    headers = {"Content-Type": "application/json"}
    status, reply = request(server, "POST", "/api/command", body, headers)
    assert (status, json.loads(reply)["count"]) == (200, 1)
    assert server.session.commands == [("walk", {"direction": "forward"})]


@pytest.mark.parametrize(
    ("body", "content_type", "status"),
    [
        ('{"type": "refused"}', "application/json", 400),
        ("[]", "application/json", 400),
        ("{", "application/json", 400),
        ("", "application/json", 400),
        (" " * 20_000, "application/json", 400),
        ('{"type": "walk"}', "text/plain", 415),
    ],
)
def test_bad_requests_are_refused(server, body, content_type, status):
    headers = {"Content-Type": content_type}
    reply = request(server, "POST", "/api/command", body, headers)
    assert reply[0] == status
    assert "error" in json.loads(reply[1])
    assert server.session.commands == []


def test_a_foreign_host_name_is_refused(server):
    for host, status in (("evil.example", 403), ("localhost:9000", 200)):
        assert request(server, "GET", "/api/state", headers={"Host": host})[0] == status


def test_only_listed_recordings_are_served(server):
    assert request(server, "GET", "/recordings/take.mp4") == (200, b"video")
    for name in ("", "../secret.mp4", "..%2Fsecret.mp4", "missing.mp4"):
        assert request(server, "GET", f"/recordings/{name}")[0] == 404
