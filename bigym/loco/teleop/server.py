"""The web server: the page, its camera stream and its commands."""

from __future__ import annotations

import functools
import io
import json
import queue
import signal
import threading
import time
from concurrent.futures import Future
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from PIL import Image

from bigym.loco.teleop.session import CONTROL_HZ, STEPS_PER_FRAME, TeleopSession

STATIC_DIR = Path(__file__).parent / "static"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost")
JPEG_QUALITY = 82
MAX_BODY_BYTES = 16_384
IDLE_POLL_SECONDS = 0.25
# A slower step than this is not caught up with a burst of fast ones.
MAX_LAG_SECONDS = 0.25
# Resending an unchanged frame detects closed connections.
STREAM_RESEND_SECONDS = 5.0


class TeleopServer(ThreadingHTTPServer):
    """Steps a session in real time and shares its frames with HTTP threads."""

    def __init__(self, address: tuple[str, int], session: TeleopSession) -> None:
        """Bind ``address`` and publish the first frame."""
        handler = functools.partial(TeleopHandler, directory=str(STATIC_DIR))
        super().__init__(address, handler)
        self.session = session
        self.commands: queue.Queue[tuple[dict[str, Any], Future[dict[str, Any]]]] = (
            queue.Queue()
        )
        self.stopping = False
        self.updated = threading.Condition()
        self.version = 0
        self.jpeg = b""
        self.state: dict[str, Any] = {}
        self.publish(record=False)

    def run(self) -> None:
        """Serve until SIGINT or SIGTERM.

        The simulation runs on the calling thread, which must be the main one:
        macOS only opens OpenGL windows there.
        """
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, self.request_stop)
        threading.Thread(target=self.serve_forever, daemon=True).start()
        try:
            self.simulate()
        finally:
            self.shutdown()
            self.server_close()
            self.session.close()

    def request_stop(self, *_: object) -> None:
        """Make :meth:`simulate` return."""
        self.stopping = True

    def simulate(self) -> None:
        """Step the session at the control rate and run commands in between."""
        next_step = time.monotonic()
        while not self.stopping:
            idle = self.session.paused or self.session.done
            wait = IDLE_POLL_SECONDS if idle else next_step - time.monotonic()
            try:
                command, reply = self.commands.get(timeout=max(wait, 0.0))
            except queue.Empty:
                now = time.monotonic()
                if idle:
                    next_step = now
                    continue
                self.session.tick()
                next_step = max(next_step + 1.0 / CONTROL_HZ, now - MAX_LAG_SECONDS)
                step = self.session.tools.step_count
                if step % STEPS_PER_FRAME == 0 or self.session.done:
                    self.publish(record=True)
                continue
            try:
                name = str(command.pop("type", ""))
                self.session.execute(name, command)
            except (ValueError, RuntimeError) as error:
                reply.set_exception(error)
            else:
                self.publish(record=False)
                reply.set_result(self.state)

    def publish(self, *, record: bool) -> None:
        """Render the session and wake the streams."""
        frame = self.session.render()
        if record:
            self.session.recorder.write(frame)
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="JPEG", quality=JPEG_QUALITY)
        state = self.session.state()
        with self.updated:
            self.jpeg = buffer.getvalue()
            self.state = state
            self.version += 1
            self.updated.notify_all()


class TeleopHandler(SimpleHTTPRequestHandler):
    """Serves ``static/``, the recordings and the JSON API."""

    server: TeleopServer

    def log_message(self, format: str, *args: object) -> None:
        """Keep the terminal quiet: the page polls several times a second."""

    def end_headers(self) -> None:
        """Keep browsers from showing a page or a state from their cache."""
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def refuse_foreign_host(self) -> bool:
        """Refuse other host names on a loopback server (DNS rebinding)."""
        host = urlsplit(f"//{self.headers.get('Host', '')}").hostname
        if self.server.server_address[0] != "127.0.0.1" or host in LOOPBACK_HOSTS:
            return False
        self.send_json(HTTPStatus.FORBIDDEN, {"error": f"unexpected host {host!r}"})
        return True

    def send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        """Send ``payload`` as the whole response."""
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Serve the state, the camera stream, a recording or a page file."""
        if self.refuse_foreign_host():
            return
        path = urlsplit(self.path).path
        if path == "/api/state":
            self.send_json(HTTPStatus.OK, self.server.state)
        elif path == "/stream":
            self.send_stream()
        elif path.startswith("/recordings/"):
            name = path.removeprefix("/recordings/")
            if name not in [file["name"] for file in self.server.state["recordings"]]:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.directory = str(self.server.session.recorder.directory)
            self.path = f"/{name}"
            super().do_GET()
        else:
            super().do_GET()

    def send_stream(self) -> None:
        """Send every new frame as MJPEG until the browser disconnects."""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        server = self.server
        version = 0
        try:
            self.wfile.write(b"--frame\r\n")
            while True:
                with server.updated:
                    server.updated.wait_for(
                        lambda sent=version: server.version != sent,
                        timeout=STREAM_RESEND_SECONDS,
                    )
                    version, jpeg = server.version, server.jpeg
                # Chrome shows a frame once the boundary after it arrives.
                self.wfile.write(
                    b"Content-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%b\r\n"
                    b"--frame\r\n" % (len(jpeg), jpeg)
                )
        except ConnectionError:
            return

    def do_POST(self) -> None:
        """Run one command and reply with the new state."""
        if self.refuse_foreign_host():
            return
        if self.path != "/api/command":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        # A cross-site form cannot send this content type.
        if self.headers.get_content_type() != "application/json":
            self.send_json(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "send application/json"}
            )
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError(f"unsupported body size {length}")
            command = json.loads(self.rfile.read(length))
            if not isinstance(command, dict):
                raise ValueError("the body must be a JSON object")
            reply: Future[dict[str, Any]] = Future()
            self.server.commands.put((command, reply))
            state = reply.result()
        except (ValueError, RuntimeError) as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        else:
            self.send_json(HTTPStatus.OK, state)
