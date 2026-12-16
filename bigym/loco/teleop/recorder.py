"""The mp4 recordings of a teleoperation session."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from bigym.vr.viewer.video import VideoSink


class Recorder:
    """Writes frames to one mp4 at a time and keeps the list of finished ones."""

    def __init__(self, directory: Path, size: tuple[int, int], fps: int) -> None:
        """Record ``(width, height)`` frames into ``directory``."""
        self.directory = directory
        self.size = size
        self.fps = fps
        self.sink: VideoSink | None = None
        self.frame_count = 0
        self.error = ""
        self.refresh()

    def refresh(self) -> None:
        """List the files on disk, newest first."""
        files = [(path.stat(), path.name) for path in self.directory.glob("*.mp4")]
        files.sort(key=lambda file: file[0].st_mtime, reverse=True)
        self.finished = [
            {"name": name, "megabytes": stat.st_size / 1e6} for stat, name in files
        ]

    @property
    def active_name(self) -> str | None:
        """File name of the running recording."""
        return None if self.sink is None else self.sink.path.name

    def start(self, label: str, frame: np.ndarray) -> None:
        """Start ``<label>_<time>.mp4`` with ``frame``."""
        if self.sink is not None:
            raise ValueError("already recording")
        path = self.directory / f"{label}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        self.sink = VideoSink(path, self.size, self.fps)
        self.frame_count = 0
        self.error = ""
        self.write(frame)

    def write(self, frame: np.ndarray) -> None:
        """Append a frame to the running recording, if any."""
        if self.sink is None:
            return
        try:
            self.sink.write(frame)
            self.frame_count += 1
        except OSError as error:  # a full disk must not end the episode
            self.error = f"{self.active_name}: {error}"
            self.sink = None

    def stop(self) -> str:
        """Finish the running recording and return its name."""
        if self.sink is None:
            raise ValueError("not recording")
        sink, self.sink = self.sink, None
        sink.close()
        self.refresh()
        return sink.path.name

    def delete(self, name: str) -> None:
        """Delete a finished recording."""
        if name not in [file["name"] for file in self.finished]:
            raise ValueError(f"no recording named {name!r}")
        (self.directory / name).unlink(missing_ok=True)
        self.refresh()
