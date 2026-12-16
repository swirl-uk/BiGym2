# Web teleoperation

`bigym-teleop` serves a web page that drives a benchmark task in real time. You
use the page with a mouse. A computer-use agent such as
[OpenAI Skydive](https://learn.chatgpt.com/codex/features/skydive) can use it too, because
it sees the same camera pictures and clicks the same buttons.

The page records videos, not demonstrations. To record demonstrations, use
[VR collection](demo_collection.md).

```{image} https://bigym2.github.io/readme/teleop.webp
:alt: OpenAI Skydive drives the page and pushes a kitchen drawer closed. Sped up 2×.
:width: 100%
```

## Use a Linux server from a Mac

The simulation runs on the server, and the page opens in your Mac's browser.
The Mac needs only `ssh`.

1. In the Mac's terminal, connect to the server and forward the page's port:

   ```bash
   ssh -L 8765:127.0.0.1:8765 user@your-server
   ```

2. In that ssh session, [install BiGym 2.0](installation.md), then add the
   `teleop` extra. To record videos, also install `ffmpeg` on the server.

   ```bash
   uv sync --extra teleop
   ```

3. Start the page:

   ```bash
   MUJOCO_GL=egl uv run --no-sync bigym-teleop --task drawer_top_close
   ```

4. On the Mac, open <http://127.0.0.1:8765>.

Keep the ssh session open while you use the page. If port 8765 is in use on the
Mac, change the first number, as in `-L 9000:127.0.0.1:8765`, and open
<http://127.0.0.1:9000>.

The page has no login, and anyone who can open it can drive the robot. Leave
`--host` on its default, so that only the ssh connection reaches the page.

## Let a computer-use agent drive

Any agent that sees the screen and clicks can use the page. The steps below use
OpenAI Skydive. Skydive is a mode of the ChatGPT Mac app. OpenAI's
[Skydive page](https://learn.chatgpt.com/codex/features/skydive) lists the macOS
version, the plans, and the regions that it supports.

1. Open the page on the Mac, as described above.
2. In the ChatGPT app, press the **Skydive** button next to your profile.
3. Say or type the task, for example:

   > Use the BiGym page in my browser to push the open top drawer closed. The
   > robot can walk, so step closer if the arms cannot reach. Stop when the page
   > says Success.

## Use a Linux desktop

Follow steps 2 to 4 of the Mac instructions on the desktop itself. `MUJOCO_GL=egl` is needed only
without a display.

`bigym-teleop --help` lists the settings.

## Controls

Directions are the robot's own, so **Left** is the robot's left.

| Control | Effect |
|---|---|
| Joystick, **Fwd**, **Back**, **Left**, **Right** on an arm | Move the wrist by up to the arm step |
| **Up**, **Down** | Raise or lower the wrist by the arm step |
| **Yaw**, **Tip**, **Roll** | Rotate the wrist by 15° |
| **Open**, **Grab** | Open or close the gripper |
| **Walk** keys | Take one step or turn |
| **Stand**, **Crouch** | Raise or lower the pelvis by 3 cm |
| **Lean fwd**, **Lean back** | Tilt the torso, on tasks whose action includes the torso pitch |
| **Home** | Return the arms to their start pose |
| **Sync** | Drop the arm goals that the robot did not reach |
| **Lock wrist** | Hold the wrist orientations. When it is off, the arm solver chooses them |
| **Outside view** | Add an outside camera and show the wrist positions. The button appears only with `--allow-outside-view` |
| **Rec** | Record the camera picture. The recording continues after a **Reset** |

The height gauge shows `max` or `min` when the pelvis reaches the end of its
range. While the robot walks, the arms hold still and the page refuses arm
commands.

## Differences from the benchmark

The task, the robot, and the success check are the official ones. A success on
the page is still not a benchmark result, for these reasons:

- An episode lasts up to 30 minutes instead of the task's budget.
- The arms move more slowly than the benchmark allows.
- The pictures leave out the robot's collision meshes. In the benchmark's
  images, these meshes cast flickering shadows on the gripper's fingers.
- **Outside view** shows a camera and wrist positions that a policy does not
  get. The page shows the button only when you start `bigym-teleop` with
  `--allow-outside-view`. Without the flag, an agent that drives the page
  cannot turn the view on.
