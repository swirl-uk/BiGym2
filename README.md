<p align="center"><img alt="BiGym 2.0: Benchmarking Learned and Agent-Developed Policies for Humanoid Household Manipulation" src="https://bigym2.github.io/readme/teaser.jpg" width="100%"></p>

<p align="center">
  Zexi Zhang<sup>*</sup>, Zecheng Zhu<sup>*</sup>, Zidong Chen, Zulkhuu Tuya, Stephen James<br>
  Department of Computing, Imperial College London<br>
  <sub><sup>*</sup>Equal contribution</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.07594"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2610.07594-b31b1b.svg"></a>
  <a href="https://bigym2.github.io/"><img alt="Project page" src="https://img.shields.io/badge/Project_Page-0072b2.svg"></a>
  <a href="https://huggingface.co/datasets/SWIRL-Lab/bigym-g1-native60"><img alt="Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97_Dataset-G1_demos-ffcc4d.svg"></a>
  <a href="https://huggingface.co/datasets/SWIRL-Lab/bigym2-agent-rollouts"><img alt="Agent rollouts" src="https://img.shields.io/badge/%F0%9F%A4%97_Dataset-Agent_rollouts-ffcc4d.svg"></a>
  <a href="https://github.com/astral-sh/uv"><img alt="uv" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json"></a>
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg?logo=python&logoColor=white"></a>
  <a href="https://github.com/swirl-uk/BiGym2/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
  <a href="https://bigym2.github.io/readme/wechat.png"><img alt="WeChat group" src="https://img.shields.io/badge/WeChat-%E4%BA%A4%E6%B5%81%E7%BE%A4-07c160.svg?logo=wechat&logoColor=white"></a>
  <a href="https://discord.gg/5XaAzmWQtK"><img alt="Discord" src="https://img.shields.io/badge/Discord-BiGym_2.0-5865f2.svg?logo=discord&logoColor=white"></a>
</p>

BiGym 2.0 brings [BiGym](https://github.com/NeuracoreAI/bigym) to a walking humanoid. A Unitree G1 performs household tasks while NVIDIA's frozen GR00T-WBC policy keeps it balanced and walking inside every environment step. The same controller runs during VR data collection, training and evaluation.

<p align="center"><img alt="Left, BiGym: the H1 pelvis is commanded directly and the legs play back an animation. Right, BiGym 2.0: GR00T-WBC walks and balances the G1." src="https://bigym2.github.io/readme/fig2_bigym_to_bigym2.gif" width="100%"></p>

## What you can do

- **[Let a computer-use agent drive a humanoid](#drive-a-humanoid-with-a-computer-use-agent)**: an agent such as OpenAI Skydive clicks the buttons of a web page, and the simulated G1 moves. You can also drive it with your own mouse.
- **[Benchmark a coding agent](#coding-agent-benchmark)**: an LLM in a harness such as Codex or Claude Code writes `policy.py` from one demonstration video and is scored on the same 100 hidden seeds as learned policies.
- **[Study agent-written policies](#agent-rollouts)**: replay the 5,400 scored episodes of the paper's agent sessions, with the program lines each step ran.
- **[Train a policy](#train-a-policy)** on 60 human VR demonstrations for each of the [20 tasks](#tasks), and score it on 100 fixed seeds with bit-exact replay.
- **[Watch demonstrations and agent episodes in 3D](#demonstrations)** in the browser with `bigym-view`.
- **[Re-render the demonstrations](#demonstrations)** at another resolution, such as 224×224 for a VLA.
- **[Record your own VR demonstrations](#collect-your-own-demonstrations)** with a Meta Quest 3, in the environment the benchmark evaluates in.
- **[Add tasks and lower-body controllers](#add-your-own-tasks)** from your own package.

## News

- **[2026/12/15]** 🕹️ [Drive a humanoid with a computer-use agent](#drive-a-humanoid-with-a-computer-use-agent) such as OpenAI Skydive: `bigym-teleop` serves a web page where the agent, or you, can drive the G1.
- **[2026/10/08]** 🎉 BiGym 2.0 is released! The code, **1,200** human VR demonstrations of 20 tasks and **5,400** coding-agent evaluation episodes are all public. Paper on [arXiv](https://arxiv.org/abs/2610.07594).

## Drive a humanoid with a computer-use agent

<p align="center"><img alt="The bigym-teleop page: the robot's cameras in the middle, the left arm's controls in blue, the right arm's in orange. The robot walks up to a kitchen drawer and pushes it closed." src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/teleop.webp" width="100%"></p>

A computer-use agent, such as [OpenAI Skydive](https://learn.chatgpt.com/codex/features/skydive), sees your screen and uses your mouse. `bigym-teleop` gives it a robot to drive. The command serves a web page with the robot's cameras and buttons for the arms, the grippers, and the walk. The agent looks at the cameras and clicks the buttons, and it needs no plugin or API. The page shows **Success** when the task's official check passes.

In the recording above, a script moves the mouse. It plays at 3× speed.

### Set it up on a Mac

The simulation runs on a Linux server. The Mac needs only `ssh`, a browser, and the agent.

1. In the Mac's terminal, connect to the server. `-L` makes the server's page available on your Mac.

   ```bash
   ssh -L 8765:127.0.0.1:8765 user@your-server
   ```

2. In that ssh session, install BiGym 2.0 with [uv](https://docs.astral.sh/uv/) and start the page.

   ```bash
   git clone https://github.com/swirl-uk/BiGym2.git && cd BiGym2
   uv sync --extra teleop
   MUJOCO_GL=egl uv run --no-sync bigym-teleop --task drawer_top_close
   ```

3. On the Mac, open <http://127.0.0.1:8765>. Keep the ssh session open while you use the page.

4. Give your agent the task. In Skydive, press the **Skydive** button next to your profile in the ChatGPT app, then say or type:

   > Use the BiGym page in my browser to push the open top drawer closed. The robot can walk, so step closer if the arms cannot reach. Stop when the page says Success.

OpenAI's [Skydive page](https://learn.chatgpt.com/codex/features/skydive) lists the macOS version, the plans, and the regions that Skydive supports.

### Drive it yourself

Click the same buttons with your mouse. If you sit at a Linux desktop, skip step 1. The [web teleoperation guide](https://bigym2.github.io/docs/teleop.html) lists every control.

## Roadmap

- [x] Code, 20 tasks and the evaluation protocol
- [x] 1,200 human VR demonstrations
- [x] 5,400 coding-agent evaluation episodes
- [ ] WebXR teleoperation from macOS, Apple Vision Pro or the Quest browser
- [ ] PyPI release
- [ ] Public leaderboard

## Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # uv, if you don't have it yet
git clone https://github.com/swirl-uk/BiGym2.git && cd BiGym2
uv sync
```

This installs the environments, the GR00T-WBC lower body, the demonstration loader and the evaluation protocol. The coding-agent benchmark, web and VR teleoperation and LeRobot export need extras, listed in [Installation](https://bigym2.github.io/docs/installation.html).

## Tasks

<details>
<summary><b>All 20 tasks</b>: instructions and source</summary>
<br>

<table>
<tr><th colspan="3" align="left">Reaching</th></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/reach_target.py"><code>reach_target_single</code></a></td><td>Reach the target with the left wrist.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/reach_target_single.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/reach_target.py"><code>reach_target_multi_modal</code></a></td><td>Reach the target with either wrist.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/reach_target_multi_modal.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/reach_target.py"><code>reach_target_dual</code></a></td><td>Reach the two targets, one with each wrist.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/reach_target_dual.jpg" width="160"></td></tr>
<tr><th colspan="3" align="left">Table-top</th></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/move_plates.py"><code>move_plate</code></a></td><td>Move the plate between two draining racks.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/move_plate.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/move_plates.py"><code>move_two_plates</code></a></td><td>Move two plates simultaneously from one draining rack to the other.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/move_two_plates.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/manipulation.py"><code>flip_cup</code></a></td><td>Flip the upside-down cup to an upright position.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/flip_cup.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/manipulation.py"><code>flip_cutlery</code></a></td><td>Take the cutlery from the holder, flip it, and place it back.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/flip_cutlery.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/manipulation.py"><code>stack_blocks</code></a></td><td>Move blocks across the table and stack them in the target area.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/stack_blocks.jpg" width="160"></td></tr>
<tr><th colspan="3" align="left">Dishwasher</th></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/dishwasher.py"><code>dishwasher_close</code></a></td><td>Push back all trays and close the door of the dishwasher.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/dishwasher_close.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/dishwasher_cups.py"><code>dishwasher_load_cups</code></a></td><td>Move the cups from the table into the dishwasher's upper tray.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/dishwasher_load_cups.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/dishwasher_cutlery.py"><code>dishwasher_load_cutlery</code></a></td><td>Move the cutlery from the holder on the table into the dishwasher's cutlery basket.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/dishwasher_load_cutlery.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/dishwasher_plates.py"><code>dishwasher_load_plates</code></a></td><td>Move the plates from the rack into the dishwasher's lower tray.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/dishwasher_load_plates.jpg" width="160"></td></tr>
<tr><th colspan="3" align="left">Kitchen counter</th></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/cupboards.py"><code>drawer_top_open</code></a></td><td>Open the top drawer of the kitchen cabinet.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/drawer_top_open.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/cupboards.py"><code>drawer_top_close</code></a></td><td>Close the top drawer of the kitchen cabinet.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/drawer_top_close.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/pick_and_place.py"><code>pick_box</code></a></td><td>Pick up the box from the side table and place it on the counter.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/pick_box.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/pick_and_place.py"><code>put_cups</code></a></td><td>Pick up the cups from the table and put them into the closed wall cabinet.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/put_cups.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/pick_and_place.py"><code>saucepan_to_hob</code></a></td><td>Take the saucepan from the closed cabinet and place it on the hob.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/saucepan_to_hob.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/pick_and_place.py"><code>sandwich_remove</code></a></td><td>Remove the sandwich from the frying pan.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/sandwich_remove.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/cupboards.py"><code>wall_cupboard_open</code></a></td><td>Open the doors of the wall cabinet.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/wall_cupboard_open.jpg" width="160"></td></tr>
<tr><td><a href="https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/cupboards.py"><code>wall_cupboard_close</code></a></td><td>Close the doors of the wall cabinet.</td><td><img src="https://raw.githubusercontent.com/swirl-uk/BiGym2/main/docs/images/tasks/wall_cupboard_close.jpg" width="160"></td></tr>
</table>
</details>

## Demonstrations

The demonstrations are on Hugging Face at [`SWIRL-Lab/bigym-g1-native60`](https://huggingface.co/datasets/SWIRL-Lab/bigym-g1-native60), one LeRobot v3 dataset per task. `env.get_demos()` downloads a task's demonstrations on first use. To fetch them ahead of time:

```bash
uv run bigym-download --list                            # published tasks
uv run bigym-download --task move_plate pick_box        # these tasks only
uv run bigym-download --all                             # every task
```

Both go through the Hugging Face cache (`~/.cache/huggingface`), so nothing downloads twice. `bigym-download --local-dir PATH` writes to a folder instead.

`uv run bigym-view` opens a browser viewer with a task dropdown. `--task move_plate` picks the task it opens first, and `--demo-dir PATH` opens a local folder.

`bigym-rerender-lerobot` re-renders a task's cameras at another resolution from the simulator state of each frame, and writes a copy of the task:

```bash
uv sync --extra lerobot
uv run bigym-rerender-lerobot --task move_plate --size 224 224   # into bigym-g1-native60-224/move_plate
```

More in [Demonstrations](https://bigym2.github.io/docs/demonstrations.html).

## Coding-agent benchmark

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://bigym2.github.io/readme/agent_protocol_dark.gif">
    <img alt="Coding-agent protocol" src="https://bigym2.github.io/readme/agent_protocol_light.gif" width="100%">
  </picture>
</p>

A coding agent gets a one-sentence task description, a video of one human demonstration and 101k environment steps. It writes `policy.py`, which is scored on the same 100 evaluation seeds as the learned policies.

```bash
uv sync --extra agent
export OPENAI_API_KEY=<your-key>
uv run bigym-download --agent --task move_plate   # the demonstration video and task metadata, about 4 MB
uv run bigym-agent run --task move_plate --harness codex --model gpt-6-astra --effort high
```

Running agents does not need the training demonstrations: `--agent` skips them (68 MB for all 20 tasks instead of 29 GB), and `run` downloads the same files itself if you skip that step. The harness runs in Docker on a Linux host with an NVIDIA GPU and ffmpeg. With `--harness claude`, set `ANTHROPIC_API_KEY` instead. To compare with the paper, keep every setting at its default and use the paper's LLMs and harness versions, listed in [Reproducing the paper's results](https://bigym2.github.io/docs/agent.html#reproducing-the-paper-s-results). Setup and results are in [Coding-agent benchmark](https://bigym2.github.io/docs/agent.html).

### Agent rollouts

Every evaluation episode of the paper's agent sessions is in [`SWIRL-Lab/bigym2-agent-rollouts`](https://huggingface.co/datasets/SWIRL-Lab/bigym2-agent-rollouts): two agents, nine tasks, three sessions each and 100 seeds, with the simulator state, the actions and the program lines each step ran. To watch one task's episodes:

```bash
uv run hf download SWIRL-Lab/bigym2-agent-rollouts --repo-type dataset --include "episodes/move_plate/*" --local-dir bigym2-agent-rollouts
uv run bigym-view --demo-dir bigym2-agent-rollouts/episodes/move_plate
```

## Train a policy

`examples/train_act.py` trains a small ACT on a task's demonstrations, scores it on the 100 evaluation seeds and records episodes you can watch:

```bash
uv run --with torch --with imageio-ffmpeg python examples/train_act.py --task move_plate --record 3
uv run bigym-view --demo-dir act_runs/move_plate     # the recorded episodes in 3D, next to their mp4s
```

The policy is saved to `act_runs/move_plate/policy.pt`, and `--load` evaluates or records it again without training. `--help` lists the options.

## Collect your own demonstrations

`bigym-collect` records VR demonstrations with a Meta Quest 3 in a task's official environment, the way every released demonstration was recorded. It runs on Linux:

```bash
uv sync --extra vr --extra agent
uv run --no-sync bigym-collect --task move_plate
uv run bigym-view --demo-dir bigym_demos             # play back what you recorded
```

Headset setup is in [Demo collection](https://bigym2.github.io/docs/demo_collection.html).

## Add your own tasks

`register_task` and `register_backend` add tasks and lower-body controllers from your own package. `make`, the evaluation runner and `bigym-view` then run them like the built-in ones, and `bigym-collect` records demonstrations of your tasks. See [Building on BiGym 2.0](https://bigym2.github.io/docs/extending.html).

## Documentation

| Guide | Contents |
|---|---|
| [Getting started](https://bigym2.github.io/docs/getting_started.html) | First environment, action layout, demonstrations |
| [Tasks](https://bigym2.github.io/docs/tasks.html) | Success conditions, reset randomisation, episode budgets |
| [Official configuration](https://bigym2.github.io/docs/official_configuration.html) | Configuration, evaluation protocol, seeds, result records |
| [Demonstrations](https://bigym2.github.io/docs/demonstrations.html) | Downloading, loading and converting the demos |
| [Coding-agent benchmark](https://bigym2.github.io/docs/agent.html) | Sandbox, harnesses, scoring |
| [Demo collection](https://bigym2.github.io/docs/demo_collection.html) | Recording your own VR demonstrations |
| [Building on BiGym 2.0](https://bigym2.github.io/docs/extending.html) | Your own tasks and controllers in a separate package |
| [FAQ](https://bigym2.github.io/docs/faq.html) | Common errors and their fixes |

The documentation is also published at <https://bigym2.github.io/docs/>.

## Built on BiGym 2.0

Papers and projects that use BiGym 2.0 are listed on the [Research](https://bigym2.github.io/docs/research.html) page. Open a pull request or an issue to add yours.

## Citation

```bibtex
@article{zhang2026bigym2,
  title   = {BiGym 2.0: Benchmarking Learned and Agent-Developed Policies for Humanoid Household Manipulation},
  author  = {Zhang, Zexi and Zhu, Zecheng and Chen, Zidong and Tuya, Zulkhuu and James, Stephen},
  journal = {arXiv preprint arXiv:2610.07594},
  year    = {2026}
}
```

Please also consider citing [BiGym](https://arxiv.org/abs/2407.07788):

```bibtex
@article{chernyadev2024bigym,
  title   = {BiGym: A Demo-Driven Mobile Bi-Manual Manipulation Benchmark},
  author  = {Chernyadev, Nikita and Backshall, Nicholas and Ma, Xiao and Lu, Yunfan and Seo, Younggyo and James, Stephen},
  journal = {arXiv preprint arXiv:2407.07788},
  year    = {2024}
}
```

## Acknowledgements

We thank [Nikita Chernyadev](https://github.com/chernyadev) and the other authors of [BiGym](https://github.com/NeuracoreAI/bigym), whose tasks, scenes and code BiGym 2.0 builds on.

## License

The code is released under the [Apache 2.0 License](https://github.com/swirl-uk/BiGym2/blob/main/LICENSE). Bundled third-party components keep their own licenses:

- Robot model: the Unitree G1 description (BSD-3-Clause) in the MuJoCo packaging of [AMO](https://github.com/OpenTeleVision/AMO) (Apache-2.0). See [`bigym/envs/xmls/g1/`](https://github.com/swirl-uk/BiGym2/tree/main/bigym/envs/xmls/g1).
- Scene props: CC0 or CC BY 4.0. See [the attributions](https://github.com/swirl-uk/BiGym2/blob/main/bigym/envs/xmls/3D_MODELS_ATTRIBUTION.md).
- GR00T-WBC weights: NVIDIA's, redistributed under the NVIDIA Open Model License. See [`NOTICE`](https://github.com/swirl-uk/BiGym2/blob/main/NOTICE) and [`THIRD_PARTY_NOTICES.md`](https://github.com/swirl-uk/BiGym2/blob/main/THIRD_PARTY_NOTICES.md).
