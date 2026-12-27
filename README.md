# Humanoid Harness

[RobotTools](harness/tools.py) exposes G1 sensing, geometry, kinematics and motion through a Python object named `robot`. [HumanoidDojoAdapter](adapter/adapter.py) runs the MuJoCo simulation, [SONIC](../SONIC/README.md) whole-body control, RGB-D rendering and the official HumanoidDojo online outcome monitor.

## Local dependencies

[Runtime paths](config/paths.py) are relative to the harness checkout. Keep the following directories next to it.

| Directory | Local contents |
| --- | --- |
| `SONIC/` | `envs/eval-sim/` and the GEAR-SONIC models in `gear_sonic_deploy/` (snapshot `cc80d505b7e055fd6ae26426ae8bfa0a74c26011`) |
| `HumanoidDojo-Benchmark/` | Official checkout tested at `4ff6e0e9dda2a20cf4fe0cf493621d03de362947` |
| `HumanoidDojo-Assets/` | Scene assets, robot models and meshes |
| `ARDY/` | Upstream checkout in `ardy/` tested at `e706e27acc88070918308a10922b8f7174d0825e`, worker environment in `.venv/` and weights in `checkpoints/ARDY-G1-RP-25FPS-Horizon52/` |
| `SAM3-Service/` | Local segmentation service for `robot.find()` |

The [ARDY worker](harness/planner/worker.py) loads the [motion generator](harness/planner/generate.py) from this repository. The worker uses the local text encoder cache and runs offline.

## Run

Run either command from the repository root with a signed-in local Codex CLI. The entry points use the adjacent `SONIC/envs/eval-sim` Python environment when installed. The adapter loads the instruction for the public Full40 task ID.

| Command | Purpose |
| --- | --- |
| `python collect.py --task H07` | Search with rollback, then record and verify one successful demonstration |
| `python run.py --task H07` | Evaluate in real time while the simulator continues during inference |

### Evaluate a policy

Use [run.py](run.py) for a single live episode. Pass `--viewer` to see the MuJoCo scene or `--viser` for the live camera and FK views.

Both commands accept `--max-turns` (default 50). The online monitor allows up to 180 seconds of simulation time per trajectory. Headless runs default to EGL.

The runner uses Linux user namespaces, Bubblewrap (`/usr/bin/bwrap`) and `libseccomp.so.2`. This setup was tested on Ubuntu 22.04 with the adjacent Python 3.11 environment and the standalone Codex CLI 0.179.0. Sandbox startup failure stops the episode.

### Collect a demonstration

Git tracks each task's `demos/<task>/experience.json`. Before collecting on a fresh checkout, copy the matching `episode_000000.png` and `episode_000001.png` reference sheets into that same directory. The images, raw demonstrations and `rollouts/` stay local.

```bash
python collect.py --task H07 --max-turns 50
```

1. [Search](harness/search.py) starts with the task demonstrations and a live observation. Only `robot.move()` advances the simulation. Each physical turn creates a checkpoint before the movement. Search holds Action78 samples in memory.
2. Codex reviews the new views and chooses whether to continue or rewind. Set `rewind_to` to a turn listed in `search.checkpoints` to discard that turn and all its descendants. The host also rewinds a movement if its cell fails or the task ends unsuccessfully. A [checkpoint](adapter/checkpoint.py) restores physics, scene effects, SONIC state, measured ARDY history and the online monitor. The next turn receives fresh images and `search.restored`. The conversation persists across rewinds. The Python interpreter and cached masks are cleared.
3. On online success, [collection](harness/collection.py) plays the surviving actions in a fresh scene and records only the selected movement labels. A separate [replay](harness/replay.py) checks the saved action stream, measured states, frame count and online result before the episode is moved into `rollouts/<task>/`.
4. Each policy response consumes one turn, including observations and rewinds. If the turn budget runs out, the CLI exits with status 1 and creates no episode. Progress goes to stderr. The final JSON goes to stdout.

On the first collection turn, Codex studies two [official teleoperation demonstrations](https://huggingface.co/datasets/HumanoidLab/HumanoidDojo/tree/40ac5eceae431d9e6c55fd044b380a146c682b39) under [demos/](demos/), indexed by the public `--task` ID. Each task contains Humanoid-Main 30 Hz episodes 0 and 1. Each PNG pairs 16 chronological ego frames from the MP4 with G1 poses reconstructed from the corresponding Parquet joint angles and projected gravity. The poses show body configuration without absolute position or heading. See the [search rules](agent/prompts/search.md).

Each successful, nonempty collection saves `rollouts/<task>/episode_<number>/whole_body.mp4` next to `dataset/`. This third-person view follows the robot at 1280 × 720 and 50 fps. Frame numbers match the training cameras and pre-action states. The CLI and `result.json` give the path in `whole_body_video`. This review video stays outside the policy inputs and the LeRobot dataset.

[EpisodeWriter](harness/dataset.py) publishes one [LeRobot v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) dataset per successful run at `rollouts/<task>/episode_<number>/dataset/`. The CLI reports `dataset` and `frames`. Only episodes with online status `SUCCESS` and at least one recorded frame publish a dataset and a whole-body video. The supplied environment has PyArrow 20.0.0 and pandas 2.3.3. The host provides FFmpeg with libx264 and ffprobe.

| Stream | Contents |
| --- | --- |
| `data/chunk-000/file-000.parquet` | One row every 20 ms. The timestamp starts at zero. `observation.state` has 43 joint angles and projected gravity. `action` has 64 SONIC values and 14 finger targets. Joint velocities follow the same 43-joint order as the state. The two IMU fields contain angular velocity and linear acceleration. See [joint ordering](../SONIC/README.md). |
| `videos/observation.images.{ego,left_wrist,right_wrist}/` | Synchronized 50 Hz H.264 RGB streams. Ego is 640 × 360 and each wrist is 640 × 480. |
| `meta/turns.parquet` | One row per retained movement turn. Replayed numeric actions have an empty Python code field. `from_frame` is inclusive and `to_frame` exclusive. `source.turn` links frames to one-based turns in `cells.jsonl`. Turn zero denotes direct action replay. |
| `language_persistent` | A new `plan` and its start time, stored as a structured list in the turn table and a JSON string on each frame of that turn. Count it once at `from_frame`. Turns with a null plan or zero frames have an empty list. |
| `meta/initial.npz` | Private initial MuJoCo integration state and hand targets for local replay. The agent never receives this file. |

### Verify and replay

[Replay](harness/replay.py) checks frame indices, all three video timelines and the recorded state before each control step. It restores the initial conditions once and sends saved 78-value actions to SONIC. It never runs recorded Python code. Append `--viewer` for a native window.

After a collection run, use the `dataset` path printed by the CLI. For example, to replay the first H01 collection, run the following command.

```bash
../SONIC/envs/eval-sim/bin/python -B -m harness.replay rollouts/H01/episode_00001/dataset
```

Use `--hold-steps N` to repeat the final action for N additional control steps while the task remains active. These steps leave the saved dataset unchanged. When older recordings extend beyond the current stop point, replay verifies the remaining states and preserves the original online decision.

### Ego, wrist and FK views in Viser

Run with `--viser` and open the local URL printed in the terminal, usually [127.0.0.1:8080](http://127.0.0.1:8080/). The viewer uses `viser==1.1.1` in the `eval-sim` environment.

```bash
../SONIC/envs/eval-sim/bin/python run.py --task H01 --viser
```

With `--viser` alone, the CLI defaults to EGL. To also open the native MuJoCo window on a desktop, leave `MUJOCO_GL` unset and pass `--viewer --viser`.

- **Live** streams the first-person RGB image, both wrist images side by side, FK panels and an interactive 3D G1 at the same simulation time. The 3D grid is a torso-relative reference.
- **Agent** holds the observation used for the latest policy call between policy calls. Rotate or zoom the 3D model freely. Browser camera controls affect only the interactive view.
- Every Codex turn starts with four live views, even with Viser off. The first three come from the ego, left wrist and right wrist cameras. The fourth is a [fixed FK image](harness/kinematics/viewer.py). The FK panels show the upper body from above and from the right, plus close-ups of both hands. They use only measured joint angles and the G1 model. Palm XYZ values are in metres in the torso frame.

To review an episode with the **Turn** slider, run the [replay viewer](harness/viser_viewer.py). It reads saved camera images and reconstructs missing FK views from the joint angles in older recordings. The wrist panel appears only for turns with recorded wrist views. Replay leaves the episode unchanged and runs without Codex or task simulation.

```bash
MUJOCO_GL=egl ../SONIC/envs/eval-sim/bin/python -m harness.viser_viewer rollouts/H01/episode_00001 --port 8081
```

## Codex agent

[Agent](agent/agent.py) starts a fresh [Codex session](https://developers.openai.com/codex/noninteractive/) for each episode. It joins the numbered Markdown files in [agent/prompts/](agent/prompts/) in filename order. The isolated CLI reads the assembled system prompt from the episode's private `system.md` via [`model_instructions_file`](https://learn.chatgpt.com/docs/config-file/config-reference). The first user message contains the task instruction and initial observation. Recorder saves the expanded system prompt in both `metadata.json` and `transcript.json`.

[The body description](agent/prompts/02_body.md) includes a [kinematic URDF](agent/body.py) generated from the local `g1_29dof_with_hand.urdf`. It preserves all 54 links and 53 joints, including the fixed palm offsets. The G1 robot MJCF supplies the simulated waist and shoulder offsets and thumb limits. The prompt omits meshes, inertial properties, collisions and scene data. Use this description for kinematics only. To inspect the exact XML from this directory, run

```bash
../SONIC/envs/eval-sim/bin/python -c 'from agent.body import kinematic_urdf; print(kinematic_urdf())'
```

Each call sends the synchronized RGB and FK images, measured state, turn number and previous execution output and error. The agent resumes the same session by `thread_id`, which is included in the final JSON. Codex manages the conversation history.

The [base response schema](agent/action.schema.json) requires three fields in a single reply. `content` logs the current operation. `plan` describes the visible situation and next physical goal in English when motion begins, the subtask changes, the user intervenes or the robot starts a recovery. A movement to reveal an obscured contact point also gets a label. If a new view changes the next action, label that action with the visible cue and correction. Observation alone, routine continuation and code fixes use `null`. Only `plan` supplies the training annotation. Action and observation turns require executable Python in `code`. Search adds `stage` and `rewind_to`. A rewind takes an empty `code` string and a null `plan`. The environment determines completion. While a task appears complete, the agent should preserve the goal and allow time for stability checks.

### Task experience during collection

The [retriever](agent/experience.py) loads `demos/<task>/experience.json` once per episode. The graphs implement the conditional lessons described in [HumanoidDojo, section 5](https://arxiv.org/html/2612.11989v1#S5). The local graph format, phase choices and retrieval procedure are specific to this harness.

- Each node gives an observable condition, action guidance, a typical successor and a conditional recovery action with a destination. Recovery options are inferred suggestions. A null successor means to preserve the goal until the environment finishes.
- The two examples per node identify the source episode, one-based tile in its 4×4 sheet, zero-based video frame, time in seconds, left and right knee angles and pelvis pitch in degrees. The examples come from the two local 30 Hz recordings. The agent gets the visual references and guidance. It controls the robot from live observations.
- On turn zero the entry node anchors retrieval and images 5 and 6 show both full sheets. Later turns use the last selected stage, its successor and its recovery destination, removing duplicates. Image 5 pairs the corresponding A and B tiles in lesson order. The private session caches these strips.
- In the same call that produces the action, Codex selects a collection-only `stage` from the task's node IDs based on the current observation. It can stay, advance, go back or select another stage when a move crosses multiple stages. This selection anchors the next retrieval. For [R03](demos/R03/experience.json), selecting `insert` retrieves `insert`, `release` and `carry` on the following turn.
- The zero-based `experience_stages` trace in `metadata.json` lets you compare stage choices with the recorded live pictures. Demonstrations and stage IDs stay outside the LeRobot dataset. Evaluation uses the original three response fields and four live views alone.

### Isolation

The simulator and evaluator stay in the host process. The policy receives the instruction, measured state, RGB and FK images and execution feedback. Object poses, scene files and task outcome evidence stay on the host.

| Component | Access |
| --- | --- |
| [Codex CLI](agent/isolation.py) | Private working directory and session storage, current RGB and FK images, collection reference images, response schema, read-only login file and network access for model inference. The project, other sessions and the rollout directory are outside the mount namespace. |
| [Python worker](harness/worker.py) | A separate interpreter with NumPy, `interpolate` and a robot proxy. After startup, a seccomp allowlist blocks opening files, creating sockets, spawning processes and executing programs. An existing private socket connects the worker to the host. |
| [Robot RPC](harness/rpc.py) | The host accepts JSON requests for the documented robot methods. It checks arguments, limits joint commands to arms and fingers and returns measurements or computed results. The worker never gets a reference to MuJoCo or the evaluator. |

The trusted CLI retains network access and uses the local file-based Codex login. It receives the configured model name and shell proxy settings. When the shell sets neither `HTTPS_PROXY` nor `ALL_PROXY` (including lowercase variants), the host uses `/usr/bin/proxy` from `libproxy-tools`, if installed, to look up the desktop HTTP(S) proxy for ChatGPT. Shell tools, apps, plugins, browser access, web search and subagents are disabled. Unexpected tool events invalidate the episode. The private CLI session is temporary. Use the recorded transcript to review the run later.

Custom Python policy callbacks run on the host and must be trusted. Isolation applies to the built-in Codex client and to the Python source returned by the policy. Direct adapter use and standalone demos are outside this boundary.

## Episode records

[Recorder](harness/recorder.py) saves each run under `rollouts/<task>/episode_00001/` and increments the episode number for subsequent runs. The final CLI output includes the absolute `episode_dir`. In Python, pass `rollouts_dir` to `Runner` or `harness.search.collect` to change the root directory.

| File | Contents |
| --- | --- |
| `metadata.json` | Task, instruction, prompt, configured Codex model, session ID, scene, MuJoCo version, control period and action runtime |
| `pictures/000.png` | The first ego RGB frame sent to Codex. Depth stays in the simulator. |
| `pictures/000_left_wrist.png` | Left wrist RGB, 640 × 480 |
| `pictures/000_right_wrist.png` | Right wrist RGB, 640 × 480 |
| `pictures/000_fk.png` | The corresponding FK image sent to Codex |
| `transcript.json` | Prompt, observations, image references, Python actions and execution feedback in conversation order |
| `cells.jsonl` | One line per executed cell with `image`, `left_wrist_image`, `right_wrist_image` and `fk_image` paths, `content`, `plan`, `code`, output, error and three simulation timestamps in seconds |
| `search.json` | Search trials and independent replay result for a verified collection. The `kept` flag in Codex trials identifies the selected movements. |
| `result.json` | Stop reason, final measured state, online outcome, success flag, dataset paths and any episode-level error |

During evaluation the runner records one synchronized set of four PNGs per policy call. Search keeps the live views temporary and regenerates the pictures at the start of each retained turn during recording. The CLI returns the session ID and response through JSONL. During evaluation, camera and FK rendering, recording and image encoding run outside the simulation lock.

In `cells.jsonl`, `observation_time` is the timestamp of the input frame and robot state. `execution_start_time` and `execution_end_time` bracket the Python cell. In evaluation, the difference between observation and execution start includes image encoding, inference and scheduling. In collection, these timestamps match. A fast cell can start and end in the same control period.

The transcript stores the execution log in `assistant.content`, the optional label in `assistant.plan` and each executed snippet as a single `python` tool call for the [Fast-RUA exporter](https://github.com/roboterax/Fast-RUA/blob/main/sft/scripts/export_episodes_to_sft.py). The exporter numbers assistant turns from one, so cell 1 references `pictures/000.png`. The evaluation runner marks late replies and replies with missing or blank code as discarded and preserves their content without a tool call. Failed real-time evaluations remain available for analysis. Collection publishes only verified successes.

## Real-time evaluation runner

[Runner](harness/runner.py) resets the adapter, calls a policy repeatedly, executes each returned Python snippet and finalizes the task. The caller owns the adapter's lifetime.

```python
from adapter import HumanoidDojoAdapter
from agent import Agent
from harness import Runner

with HumanoidDojoAdapter(task="H01") as adapter:
    agent = Agent()
    result = Runner(adapter).run(agent, rgbd=True)
```

In evaluation, [Simulation](harness/simulation.py) runs a background control thread, targeting 50 Hz with or without the viewer. Each cycle advances MuJoCo by ten 2 ms steps. SONIC and the online monitor continue while the policy is thinking or a snippet is computing. A move runs for the requested number of control cycles. Adjacent velocity commands share gait context. If no new move arrives, the controller finishes the step and stops. Finger targets persist.

- Each run starts a fresh Python namespace with `robot`, `np` and `interpolate`. Variables and functions persist across turns.
- The policy receives a zero-based `turn`, task `instruction`, current `state`, and the previous snippet's combined stdout/stderr in `output` and exception text in `error`. With `rgbd=True`, the runner supplies a synchronized `frame` with `rgb`, `depth`, `left_wrist`, `right_wrist` and `fk`. The saved PNG paths are `image_path`, `left_wrist_image_path`, `right_wrist_image_path` and `fk_image_path`. Otherwise the frame and paths are `None`. A later `robot.state()` or `robot.look()` reads the live simulation.
- The episode ends when the environment finishes, the viewer closes or the turn limit is reached (default 50). A policy returning `None` or blank code consumes one turn and receives an error on the next turn. The official online monitor determines both the stop point and task success. If the episode ends during inference, the runner waits for the policy to return and discards its response. The result contains `stop_reason`, a list of executed `turns`, final `state` and the online `outcome` summary. Free scenes have no task outcome.
- The [sandbox](harness/sandbox.py) runs one interpreter per episode with a 512 MiB address space limit and a 30-second CPU budget. The host allows 15 seconds of worker response time per cell, excluding time spent serving robot calls. Snippet output is capped at 65,536 characters. A failed snippet can leave variables and robot actions in effect. Policy exceptions propagate after finalization.

## Python tools

The runner exposes `RobotTools` as `robot`. For manual stepping, use `RobotTools(adapter)` directly. In this mode only actions advance time.

```python
from adapter import HumanoidDojoAdapter
from harness import RobotTools

with HumanoidDojoAdapter(task="H01") as adapter:
    adapter.reset()
    robot = RobotTools(adapter)
    frame = robot.look()
    point = robot.pixel_to_torso(320, 240)
    target = robot.palm_pose("left")
    target[:3, 3] += [0.04, 0.0, 0.06]
    obs = robot.move(duration=1.0, constraints={"left_hand": {"pose": target}})
    measured = robot.palm_pose("left")
    result = adapter.finish()
```

Queries read the current state without requesting extra steps. Positions are in metres relative to `g1_torso_link`.

| Tool | Result |
| --- | --- |
| `state()`, `look()` | Current robot observation or synchronized ego RGB-D and wrist RGB images |
| `find(cam, text, *, threshold=0.5)` | SAM 3 instance masks for the selected camera, sorted by decreasing score |
| `hull(masks, *, voxel=0.01, bounds=...)` | Visual hull from two or three simultaneous silhouettes in torso coordinates |
| `pixel_to_torso(u, v)`, `torso_to_pixel(xyz)` | Visible surface at a current pixel or image coordinates of a torso point |
| `pointcloud(mask=None)` | Torso points from a saved ego detection or live depth with an optional boolean mask |
| `palm_pose(side)` | Measured 4×4 palm pose for `"left"` or `"right"` |
| `solve_palm(side, target)` | Seven joint targets for a position or pose, or `None` |
| `solve_palms(left_target, right_target)` | Fourteen arm targets from one state snapshot, or `None` if either arm has no solution |

### Whole-body motion

`robot.move(text=None, *, duration=1.0, velocity=None, constraints=None, joints=None, fingers=None, seed=0)`
runs simultaneous goals and returns the measured observation. See the [complete API](agent/prompts/05_api.md#motion).
The control rate is 50 Hz. The specified duration includes the entire action.

- A planar velocity without text or timed constraints uses SONIC's gait planner.
- A direct hand dictionary targets a torso-relative palm. A list of timed hand keyframes targets the wrist in the starting ground frame.
- Named arm targets, palm IK and Dex3 finger angles share the body timeline. To constrain a palm through another movement, pass `{"hold": True}` for that hand. Other arms can follow the generated movement. Finger targets persist until changed.
- English text or timed constraints use ARDY. With either, velocity defines soft root waypoints. Explicit root waypoints and velocity describe the same channel and cannot both be set.

The first generated move starts a local worker in `../ARDY/.venv` with the cached text encoder and G1 checkpoint. Runner releases the models at episode end. Manual callers should call `robot.close()` when done.

### ARDY keyframes and continuation

Positions use the starting pelvis projection on the floor as the origin, with X forward, Y left and Z up. Link rotations are absolute roll, pitch and yaw in radians about fixed XYZ axes. Use the G1 model's body links, including `torso_link` and `pelvis`, with or without the `g1_` prefix. Wrist and ankle targets refer to link origins. Constraints guide the model and execution may deviate.

For `full_body` keyframes supply `{"t": 0, "joints": {}}` with optional named joint overrides, an ordered vector of 29 body angles in the same field, or `{"t": 0, "qpos": [...]}` with XYZ, a WXYZ quaternion and 29 angles in [ARDY G1 XML order](../ARDY/ardy/ardy/assets/skeletons/g1skel34/xml/g1.xml). Use the separate `fingers` field for Dex3.

The adapter keeps the last 196 measured body poses at 25 Hz, including pelvis position and orientation in a local ground frame. The worker encodes these as ARDY motion features and passes them to `autoregressive_step(init_history_sequence=...)`. History is cropped to whole tokens within the model window. At startup the first pose fills the missing samples in the first token. Only predicted frames are executed. The adapter unwraps generated joint angles and applies the G1 URDF position and velocity limits before resampling. Joint angles, derived velocities and pelvis orientation go to the 50 Hz SONIC encoder. Physics determines displacement. No standing frames are added.

### SAM 3 segmentation

The host sends one RGB image and a short text prompt to the [local SAM 3 service](../SAM3-Service/README.md). Check it with `curl --noproxy '*' http://127.0.0.1:8000/health`. If offline, run `cd ../SAM3-Service && ./run.sh` in a separate terminal. Only `find` requires the service. The sandbox has no network access.

```python
ego = robot.find("ego", "brown box")
left = robot.find("left_wrist", "brown box")
right = robot.find("right_wrist", "brown box")
if ego:
    print(ego[0])
    xyz = robot.pointcloud(ego[0])
```

The three calls share the turn's observation. A call to `look()` replaces it. After a move, the next `find` captures all views together. Each [Mask](harness/perception/mask.py) carries its boolean pixels, score, pixel bounds, centroid, area, capture time, intrinsics and camera-to-torso transform. Wrist poses come from the measured joints and fixed camera mounts. Match objects across cameras by appearance and geometry. IDs identify detections within an episode.

An empty list means no match. Pass the ego mask object to `pointcloud` to use the depth and torso frame at capture time, even in later turns. Passing a boolean array instead selects pixels in live ego depth. Wrist images have no measured depth.

### Visual hull

[Visual hull reconstruction](harness/perception/hull.py) runs locally on the masks. Select one detection of the same object per camera from a single observation. The example assumes there is only one matching box in each view.

```python
views = [matches[0] for matches in (ego, left, right) if len(matches) == 1]
if len(views) >= 2:
    h = robot.hull(views)
    if h is not None:
        print(h)
        boundary = h.surface
```

The default search spans `((0, -0.8, -0.8), (1.6, 0.8, 0.8))` in torso XYZ metres with 1 cm voxels. Each voxel centre must appear inside at least two silhouettes. Any in-frame background pixel rejects it. Views behind the camera or outside the image contribute no vote. Omit a view that has a significant occlusion. No surviving voxels returns `None`.

- `h.occupied` is the cropped XYZ grid with lower corner `h.origin` and spacing `h.voxel`. `h.points` contains all occupied centres and `h.surface` contains the six-neighbour boundary.
- `h.volume` is occupied volume in cubic metres. `h.center` and `h.size` describe the axis-aligned bounding box. `h.clipped` is true when occupancy reaches the search boundary.

Front-facing cameras can leave a long region behind the object consistent with every silhouette. For a box with its front and top visible, ego depth can guide a smaller search. The following crop uses a 2 cm margin around the visible points. It can cut off hidden surfaces. Treat the resulting dimensions as properties of the cropped hull.

```python
xyz = robot.pointcloud(ego[0])
lo, hi = np.percentile(xyz, [0.1, 99.9], axis=0)
local = robot.hull(views, voxel=0.005, bounds=(lo - 0.02, hi + 0.02))
```

### Coordinated arm motion

`solve_palms` solves the left and right arms independently from one measurement. Each target can be a torso-frame XYZ position or a 4×4 pose. Check the path for collisions before applying the solution.

This example reaches while walking and keeps the right palm relative to the torso through a turn.

```python
robot.move(
    duration=1.2,
    velocity=[0.22, 0.0, 0.0],
    constraints={"right_hand": {"position": [0.28, -0.20, -0.02]}},
    fingers={"right": [0.0] * 7},
)
robot.move(
    duration=0.9,
    velocity=[0.19, 0.03, 0.22],
    constraints={"right_hand": {"hold": True}},
)
```

## Adapter control

- Call `reset()` first. It restores the scene, initial pose, motion history, motor targets and the task monitor. Exiting `with` closes the viewer, renderer and scene.
- `step(steps=1)` advances the local simulator. Each 20 ms control step spans ten 2 ms physics steps. The adapter stops early if the task finishes.
- `step_action78(action)` decodes one 64-value SONIC token plus 14 Dex3 angles in radians, left hand first and thumb first on each hand. `controller.state46()` returns the matching H01 observation layout. See [SONIC control](../SONIC/README.md) for the hand ordering and units.

## Palm FK and IK

Use [Kinematics](harness/kinematics/__init__.py) with the robot model and measured joint angles. Each query uses a private MuJoCo data buffer and leaves the simulation and controller unchanged.

```python
from adapter import HumanoidDojoAdapter
from harness import RobotTools
from harness.kinematics import Kinematics

with HumanoidDojoAdapter() as robot:
    robot.reset()
    kin = Kinematics(robot.env.model)
    joints = robot.step(100)["joint_positions"]
    target = kin.fk(joints, side="left")
    target[:3, 3] += [0.04, 0.0, 0.06]
    targets = kin.ik(joints, target, side="left")
    if targets is not None:
        obs = RobotTools(robot).move(joints=targets, duration=1.0)
        measured = kin.fk(obs["joint_positions"], side="left")
```

- `fk` returns a 4×4 palm-to-torso transform. Its last column gives the palm origin in metres relative to `g1_torso_link`. The palm frame includes the fixed G1 wrist-to-palm offset.
- `ik` accepts a 4×4 pose or a three-element position in the torso frame. A position alone leaves orientation free. Both arms support the same API using `side="left"` or `side="right"`.
- The solver varies seven joints within their model limits and `max_joint_change` (default 0.5 rad per joint from the input angles). It returns named joint targets or `None` if the FK result misses the target by more than 1 mm or 0.01 rad. It does not check collisions or predict tracking error.

## Observation and RGB-D

`observe()` and `render()` leave simulation time unchanged. Neither returns object poses or task outcome evidence.

| Observation | Contents |
| --- | --- |
| `sim_time`, `mode` | Seconds and SONIC mode (Balance, Walk, ARDY or Replay) |
| `base_angular_velocity`, `imu_acceleration` | Pelvis gyroscope in rad/s and accelerometer specific force in m/s² |
| `projected_gravity` | Unit gravity vector in the pelvis frame, computed from simulated orientation |
| `joint_positions`, `joint_velocities` | Measured angles in radians and velocities in rad/s for 43 named joints |

`adapter.render()` and `robot.look()` each return a dictionary of NumPy arrays from a single simulation state. The torso-mounted ego camera supplies `rgb` (uint8, 360 × 640 × 3) and aligned `depth` (float32, 360 × 640) along its optical axis in metres. The two Full40 D405 wrist cameras supply `left_wrist` and `right_wrist` (uint8, 480 × 640 × 3 each) with a vertical field of view of 58°. Depth, pixel coordinates and point cloud tools apply only to the ego camera. The desktop viewer uses a separate external camera.

## Camera geometry

[Geometry](harness/perception/geometry.py) uses the active task's ego camera calibration. The mount is fixed to `g1_torso_link`, the same frame used by palm FK and IK. Create it once per adapter. Offscreen rendering uses one sample per pixel so depth corresponds to the pixel centre.

```python
from adapter import HumanoidDojoAdapter
from harness.perception import Geometry

with HumanoidDojoAdapter(task="H01") as robot:
    robot.reset()
    geometry = Geometry(robot.camera)
    depth = robot.render()["depth"]
    point = geometry.pixel_to_torso(320, 180, depth)
    uv = geometry.torso_to_pixel(point)
    cloud = geometry.depth_to_pointcloud(depth)
```

- Pixels are zero-based `(u, v)` from the top left. `pixel_to_camera(u, v, depth)` accepts an image indexed as `depth[v, u]` or a depth value in metres. Camera axes point right, down and forward.
- `camera_to_torso(xyz)` transforms one point or an array of points. `pixel_to_torso` combines both steps. A pixel measures the first visible surface.
- `torso_to_pixel(xyz)` returns floating-point coordinates without clipping to the image. Points on or behind the camera plane produce NaN.
- `depth_to_pointcloud(depth, mask=None)` returns an N×3 array in torso coordinates, in image row order. An optional H×W mask selects pixels. Invalid depths and far-plane background produce NaN for single queries and are omitted from clouds.

## Task outcomes

```python
with HumanoidDojoAdapter(task="H01") as robot:
    obs = robot.reset()
    print(robot.instruction)
    frame = robot.render()
    obs = robot.step(100)
    progress = robot.evaluate()
    result = robot.finish()
```

A public task ID maps to its scene and runtime task ID in the official [tasks.json](../HumanoidDojo-Benchmark/runtime/scene-bundles/full40-render-control/tasks.json). Free scenes have no task outcome.

[Runtime setup](adapter/dojo.py) combines the adjacent [official checkout](../HumanoidDojo-Benchmark/) with the meshes, scene XML and other local [assets](../HumanoidDojo-Assets/) in a temporary directory. Keep these two directories beside the harness. The SONIC directory holds the controller models and Python environment.

[TaskEvaluation](adapter/task_eval.py) calls the official online monitor after every 2 ms physics step. `evaluate()` reports the current outcome. `finish()` closes the monitor and returns its final decision.

In `result.json`, `outcome.status` holds the monitor decision and `outcome.reasons` explains it. The top-level `success` is true for `SUCCESS`, false for `FAILURE` and null for `REVIEW`, `INVALID`, errors or free scenes. Select nonempty demonstrations by checking `success` and `dataset`.

## Smoke check

Run a local control and camera check from `humanoid-harness/` without starting the policy.

```bash
MUJOCO_GL=egl ../SONIC/envs/eval-sim/bin/python -B - <<'PYTHON'
from adapter import HumanoidDojoAdapter

with HumanoidDojoAdapter(task="H01") as sim:
    sim.reset()
    sim.step(3)
    print(sim.evaluate()["status"], {k: v.shape for k, v in sim.render().items()})
PYTHON
```
