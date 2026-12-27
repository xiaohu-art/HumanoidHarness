"""Stream one synchronized HumanoidDojo episode into a standalone LeRobot v3 dataset."""

from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from adapter.rendering import WholeBodyCamera
from adapter.sonic import HAND_NAMES, STATE_INDEX, STATE_NAMES

FPS = 50
VIEWS = {"ego": "rgb", "left_wrist": "left_wrist", "right_wrist": "right_wrist"}
SHARD = "chunk-{chunk_index:03d}/file-{file_index:03d}"
DATA_PATH = f"data/{SHARD}.parquet"
VIDEO_PATH = f"videos/{{video_key}}/{SHARD}.mp4"
FIRST = dict(chunk_index=0, file_index=0)
INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION
AXES = ["x", "y", "z"]
NAMES = {
    "observation.state": STATE_NAMES + [f"gravity_{axis}" for axis in AXES],
    "action": [f"sonic_token_{i}" for i in range(64)] + HAND_NAMES,
    "observation.joint_velocity": STATE_NAMES,
    "observation.base_angular_velocity": AXES,
    "observation.imu_acceleration": AXES,
}
PLAN_TYPE = pa.list_(
    pa.struct(
        [
            ("role", pa.string()),
            ("style", pa.string()),
            ("content", pa.string()),
            ("timestamp", pa.float64()),
        ]
    )
)
TURN_SCHEMA = pa.schema(
    [
        ("turn", pa.int64()),
        ("from_frame", pa.int64()),
        ("to_frame", pa.int64()),
        ("language_persistent", PLAN_TYPE),
        ("code", pa.string()),
    ]
)


def video_path(root, key):
    return root / VIDEO_PATH.format(video_key=key, **FIRST)


@contextmanager
def encode_video(path, shape):
    """Feed RGB to a bounded pipe. Backpressure slows wall time without dropping ticks."""
    height, width, _ = shape
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-g",
        "10",
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        with process.stdin as pipe:
            yield pipe
        if process.wait():
            raise RuntimeError(f"FFmpeg failed to write {path.name}")


def check_video(path, count, shape):
    """Check the presentation timestamp of every frame, including the last one."""
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:packet=pts_time",
            "-of",
            "json",
            str(path),
        ]
    )
    info = json.loads(result)
    (stream,) = info["streams"]
    pts = np.asarray([float(p["pts_time"]) for p in info["packets"]])
    if (stream["height"], stream["width"], 3) != tuple(shape) or len(pts) != count:
        raise ValueError(f"Wrong resolution or frame count in {path}")
    if not np.allclose(pts, np.arange(count) / FPS, atol=1e-6, rtol=0):
        raise ValueError(f"Video timestamps are misaligned in {path}")


def statistics(values):
    values = np.asarray(values, dtype=np.float64).reshape(len(values), -1)
    stats = {
        "min": values.min(0),
        "max": values.max(0),
        "mean": values.mean(0),
        "std": values.std(0),
    }
    return {"count": [len(values)], **{k: v.tolist() for k, v in stats.items()}}


class Video:
    def __init__(self, stack, path, shape):
        self.shape = shape
        self.pipe = stack.enter_context(encode_video(path, shape))
        self.hist = np.zeros((3, 256), dtype=np.int64)

    def write(self, image):
        if image.shape != self.shape or image.dtype != np.uint8:
            raise RuntimeError("Camera format changed during the episode")
        self.pipe.write(np.ascontiguousarray(image).data)
        # Sample every frame on a spatial grid for bounded-memory channel statistics.
        for index, channel in enumerate(image[::8, ::8].transpose(2, 0, 1)):
            self.hist[index] += np.bincount(channel.ravel(), minlength=256)

    def stats(self, count):
        bins = np.arange(256) / 255.0
        prob = self.hist / self.hist.sum(axis=1, keepdims=True)
        mean = prob @ bins
        values = {
            "min": bins[(self.hist > 0).argmax(1)],
            "max": bins[255 - (self.hist[:, ::-1] > 0).argmax(1)],
            "mean": mean,
            "std": np.sqrt(np.maximum(prob @ (bins**2) - mean**2, 0)),
        }
        return {
            "count": [count],
            **{k: v[:, None, None].tolist() for k, v in values.items()},
        }

    def feature(self):
        height, width, channels = self.shape
        return {
            "dtype": "video",
            "shape": self.shape,
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.channels": channels,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": FPS,
                "has_audio": False,
            },
        }


class EpisodeWriter:
    """Publish a demonstration only after online success and successful encoding."""

    def __init__(self, root, adapter):
        if adapter.control_period != 1 / FPS or adapter.env.data.time != 0:
            raise ValueError("Collection requires a freshly reset 50 Hz episode")
        self.adapter = adapter
        self.root = Path(root).resolve()
        self.whole_body_path = self.root.parent / "whole_body.mp4"
        self.whole_body_camera = None
        self.instruction = adapter.instruction or adapter.task_id or adapter.env.scene
        self.scene = adapter.env.scene
        self.task_id = adapter.task_id
        self.rows = []
        self.turns = []
        self.videos = {}
        self.encoders = ExitStack()
        self.published = False
        # Keep this private simulator snapshot separate from all policy observations.
        env = adapter.env
        self.initial = np.empty(mujoco.mj_stateSize(env.model, INTEGRATION))
        mujoco.mj_getState(env.model, env.data, self.initial, INTEGRATION)
        self.hands = adapter.controller.bridge.hand_targets.copy()

    @property
    def count(self):
        return len(self.rows)

    def __enter__(self):
        for command in ("ffmpeg", "ffprobe"):
            if which(command) is None:
                raise RuntimeError(f"Collection requires {command} on PATH")
        for path in (self.root, self.whole_body_path):
            if path.exists():
                raise FileExistsError(path)
        self.root.parent.mkdir(exist_ok=True, parents=True)
        self.temp = TemporaryDirectory(dir=self.root.parent, prefix=".collect-")
        self.stage = Path(self.temp.name) / "dataset"
        self.pending_video = Path(self.temp.name) / self.whole_body_path.name
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.encoders.close()
            if exc_type is None and self.count:
                outcome = self.adapter.finish()
                if not outcome or outcome["success"] is not True:
                    return
                check_video(self.pending_video, self.count, WholeBodyCamera.shape)
                self._save()
                self.stage.rename(self.root)
                self.pending_video.rename(self.whole_body_path)
                self.published = True
        finally:
            self.temp.cleanup()

    def begin_turn(self, turn, plan: str | None, code):
        """Bind the one-based cells.jsonl turn to a half-open range of frames."""
        self.pending_plan = plan
        self.language = "[]"
        self.turns.append(
            {
                "turn": turn,
                "from_frame": self.count,
                "to_frame": self.count,
                "language_persistent": [],
                "code": code,
            }
        )

    def record(self, adapter):
        env, c = adapter.env, adapter.controller
        if abs(env.data.time - self.count / FPS) > 1e-7:
            raise RuntimeError("Missing or duplicate SONIC tick during collection")
        if not self.turns:
            self.begin_turn(0, None, "")  # Direct action replay has no agent turn.
        # Commit a label only when the turn actually produces a control frame.
        if self.pending_plan:
            labels = self.turns[-1]["language_persistent"]
            labels.append(
                {
                    "role": "assistant",
                    "style": "plan",
                    "content": self.pending_plan,
                    "timestamp": self.count / FPS,
                }
            )
            self.language = json.dumps(labels, ensure_ascii=False, separators=(",", ":"))
            self.pending_plan = None
        images = adapter.camera.render(env.data, depth=False)
        for view, source in VIEWS.items():
            key = f"observation.images.{view}"
            image = images[source]
            if key not in self.videos:
                self.videos[key] = Video(
                    self.encoders, video_path(self.stage, key), image.shape
                )
            self.videos[key].write(image)
        # Review only. Keep the external view out of policy inputs and LeRobot features.
        if self.whole_body_camera is None:
            self.whole_body_camera = WholeBodyCamera(env, c.pelvis)
            self.encoders.callback(self.whole_body_camera.close)
            self.whole_body_pipe = self.encoders.enter_context(
                encode_video(self.pending_video, WholeBodyCamera.shape)
            )
        review = self.whole_body_camera.render(env.data)
        self.whole_body_pipe.write(np.ascontiguousarray(review).data)
        self.rows.append(
            {
                "observation.state": c.state46(),
                "action": c.last_action.copy(),
                "observation.joint_velocity": env.data.qvel[c.bridge.va[STATE_INDEX]],
                "observation.base_angular_velocity": env.data.sensor(
                    "g1_imu-pelvis-angular-velocity"
                ).data.copy(),
                "observation.imu_acceleration": env.data.sensor(
                    "g1_imu-pelvis-linear-acceleration"
                ).data.copy(),
                "source.turn": self.turns[-1]["turn"],
                "language_persistent": self.language,
            }
        )
        self.turns[-1]["to_frame"] = self.count

    def _save(self):
        frames = np.arange(self.count, dtype=np.int64)
        zeros = np.zeros_like(frames)
        columns = {
            "timestamp": frames.astype(np.float32) / FPS,
            "index": frames,
            "frame_index": frames,
            "episode_index": zeros,
            "task_index": zeros,
            "source.turn": np.array(
                [r["source.turn"] for r in self.rows], dtype=np.int64
            ),
        }
        features = {
            key: {"dtype": str(col.dtype), "shape": [1], "names": None}
            for key, col in columns.items()
        }
        stats = {k: statistics(v) for k, v in columns.items()}
        for key, names in NAMES.items():
            values = np.asarray([row[key] for row in self.rows], dtype=np.float32)
            if (
                values.shape != (self.count, len(names))
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"Invalid {key} in collection")
            columns[key] = pa.FixedSizeListArray.from_arrays(values.ravel(), len(names))
            features[key] = {"dtype": "float32", "shape": [len(names)], "names": names}
            stats[key] = statistics(values)
        columns["language_persistent"] = [r["language_persistent"] for r in self.rows]
        features["language_persistent"] = {
            "dtype": "string",
            "shape": [1],
            "names": None,
        }
        data_path = self.stage / DATA_PATH.format(**FIRST)
        data_path.parent.mkdir(parents=True)
        pq.write_table(pa.table(columns), data_path, compression="zstd")

        meta = self.stage / "meta"
        ep_path = meta / "episodes" / (SHARD.format(**FIRST) + ".parquet")
        ep_path.parent.mkdir(parents=True)
        episode = {
            "episode_index": 0,
            "length": self.count,
            "tasks": [self.instruction],
            "dataset_from_index": 0,
            "dataset_to_index": self.count,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for key, video in self.videos.items():
            check_video(video_path(self.stage, key), self.count, video.shape)
            features[key] = video.feature()
            stats[key] = video.stats(self.count)
            episode.update(
                {
                    f"videos/{key}/chunk_index": 0,
                    f"videos/{key}/file_index": 0,
                    f"videos/{key}/from_timestamp": 0.0,
                    f"videos/{key}/to_timestamp": self.count / FPS,
                }
            )
        for key, values in stats.items():
            for name, value in values.items():
                episode[f"stats/{key}/{name}"] = value
        pq.write_table(pa.Table.from_pylist([episode]), ep_path)
        pd.DataFrame({"task_index": [0]}, index=[self.instruction]).to_parquet(
            meta / "tasks.parquet"
        )
        pq.write_table(
            pa.Table.from_pylist(self.turns, schema=TURN_SCHEMA), meta / "turns.parquet"
        )
        np.savez(
            meta / "initial.npz", integration=self.initial, hand_targets=self.hands
        )
        info = {
            "codebase_version": "v3.0",
            "robot_type": "unitree_g1_dex3",
            "fps": FPS,
            "total_episodes": 1,
            "total_frames": self.count,
            "total_tasks": 1,
            "chunks_size": 1000,
            "data_files_size_in_mb": 100,
            "video_files_size_in_mb": 200,
            "splits": {"train": "0:1"},
            "data_path": DATA_PATH,
            "video_path": VIDEO_PATH,
            "features": features,
            "humanoiddojo": {"task": self.task_id, "scene": self.scene},
        }
        for filename, obj in (("info.json", info), ("stats.json", stats)):
            (meta / filename).write_text(
                json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
            )
