"""Use one local Codex CLI session per robot episode."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import tomllib

from .body import kinematic_urdf
from .experience import ExperienceGraph
from .isolation import CODEX_HOME, client_command, client_environment

ACTION_SCHEMA = Path(__file__).with_name("action.schema.json")


class Agent:
    """Choose a live action or, in search, request a rewind before acting again."""

    def __init__(self, *, search=False):
        prompts = Path(__file__).with_name("prompts")
        template = "\n\n".join(
            path.read_text().strip() for path in sorted(prompts.glob("[0-9][0-9]_*.md"))
        ).replace("{{G1_URDF}}", kinematic_urdf())
        self.search = search
        self.graph = None
        self.stage = self.rewind_to = None
        self.schema = ACTION_SCHEMA
        clock = (
            "During search, only robot.move advances the simulation. A rewind "
            "restores a checkpoint and consumes a turn without taking an action."
            if search
            else "In evaluation, simulation continues during inference, Python "
            "execution and ARDY generation. Live state can differ from the turn snapshot."
        )
        self.prompt = template.replace("{{SIMULATION_CLOCK}}", clock)
        if search:
            self.prompt += "\n\n" + (prompts / "search.md").read_text().strip()
        self.action_summary = ""
        self.plan: str | None = None
        self.thread_id = None
        self.session = None
        config = CODEX_HOME / "config.toml"
        self.model = (
            tomllib.loads(config.read_text()).get("model") if config.is_file() else None
        )

    def __call__(self, feedback: dict) -> str:
        images = {
            "ego": feedback["image_path"],
            "left_wrist": feedback["left_wrist_image_path"],
            "right_wrist": feedback["right_wrist_image_path"],
            "fk": feedback["fk_image_path"],
        }
        observation = {
            key: feedback[key] for key in ("turn", "state", "output", "error")
        }
        sections = []
        self.stage = self.rewind_to = None
        if feedback["turn"] == 0:
            self.thread_id = None
            self.session = TemporaryDirectory(prefix="dojo-codex-")
            directory = Path(self.session.name)
            (directory / "system.md").write_text(self.prompt)
            sections.append("## Task\n\n" + feedback["instruction"])
            if self.search:
                self.graph = ExperienceGraph(feedback["task_id"], directory)
                self.schema = self.graph.action_schema(ACTION_SCHEMA)
        if self.graph is not None:
            observation["search"] = feedback["search"]
            if restored := feedback["search"]["restored"]:
                self.graph.select(restored["stage"])
            context, references = self.graph.retrieve(feedback["turn"])
            sections.append(context)
            images.update(references)
        if sections:
            sections.append("## Observation")
        sections.append(json.dumps(observation, ensure_ascii=False))
        reply = self.ask_codex("\n\n".join(sections), images)
        action = json.loads(reply)
        if self.graph is not None:
            self.graph.select(action["stage"])
            self.stage = self.graph.stage
            self.rewind_to = action["rewind_to"]
        self.action_summary = action["content"]
        self.plan = (action["plan"] or "").strip() or None
        return action["code"]

    def ask_codex(self, message: str, images: dict[str, Path]) -> str:
        """Attach live views first, followed by the selected reference images."""
        command = client_command(
            self.session.name, images, self.schema, self.thread_id, self.model
        )
        result = subprocess.run(
            command,
            env=client_environment(),
            input=message,
            text=True,
            capture_output=True,
        )
        reply = None
        for event in map(json.loads, result.stdout.splitlines()):
            if event["type"] == "thread.started":
                self.thread_id = event["thread_id"]
            elif event["type"] in ("item.started", "item.completed"):
                item = event["item"]
                if item["type"] == "error":
                    if item.get("severity") == "warning":
                        continue
                    raise RuntimeError(item["message"])
                if item["type"] not in ("agent_message", "reasoning"):
                    raise PermissionError(f"Unexpected Codex tool: {item['type']}")
                if (
                    event["type"] == "item.completed"
                    and item["type"] == "agent_message"
                ):
                    reply = item["text"].strip()
            elif event["type"] == "turn.failed":
                raise RuntimeError(event["error"]["message"])
        if result.returncode or not reply:
            raise RuntimeError(result.stderr.strip() or "Codex returned no action.")
        return reply
