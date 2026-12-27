"""Retrieve task-specific teleoperation lessons for a single collection episode."""

import json
from pathlib import Path

from PIL import Image

from config import DEMOS


class ExperienceGraph:
    """Use the last observed stage as a starting point, never as proof of success."""

    def __init__(self, task_id: str, session: Path):
        self.session = session
        root = DEMOS / task_id
        graph = json.loads((root / "experience.json").read_text())
        self.nodes = graph["nodes"]
        self.stage = graph["entry"]
        if graph["task"] != task_id or self.stage not in self.nodes:
            raise ValueError(f"Invalid experience graph for {task_id}")
        sources = graph["sources"]
        if sources != {"A": "episode_000000", "B": "episode_000001"}:
            raise ValueError(f"Unexpected demonstration sources for {task_id}")
        self.sheets = [root / (sources[key] + ".png") for key in ("A", "B")]
        for sheet in self.sheets:
            if not sheet.is_file():
                raise FileNotFoundError(f"Missing collection demonstration: {sheet}")
        for name, node in self.nodes.items():
            if (
                not name.isidentifier()
                or node["recovery"]["to"] not in self.nodes
                or (node["next"] is not None and node["next"] not in self.nodes)
            ):
                raise ValueError(f"Invalid stage or transition in {task_id}/{name}")
            for key in ("A", "B"):
                tile = node["examples"][key]["tile"]
                if type(tile) is not int or not 1 <= tile <= 16:
                    raise ValueError(f"Invalid frame reference in {task_id}/{name}")

    def action_schema(self, base: Path) -> Path:
        """Only search may select an experience stage and rewind a prior action."""
        schema = json.loads(base.read_text())
        stage = {"type": "string", "enum": list(self.nodes)}
        schema["properties"] = {
            "stage": stage,
            "rewind_to": {"type": ["integer", "null"]},
            **schema["properties"],
        }
        schema["required"] = list(schema["properties"])
        path = self.session / "search.schema.json"
        path.write_text(json.dumps(schema))
        return path

    def select(self, stage: str):
        if stage not in self.nodes:
            raise ValueError(f"Unknown task stage: {stage}")
        self.stage = stage

    def candidates(self):
        node = self.nodes[self.stage]
        choices = (self.stage, node["next"], node["recovery"]["to"])
        return list(dict.fromkeys(name for name in choices if name is not None))

    def retrieve(self, turn: int) -> tuple[str, dict[str, Path]]:
        """Pair the active, forward and recovery lessons with their actual demo tiles."""
        names = self.candidates()
        lines = [
            "## Task experience",
            " -> ".join(self.nodes),
            f"Start at {self.stage}."
            if turn == 0
            else f"Last observed stage was {self.stage}.",
        ]
        for name in names:
            node = self.nodes[name]
            retry = node["recovery"]
            refs = node["examples"]
            successor = node["next"]
            lines.extend(
                [
                    f"### {name} (A{refs['A']['tile']}, B{refs['B']['tile']})",
                    f"**Condition**  {node['when']}",
                    f"**Guidance**  {node['guidance']}",
                    f"Check for {successor} next."
                    if successor
                    else "Maintain the goal.",
                    f"**Possible setback**  {retry['when']}",
                    f"**Suggested recovery**  {retry['guidance']} Return to {retry['to']}.",
                ]
            )
        if turn == 0:
            images = {f"demo_{i}": path for i, path in enumerate(self.sheets)}
        else:
            images = {"references": self._strip(names)}
        return "\n".join(lines), images

    def _strip(self, names: list[str]) -> Path:
        # Local reference sheets have a 48 px header, 4x4 tiles and 5 px gutters.
        # Keep the ego image, reconstructed body, timestamp and knee angles together.
        path = self.session / f"references-{self.stage}.png"
        if path.exists():
            return path
        strip = Image.new("RGB", (965, 275 * len(names) - 5), "#243448")
        for col, (key, sheet) in enumerate(zip(("A", "B"), self.sheets)):
            with Image.open(sheet) as source:
                if source.size != (1935, 1143):
                    raise ValueError(f"Unexpected demonstration layout: {sheet}")
                for row, name in enumerate(names):
                    tile = self.nodes[name]["examples"][key]["tile"]
                    y, x = divmod(tile - 1, 4)
                    x, y = x * 485, 48 + y * 275
                    strip.paste(
                        source.crop((x, y, x + 480, y + 270)), (col * 485, row * 275)
                    )
        strip.save(path, compress_level=2)
        return path
