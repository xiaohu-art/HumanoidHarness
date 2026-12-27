"""Use the Git-managed Dojo runtime with local MuJoCo assets."""

import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from config import DOJO


def load_runtime():
    # Dojo publishes code and data separately. Its modules resolve configs,
    # meshes and sibling modules relative to __file__, including after resolve().
    # Assemble those paths for this process without maintaining a code fork.
    workspace = TemporaryDirectory(prefix="dojo-")
    root = Path(workspace.name)
    link = os.link if root.stat().st_dev == DOJO.root.stat().st_dev else shutil.copyfile
    runtime_paths = (
        "bundle/runtime_assets/tools/",
        "bundle/runtime_assets/humanoidbench/humanoidbench/",
        "bundle/runtime_assets/humanoidbench/tasks/catalog40.json",
        "bundle/runtime/guobench/vendor/boxlift/tools/sonic_policy_backend.py",
    )
    for row in json.loads(DOJO.manifest.read_text())["code_files"]:
        name = row["path"]
        if not name.startswith(runtime_paths):
            continue
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        link(DOJO.root / row["source"], dest)

    assets = root / "bundle/runtime_assets"
    for folder in (DOJO.assets / "humanoidbench").iterdir():
        (assets / "humanoidbench" / folder.name).symlink_to(folder)
    (assets / "robosuite").symlink_to(DOJO.assets / "robosuite")
    (assets / "tools/assets").symlink_to(DOJO.assets / "tools/assets")
    for profile in (DOJO.assets / "tools/configs").glob("*.json"):
        (assets / "tools/configs" / profile.name).symlink_to(profile)

    sys.path[:0] = [
        str(DOJO.evaluation),
        str(DOJO.outcome),
        str(assets / "tools"),
        str(assets / "humanoidbench"),
        str(root / "bundle/runtime/guobench/vendor/boxlift/tools"),
    ]
    # The XR1 template keeps this JSON in the separate scene manifest.
    import scene_queue

    scene_queue.RULES = DOJO.rules
    return workspace
