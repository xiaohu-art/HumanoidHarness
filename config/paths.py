"""Resolve local runtime assets relative to the checkout, independent of the working directory."""

from pathlib import Path


class SonicPaths:
    def __init__(self, root: Path):
        self.root = root
        self.python = root / "envs/eval-sim/bin/python"
        self.velocity_planner = root / "gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx"


class DojoPaths:
    def __init__(self, root: Path, assets: Path):
        self.root = root
        self.assets = assets
        self.tasks = root / "runtime/scene-bundles/full40-render-control/tasks.json"
        self.manifest = root / "resources/scene-bundles/full40-render-control.json"
        self.evaluation = root / "portable/evaluation"
        release = "runtime/xr1-741/active/releases/outcome_compact_v2_20261202"
        self.outcome = root / "portable/xr1_h01/runtime-template" / release
        self.rules = (
            root
            / "runtime/scene-bundles/xr1-h01-741-v1"
            / release
            / "outcome_rules_v1/terminal_only_rules.json"
        )
        humanoidbench = assets / "humanoidbench"
        self.g1_meshes = humanoidbench / "shared_assets"
        self.g1_mjcf = humanoidbench / "source/blender_master/robots/g1_dex3.xml"
        self.g1_urdf = (
            assets / "robosuite/robosuite/models/assets/robots/g1_dex3/g1_29dof_with_hand.urdf"
        )


class ArdyPaths:
    def __init__(self, root: Path):
        self.root = root
        self.source = root / "ardy"
        self.python = root / ".venv/bin/python"
        self.checkpoints = root / "checkpoints"
        self.g1_mjcf = self.source / "ardy/assets/skeletons/g1skel34/xml/g1.xml"


HARNESS_ROOT = Path(__file__).resolve().parents[1]
DEMOS = HARNESS_ROOT / "demos"
ROLLOUTS = HARNESS_ROOT / "rollouts"
SONIC = SonicPaths(HARNESS_ROOT.parent / "SONIC")
ARDY = ArdyPaths(HARNESS_ROOT.parent / "ARDY")
DOJO = DojoPaths(
    HARNESS_ROOT.parent / "HumanoidDojo-Benchmark", HARNESS_ROOT.parent / "HumanoidDojo-Assets"
)
