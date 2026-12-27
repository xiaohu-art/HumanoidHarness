"""Start the trusted Codex client with a private filesystem for one episode."""

import os
from pathlib import Path
import shutil
import subprocess


CODEX_HOME = Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser()
DISABLED_TOOLS = (
    "shell_tool",
    "unified_exec",
    "code_mode_host",
    "plugins",
    "apps",
    "view_image",
    "image_generation",
    "browser_use",
    "in_app_browser",
    "in_app_local_automation",
    "memories",
)


def client_command(session, images, schema, thread_id, model):
    # The CLI needs network access for inference. No host shell, workspace, user
    # configuration, other sessions or rollout directory is mounted.
    command = ["/usr/bin/bwrap", "--unshare-all", "--share-net", "--new-session"]
    command.extend(["--die-with-parent", "--cap-drop", "ALL"])
    command.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])
    command.extend(["--dir", "/home/agent", "--dir", "/work", "--chdir", "/work"])
    command.extend(["--bind", session, "/session"])
    inputs = {f"/input/{view}.png": path for view, path in images.items()}
    mounts = {
        "/bin/codex": Path(shutil.which("codex")).resolve(),
        "/session/auth.json": CODEX_HOME / "auth.json",
        **inputs,
        "/input/action.json": schema,
        "/etc/ssl/certs": "/etc/ssl/certs",
        "/etc/resolv.conf": "/etc/resolv.conf",
        "/etc/hosts": "/etc/hosts",
    }
    for destination, source in mounts.items():
        command.extend(["--ro-bind", source, destination])
    command.extend(["--remount-ro", "/", "--", "/bin/codex"])
    for feature in DISABLED_TOOLS:
        command.extend(["--disable", feature])
    command.extend(["-c", 'model_instructions_file="/session/system.md"'])
    command.extend(["-c", 'web_search="disabled"', "exec", "--skip-git-repo-check"])
    if thread_id:
        command.extend(["resume", thread_id])
    else:
        command.extend(["--sandbox", "read-only", "--no-subagents"])
        if model:
            command.extend(["--model", model])
    for path in inputs:
        command.extend(["--image", path])
    command.extend(["--output-schema", "/input/action.json"])
    command.extend(["--json", "-"])
    return command


def client_environment():
    env = {"PATH": "/bin", "HOME": "/home/agent", "CODEX_HOME": "/session"}
    https_proxies = ("https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY")
    for name in (*https_proxies, "http_proxy", "HTTP_PROXY", "no_proxy", "NO_PROXY"):
        if name in os.environ:
            env[name] = os.environ[name]

    # The isolated CLI cannot query the desktop's proxy settings itself.
    if env.keys().isdisjoint(https_proxies) and Path("/usr/bin/proxy").is_file():
        result = subprocess.run(
            ["/usr/bin/proxy", "https://chatgpt.com"], capture_output=True, text=True
        )
        proxy = result.stdout.partition(" ")[0].strip()
        if proxy.startswith(("http://", "https://")):
            env["https_proxy"] = proxy
    return env
