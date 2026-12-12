"""Verify local host installation and synthetic hook delivery in disposable homes.

Usage: python -B scripts/verify_hosts.py [--host codex] [--agy PATH]
Requires installed CLI binaries. No chat, model requests or trust approvals.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading


ROOT = Path(__file__).resolve().parents[1]
NAME = "agentic-vault-decision-router"
PLUGIN_ID = f"{NAME}@{NAME}"
HOSTS = ("claude", "codex", "agy")
MANIFESTS = {
    "claude": (".claude-plugin/plugin.json", ".claude-plugin/hooks.json"),
    "codex": (".codex-plugin/plugin.json", ".codex-plugin/hooks.json"),
    "agy": (".antigravity-plugin/plugin.json", "hooks.json"),
}


class CheckError(Exception):
    """Only constant, non-sensitive descriptions reach the public report."""


def require(condition, description):
    if not condition:
        raise CheckError(description)


def isolated_env(home):
    # Whitelist only process-launch variables. CLI-specific credentials, plugin
    # settings, profiles and proxy/SDK environment overrides stay outside.
    keep = ("SystemRoot", "SystemDrive", "WINDIR", "COMSPEC", "ProgramFiles", "PATHEXT")
    env = {key: os.environ[key] for key in keep if key in os.environ}
    folders = {"HOME": home, "USERPROFILE": home, "TEMP": home / "tmp", "TMP": home / "tmp",
               "APPDATA": home / "roaming", "LOCALAPPDATA": home / "local",
               "CLAUDE_CONFIG_DIR": home / "claude", "CODEX_HOME": home / "cx"}
    for key, folder in folders.items():
        folder.mkdir(parents=True, exist_ok=True)
        env[key] = str(folder)
    if os.name == "nt":
        env.update(HOMEDRIVE=home.drive, HOMEPATH=str(home)[len(home.drive):])
    env.update(PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
               AVDR_STATE_DIR=str(home / "state"), AVDR_CONFIG=str(home / "missing.json"),
               GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0", DISABLE_AUTOUPDATER="1",
               CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", DISABLE_TELEMETRY="1",
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def runtime_files(package):
    return [Path("hook.py"), *(f.relative_to(package) for f in (package / "decision_router").glob("*.py"))]


def copy_package(destination):
    paths = [*runtime_files(ROOT), ".claude-plugin/marketplace.json", ".agents/plugins/marketplace.json"]
    for manifests in MANIFESTS.values():
        paths.extend(manifests)
    for rel in paths:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)


def verify_copy(package, installed, home, host):
    require(installed.resolve().is_relative_to(home.resolve()), "installed outside temporary home")
    for rel in (*runtime_files(package), *MANIFESTS[host]):
        require((installed / rel).read_bytes() == (package / rel).read_bytes(), "installed file mismatch")


def run(command, cwd, env, data=b""):
    proc = subprocess.run(command, cwd=cwd, env=env, input=data, capture_output=True, timeout=60)
    require(proc.returncode == 0, "command failed: " + " ".join(command[1:3]))
    return proc.stdout.decode("utf-8", errors="replace")


def smoke(host, installed, env):
    # Check the actual registered command, then pass arguments directly without a shell.
    hooks = json.loads((installed / MANIFESTS[host][1]).read_bytes())
    if host == "agy":
        events = hooks[NAME]
        handler, = events["PreInvocation"]
        require(events["Stop"] == [handler], "Stop hook differs")
        script = "./hook.py"
        cwd = installed
        first = {"hookEventName": "PreInvocation", "conversationId": "test", "invocationNum": 0,
                 "initialNumSteps": 1, "lastUserInput": "Synthetic first prompt"}
        second = dict(first, lastUserInput="Different prompt after compaction")
    else:
        group, = hooks["hooks"]["UserPromptSubmit"]
        handler, = group["hooks"]
        variable = "CLAUDE_PLUGIN_ROOT" if host == "claude" else "PLUGIN_ROOT"
        script = '"$' + "{" + variable + '}/hook.py"'
        cwd = installed.parent
        field = "prompt_id" if host == "claude" else "turn_id"
        first = {"hook_event_name": "UserPromptSubmit", "session_id": "test",
                 field: "first", "prompt": "Synthetic first prompt"}
        second = {**first, field: "second"}
    require(handler["type"] == "command" and handler["command"] == f"python -I -B {script} {host}",
            "unexpected hook command")
    command = [sys.executable, "-I", "-B", script if host == "agy" else str(installed / "hook.py"), host]

    def submit(payload):
        return json.loads(run(command, cwd, env, json.dumps(payload).encode()))

    for event in (first, second):
        result = submit(event)
        if host == "agy":
            notice = result["injectSteps"][0]["systemMessage"]["systemMessage"]
            require(not result.get("terminationBehavior"), "hook stopped work")
        else:
            notice = result["systemMessage"]
            require(result["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
                    and result.get("continue", True) and "decision" not in result, "hook stopped work")
        require("missing_api_key" in notice, "expected missing key notice")
        require(submit(event) == {}, "duplicate delivery routed")
        if host == "agy":
            require(submit(dict(event, invocationNum=1)) == {}, "follow-up routed")
            require(submit({"hookEventName": "Stop", "conversationId": "test",
                            "fullyIdle": True}) == {}, "unexpected stop output")


def codex_hook(cli, workspace, env):
    """Query the host's own discovery API. Never create a thread or submit a turn."""
    with subprocess.Popen([cli, "app-server", "--stdio"], cwd=workspace, env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, encoding="utf-8") as proc:
        lines = queue.Queue()

        def read():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        def rpc(method, params, number=None):
            request = {"method": method, "params": params}
            if number is not None:
                request["id"] = number
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            if number is not None:
                while True:
                    line = lines.get(timeout=20)
                    require(line, "Codex discovery stopped")
                    answer = json.loads(line)
                    if answer.get("id") == number:
                        return answer["result"]

        threading.Thread(target=read, daemon=True).start()
        try:
            info = rpc("initialize", {"clientInfo": {"name": "router-review", "version": "1.0"},
                                      "capabilities": {"experimentalApi": True}}, 1)
            require(Path(info["codexHome"]).resolve() == Path(env["CODEX_HOME"]).resolve(),
                    "unexpected Codex home")
            rpc("initialized", {})
            groups = rpc("hooks/list", {"cwds": [str(workspace)]}, 2)["data"]
            require(not any(g.get("errors") for g in groups), "Codex discovery errors")
            hook, = [h for g in groups for h in g["hooks"] if h.get("pluginId") == PLUGIN_ID]
            require(hook["enabled"] and hook["eventName"] == "userPromptSubmit"
                    and hook["handlerType"] == "command" and 'hook.py" codex' in hook["command"],
                    "unexpected Codex hook")
            return hook["trustStatus"]
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def verify(host, executable):
    cli = shutil.which(executable)
    require(cli, "CLI not found")
    cli = str(Path(cli).absolute())
    with tempfile.TemporaryDirectory(prefix="avdr-") as tmp:
        root = Path(tmp).resolve()
        home, package, workspace = root / "home", root / "local package", root / "workspace"
        workspace.mkdir()
        env = isolated_env(home)
        copy_package(package)
        manifest = json.loads((package / MANIFESTS[host][0]).read_bytes())
        require(manifest["name"] == NAME, "wrong plugin name")
        version = manifest["version"]
        report = {"version": version}

        def plugin(*args, cwd=workspace):
            return run([cli, "plugin", *args], cwd, env)

        if host == "claude":
            plugin("validate", ".", cwd=package)
            plugin("marketplace", "add", str(package), "--json")
            plugin("install", PLUGIN_ID)
            entry, = [x for x in json.loads(plugin("list", "--json")) if x["id"] == PLUGIN_ID]
            require("UserPromptSubmit" in plugin("details", PLUGIN_ID), "missing Claude hook")
            installed = Path(entry["installPath"])
        elif host == "codex":
            plugin("marketplace", "add", str(package))
            installed = Path(json.loads(plugin("add", PLUGIN_ID, "--json"))["installedPath"])
            entries = json.loads(plugin("list", "--marketplace", NAME, "--json"))["installed"]
            entry, = [x for x in entries if x["pluginId"] == PLUGIN_ID and x["installed"]]
            report["hook_trust"] = codex_hook(cli, workspace, env)
        else:
            validation = json.loads(plugin("validate", "--strict", "--json", ".", cwd=package))
            require(validation["components"]["hooks"] == 1, "unexpected Antigravity hook count")
            plugin("install", ".", cwd=package)
            entry, = [x for x in json.loads(plugin("list", "--json")) if x["name"] == NAME]
            require(entry["source"] == "antigravity" and entry["hooks"] == [NAME],
                    "missing Antigravity hook")
            installed = Path(entry["path"])
        require(entry["enabled"] and entry["version"] == version, "wrong version or disabled")
        verify_copy(package, installed, home, host)
        smoke(host, installed, env)
        plugin("remove" if host == "codex" else "uninstall", NAME if host == "agy" else PLUGIN_ID)
        return dict(report, installed=True, hook_registered=True, synthetic_events="passed",
                    uninstall_exit=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=HOSTS, action="append", help="repeatable; defaults to all")
    for host in HOSTS:
        parser.add_argument("--" + host, default=host, help="path to the installed CLI executable")
    args = parser.parse_args()
    reports = {}
    for name in dict.fromkeys(args.host or HOSTS):
        try:
            reports[name] = verify(name, getattr(args, name))
        except CheckError as exc:
            reports[name] = {"failure": str(exc)}
        except (OSError, ValueError, TypeError, KeyError, IndexError, queue.Empty, subprocess.SubprocessError) as exc:
            reports[name] = {"failure": type(exc).__name__}
    passed = (not any("failure" in r for r in reports.values())
              and len({r["version"] for r in reports.values()}) == 1)
    print(json.dumps({"passed": passed, "hosts": reports}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
