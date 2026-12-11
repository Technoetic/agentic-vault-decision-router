"""Run a Claude Code, Codex, or Antigravity decision-routing hook."""

import json
import os
import sys

# Isolated mode excludes both PYTHONPATH and the script's directory. Add only
# the installed plugin root so imports cannot resolve from the caller's project.
if sys.flags.isolated:
    sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

from decision_router.host import handle, output


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("claude", "codex", "agy"):
        print("{}")
        return
    host = sys.argv[1]
    try:
        payload = json.loads(sys.stdin.buffer.read())
        from decision_router.router import route
        result = handle(host, payload, route)
    except (ValueError, RecursionError):
        result = output(host, "Decision router received an invalid hook payload.", True)
    except Exception:
        result = output(host, "Decision router could not initialize the hook.", True)
    # ASCII JSON escapes survive redirected streams on Windows legacy code pages.
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
