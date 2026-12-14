"""Gate for the locked specification. Reads local files and sends nothing.

Five checks, after the pattern of google-research/symmetric-q-stability-lean
(a lock on the files a person must read, a static scan, and a check of what is
really depended on):

  lock            compares SHA-256 digests with SPEC_LOCK.sha256.
  static scan     parses decision_router/spec.py and reports imports, names and
                  syntax the specification must not contain. It reads the
                  syntax tree, so comments and strings are never reported. It
                  cannot see what runs.
  loaded modules  starts a clean interpreter, imports the specification, checks
                  thirteen sample certificates (one for each verdict and one for
                  each early return in the helpers) and reports every module
                  that was loaded on the way. When the two disagree, this is the
                  check to rely on.
  line coverage   in the same run, sys.settrace records which lines of the
                  specification executed. Every statement that compiles to code
                  must have run on at least one sample. Docstrings do not count.
                  A statement that ran once can still do something else on
                  other inputs.
  audit events    in the same run, a PEP 578 audit hook records the modules the
                  import loaded and every audited event raised while the samples
                  are checked without tracing. It expects the two modules and no
                  event. Audit hooks see only audited operations: this is a
                  review aid, not a sandbox.

Run `python -B -m decision_router.gate`. Exit status 0 means every check passed.
"""

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK_NAME = "SPEC_LOCK.sha256"
SPEC_PATH = "decision_router/spec.py"
# The files a person has to read to trust a certificate, and this gate itself.
LOCKED = (SPEC_PATH, "decision_router/gate.py", "tests/test_spec_sanity.py")

ALLOWED_IMPORTS = {"fractions": {"Fraction"}}
FORBIDDEN_NAMES = {
    "eval": "runs text as code", "exec": "runs text as code", "compile": "runs text as code",
    "__import__": "imports by name at run time", "breakpoint": "hands control to a debugger",
    "getattr": "reaches a name the scan cannot see", "setattr": "rebinds a name the scan cannot see",
    "delattr": "removes a name the scan cannot see", "globals": "exposes the module namespace",
    "locals": "exposes a namespace", "vars": "exposes a namespace",
    "open": "reads or writes a file", "input": "reads from the terminal", "print": "writes output",
}
# Naming the type is allowed, since the specification has to recognise a score read from JSON.
# Calling it would turn an exact number into a rounded one.
FORBIDDEN_CALLS = {"float": "converts to rounded arithmetic", "complex": "converts to rounded arithmetic",
                   "round": "rounds a number"}
EXPECTED_MODULES = ["decision_router", "decision_router.spec"]
# [holds, reason] for each sample certificate of the probe, in order.
EXPECTED_VERDICTS = [
    [True, None], [False, "step_fails"], [False, "unknown_spec_version"],
    [False, "malformed_certificate"], [False, "malformed_certificate"], [False, "malformed_certificate"],
    [False, "malformed_certificate"], [False, "malformed_certificate"],
    [False, "malformed_rows"], [False, "malformed_rows"], [False, "malformed_rows"],
    [False, "threshold_not_in_grid"], [False, "counts_differ"],
]

_PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import fractions
audited, listening = [], [False]
def audit(event, args):
    if listening[0]:
        audited.append([event, str(args[0]) if event == "import" and args else None])
sys.addaudithook(audit)
lines = set()
def trace_spec(frame, event, arg):
    if event == "line":
        lines.add(frame.f_lineno)
    return trace_spec
def trace_calls(frame, event, arg):
    if event == "call" and frame.f_globals.get("__name__") == "decision_router.spec":
        return trace_spec
    return None
before = set(sys.modules)
sys.settrace(trace_calls)
listening[0] = True
import decision_router.spec as spec
listening[0] = False
sys.settrace(None)
imported = sorted(name for event, name in audited if event == "import")
del audited[:]
rows = [[0.9, True]] * 30 + [[0.9, False]]
good = {"spec_version": spec.SPEC_VERSION, "alpha": "0.5", "delta": "0.1", "grid": [0.9],
        "threshold": 0.9, "samples": 31, "accepted": 31, "errors": 1}
samples = [(good, rows), (dict(good, alpha="0.01"), rows), (None, None),
           (dict(good, alpha=0.5), rows), (dict(good, delta=".1"), rows), (dict(good, grid="0.9"), rows),
           (dict(good, grid=[0.9, 0.0]), rows), (dict(good, errors=-1), rows),
           (good, "rows"), (good, [[0.9]]), (good, [[0.9, "yes"]]),
           (dict(good, threshold=0.8), rows), (dict(good, errors=0), rows)]
listening[0] = True
verdicts = [[v["holds"], v["reason"]] for v in (spec.check_certificate(c, r) for c, r in samples)]
listening[0] = False
sys.settrace(trace_calls)
traced = [[v["holds"], v["reason"]] for v in (spec.check_certificate(c, r) for c, r in samples)]
sys.settrace(None)
print(json.dumps({"added": sorted(set(sys.modules) - before), "verdicts": verdicts,
                  "traced_same": traced == verdicts, "lines": sorted(lines), "audit_imports": imported,
                  "audit_during_checks": sorted({event for event, _ in audited})}))
"""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lock(root: Path) -> dict:
    """Parse `<sha256>  <path>` lines, the format `sha256sum -c` reads."""
    entries = {}
    for line in (root / LOCK_NAME).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest) or not name:
            raise ValueError("malformed lock line")
        entries[name] = digest
    return entries


def check_lock(root: Path) -> dict:
    try:
        recorded = read_lock(root)
    except (OSError, ValueError) as error:
        return {"all_pass": False, "file": LOCK_NAME, "error": str(error) or type(error).__name__, "entries": []}
    entries = []
    for name in LOCKED:
        path = root / name
        if name not in recorded:
            status = "not_listed"
        elif not path.is_file():
            status = "missing"
        else:
            status = "ok" if file_sha256(path) == recorded[name] else "changed"
        entries.append({"path": name, "status": status})
    entries.extend({"path": name, "status": "unexpected_entry"} for name in sorted(set(recorded) - set(LOCKED)))
    return {"all_pass": all(entry["status"] == "ok" for entry in entries), "file": LOCK_NAME, "entries": entries}


def static_scan(source: str) -> list:
    """Report what the specification must not contain. Works on the syntax tree, not on the text."""
    found = []

    def report(node, rule, detail):
        found.append({"line": getattr(node, "lineno", 0), "rule": rule, "detail": detail})

    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [{"line": error.lineno or 0, "rule": "syntax", "detail": "the file does not parse"}]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            report(node, "import", ", ".join(alias.name for alias in node.names))
        elif isinstance(node, ast.ImportFrom):
            allowed = ALLOWED_IMPORTS.get(node.module or "", set()) if node.level == 0 else set()
            for alias in node.names:
                if alias.name not in allowed or alias.asname:
                    report(node, "import", f"from {'.' * node.level}{node.module or ''} import {alias.name}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            report(node, "call", f"{node.func.id}(): {FORBIDDEN_CALLS[node.func.id]}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                report(node, "name", f"{node.id}: {FORBIDDEN_NAMES[node.id]}")
            elif node.id.startswith("__"):
                report(node, "name", f"{node.id}: reaches interpreter internals")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            report(node, "name", f".{node.attr}: reaches interpreter internals")
        elif isinstance(node, ast.Constant) and type(node.value) in (float, complex):
            report(node, "fraction_literal", repr(node.value))
        elif isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.Div):
            report(node, "true_division", "use exact integer arithmetic")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            report(node, "rebinding", "global or nonlocal statement")
    return sorted(found, key=lambda item: (item["line"], item["rule"], item["detail"]))


def check_static(root: Path) -> dict:
    scope = ("Syntax-tree scan of the specification file. Comments and strings are not scanned. "
             "It cannot see what runs.")
    try:
        violations = static_scan((root / SPEC_PATH).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as error:
        return {"all_pass": False, "scope": scope, "error": str(error) or type(error).__name__, "violations": []}
    return {"all_pass": not violations, "scope": scope, "violations": violations}


def run_probe(root: Path):
    """Run the probe once in a clean interpreter. None when it does not finish with a report."""
    try:
        done = subprocess.run([sys.executable, "-I", "-B", "-c", _PROBE, str(root)],
                              capture_output=True, text=True, timeout=60, check=False)
        report = json.loads(done.stdout) if done.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        report = None
    return report if isinstance(report, dict) else None


def check_loaded_modules(root: Path, report=None) -> dict:
    scope = ("Modules loaded in a clean interpreter while importing the specification and checking "
             "thirteen sample certificates, beyond what `import fractions` loads. Other inputs can take "
             "other paths through the code.")
    if report is None:
        report = run_probe(root)
    if not isinstance(report, dict):
        return {"all_pass": False, "scope": scope, "error": "the probe did not finish", "unexpected": []}
    unexpected = sorted(set(report.get("added", [])) - set(EXPECTED_MODULES))
    verdicts_ok = report.get("verdicts") == EXPECTED_VERDICTS
    return {"all_pass": not unexpected and verdicts_ok and report.get("added") == EXPECTED_MODULES,
            "scope": scope, "added": report.get("added"), "unexpected": unexpected,
            "sample_verdicts_ok": verdicts_ok}


def executable_lines(source: str) -> list:
    """Lines where a statement of the source starts and compiles to code. Docstrings are left out."""
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                docstrings.add(first)
    statements = {node.lineno for node in ast.walk(tree) if isinstance(node, ast.stmt) and node not in docstrings}
    with_code, pending = set(), [compile(source, SPEC_PATH, "exec")]
    while pending:
        code = pending.pop()
        with_code.update(line for _, _, line in code.co_lines() if line is not None)
        pending.extend(const for const in code.co_consts if type(const) is type(code))
    return sorted(statements & with_code)


def check_line_coverage(root: Path, report=None) -> dict:
    scope = ("Statements of the specification that ran while it was imported and the sample certificates "
             "were checked, out of every statement that compiles to code. Docstrings are not counted. "
             "A statement that ran on one sample can do something else on other inputs.")
    try:
        executable = executable_lines((root / SPEC_PATH).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as error:
        return {"all_pass": False, "scope": scope, "error": str(error) or type(error).__name__, "missing": []}
    if report is None:
        report = run_probe(root)
    if not isinstance(report, dict) or not isinstance(report.get("lines"), list):
        return {"all_pass": False, "scope": scope, "error": "the probe did not finish", "missing": []}
    ran = set(report["lines"])
    missing = [line for line in executable if line not in ran]
    return {"all_pass": not missing, "scope": scope, "covered": len(executable) - len(missing),
            "total": len(executable), "missing": missing}


def check_audit_events(root: Path, report=None) -> dict:
    scope = ("PEP 578 audit events in the same clean interpreter: the modules the import of the specification "
             "loaded, and every audited event raised while the sample certificates were checked without tracing. "
             "Audit hooks see only audited operations; this is a review aid, not a sandbox.")
    if report is None:
        report = run_probe(root)
    if not isinstance(report, dict) or not isinstance(report.get("audit_during_checks"), list):
        return {"all_pass": False, "scope": scope, "error": "the probe did not finish", "events_during_checks": []}
    imports, during = report.get("audit_imports"), report["audit_during_checks"]
    return {"all_pass": imports == EXPECTED_MODULES and not during and report.get("traced_same") is True,
            "scope": scope, "imports": imports, "events_during_checks": during,
            "traced_run_same": report.get("traced_same") is True}


def run(root: Path = ROOT) -> dict:
    lock = check_lock(root)
    static = check_static(root)
    probe = run_probe(root)
    loaded = check_loaded_modules(root, probe)
    coverage = check_line_coverage(root, probe)
    audit = check_audit_events(root, probe)
    return {"all_pass": all(part["all_pass"] for part in (lock, static, loaded, coverage, audit)),
            "lock": lock, "static_scan": static, "loaded_modules": loaded,
            "line_coverage": coverage, "audit_events": audit}


def write_lock(root: Path = ROOT) -> str:
    text = "".join(f"{file_sha256(root / name)}  {name}\n" for name in LOCKED)
    (root / LOCK_NAME).write_text(text, encoding="utf-8", newline="\n")
    return text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-lock", action="store_true",
                        help="Record the current digests in SPEC_LOCK.sha256. Do this only after reading "
                             "the changed files, since the lock is what tells a reviewer they changed.")
    args = parser.parse_args(argv)
    if args.write_lock:
        write_lock()
    report = run()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
