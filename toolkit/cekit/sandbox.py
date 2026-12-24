"""Run a generated script in a separate process with limits (Sessions 4 and 9).

`run_script(code)` is where code written by a language model runs in this
course. It gives four protections, each simple enough to read in a minute:

1. Imports are checked before anything runs: the code is parsed (not executed)
   and refused if it imports a module outside `allowed_imports`, or uses one of
   the obvious ways around an import statement (`__import__`, `importlib`,
   `eval`, `exec`, `compile`, `__builtins__`, and similar names).
2. The script runs in a separate Python process, so it cannot touch the
   variables of your notebook.
3. That process starts in a new, empty temporary folder and gets a small
   environment that holds no API key and no other variable of yours.
4. A time limit: when it is reached the process is killed.

THIS IS A TEACHING SANDBOX. IT IS NOT A SECURITY BOUNDARY against a determined
attacker. The script runs under your user account: an allowed module (numpy,
for example) can still open any file you can open by its full path, and the
import check reads names, which a writer who wants to can hide. It stops the
ordinary accidents of generated code (a stray `import os`, an endless loop, a
script that prints your key). For code you do not trust at all, use a
container or a virtual machine.
"""

from __future__ import annotations

import ast
import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

__all__ = ["ScriptResult", "run_script", "check_imports", "clean_environment", "BLOCKED_NAMES", "MAX_OUTPUT_CHARS"]

# Names that reach the import machinery or run text as code. Using one of them refuses the script.
BLOCKED_NAMES = frozenset({
    "__import__", "importlib", "eval", "exec", "compile", "__builtins__", "builtins",
    "__loader__", "__spec__", "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "breakpoint",
})
# Attributes that lead from any object to the import machinery or to other modules.
BLOCKED_ATTRIBUTES = frozenset({
    "__import__", "__builtins__", "__globals__", "__subclasses__", "__loader__", "__spec__",
    "__dict__", "__class__", "__bases__", "__mro__",
})
# Environment variables passed to the script. Everything else, every API key included, is left out.
PASSED_VARIABLES = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "LANG", "LC_ALL", "TZ")
SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
MAX_OUTPUT_CHARS = 20_000   # longer output is cut, and the cut is marked


@dataclass(frozen=True)
class ScriptResult:
    """What a script did. `ok` is True only when it ran to its end with return code 0."""

    stdout: str
    stderr: str
    returncode: int | None   # None when the script was refused or stopped by the time limit
    timed_out: bool
    refused: bool = False    # True when the import check refused the code; nothing was run
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.refused

    def as_dict(self) -> dict:
        """Plain data, for a tool result."""
        return asdict(self) | {"ok": self.ok}


def check_imports(code: str, allowed_imports: Sequence[str] = ("cekit", "math", "numpy")) -> list[str]:
    """Read the code without running it; return the reasons to refuse it (an empty list: none).

    A reason is one readable line with the line number, for example
    "line 3: import of 'os' is not allowed. Allowed modules: cekit, math, numpy."
    A module is allowed when its first name is in allowed_imports, so
    'cekit' allows 'cekit.steel' and 'numpy' allows 'numpy.linalg'.
    """
    allowed = tuple(allowed_imports)
    listing = ", ".join(allowed) or "none"
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [f"line {error.lineno}: the code is not valid Python ({error.msg}). Fix the syntax and send it again."]
    except (ValueError, TypeError) as error:
        return [f"the code cannot be parsed ({error})."]

    problems: list[tuple[int, str]] = []

    def refuse_module(module: str, line: int) -> None:
        if module.split(".")[0] not in allowed:
            problems.append((line, f"line {line}: import of '{module}' is not allowed. Allowed modules: {listing}."))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                refuse_module(alias.name, node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                problems.append((node.lineno, f"line {node.lineno}: relative imports are not allowed. Allowed modules: {listing}."))
            else:
                refuse_module(node.module, node.lineno)
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            problems.append((node.lineno, (
                f"line {node.lineno}: '{node.id}' is not allowed in a sandboxed script "
                f"(it can import or run code that was not checked). Use plain import statements of: {listing}."
            )))
        elif isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRIBUTES:
            problems.append((node.lineno, (
                f"line {node.lineno}: the attribute '.{node.attr}' is not allowed in a sandboxed script. "
                f"Use plain import statements of: {listing}."
            )))
    return [text for _, text in sorted(set(problems))]


def clean_environment() -> dict[str, str]:
    """The environment a script gets: a short fixed list of variables, and none that looks like a secret."""
    env = {name: os.environ[name] for name in PASSED_VARIABLES if name in os.environ}
    env = {name: value for name, value in env.items() if not any(word in name.upper() for word in SECRET_WORDS)}
    # Let the child find cekit and the installed packages the way this process does, and nothing else.
    package_parent = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = package_parent
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLBACKEND"] = "Agg"
    return env


def _read_capped(path: Path) -> str:
    with open(path, "rb") as handle:
        data = handle.read(4 * MAX_OUTPUT_CHARS + 1)
    text = data.decode("utf-8", errors="replace")
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS] + f"\n[output cut after {MAX_OUTPUT_CHARS} characters]"
    return text


def _kill(process: subprocess.Popen) -> None:
    """Stop the script and anything it started."""
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        process.kill()
    except OSError:
        pass
    process.wait()


def run_script(
    code: str, timeout_s: float = 20, allowed_imports: Sequence[str] = ("cekit", "math", "numpy")
) -> ScriptResult:
    """Run Python code in a separate process with limits; return what it printed.

    code: the text of a Python script (for example one a language model wrote).
    timeout_s: time limit in seconds; when it is reached the process is killed
        and `timed_out` is True.
    allowed_imports: the modules the script may import (first names; 'cekit'
        covers 'cekit.steel'). Anything else is refused before running.

    Returns a ScriptResult with `stdout`, `stderr`, `returncode`, `timed_out`
    (and `refused`, `seconds`, `ok`). It never raises for what the script
    does: a refused import, an exception in the script, and a timeout all come
    back as a result whose `stderr` says what happened, so the text can go
    back to the model that wrote the code.

    The script runs with the Python that runs this function, in a new empty
    temporary folder (removed afterwards), with an environment that holds no
    API key. Output is cut at MAX_OUTPUT_CHARS characters.

    A teaching sandbox, not a security boundary against a determined attacker
    (see the module docstring for what it does not stop).
    """
    import time

    if not isinstance(code, str):
        raise TypeError("code must be the text of a Python script (a str).")
    problems = check_imports(code, allowed_imports)
    if problems:
        return ScriptResult(
            stdout="", stderr="Refused before running:\n" + "\n".join(problems),
            returncode=None, timed_out=False, refused=True,
        )

    started = time.perf_counter()
    # ignore_cleanup_errors: on Windows a folder that a just-stopped process still holds open
    # cannot be removed at once; it is left in the temporary folder instead of raising an error.
    with tempfile.TemporaryDirectory(prefix="cekit_sandbox_", ignore_cleanup_errors=True) as work, \
            tempfile.TemporaryDirectory(prefix="cekit_sandbox_io_", ignore_cleanup_errors=True) as io:
        script = Path(io) / "script.py"
        script.write_text(code, encoding="utf-8")
        out_path, err_path = Path(io) / "stdout.txt", Path(io) / "stderr.txt"
        env = clean_environment()
        env["TMPDIR"] = env["TEMP"] = env["TMP"] = work
        env["HOME"] = env["USERPROFILE"] = work
        env["MPLCONFIGDIR"] = work
        options: dict = {"start_new_session": True} if os.name == "posix" else {
            "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        timed_out = False
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            process = subprocess.Popen(
                # -s: no per-user packages; -S is not used because the course packages are found through site.
                [sys.executable, "-s", "-B", "-X", "utf8", str(script)],
                cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err, **options,
            )
            try:
                process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill(process)
            except BaseException:
                _kill(process)
                raise
        stdout, stderr = _read_capped(out_path), _read_capped(err_path)
        stderr = stderr.replace(str(script), "script.py")
    seconds = time.perf_counter() - started
    if timed_out:
        note = f"Stopped: the script ran longer than the limit of {timeout_s:g} s and was killed."
        stderr = (stderr.rstrip() + "\n" + note).lstrip()
        return ScriptResult(stdout, stderr, None, True, False, seconds)
    return ScriptResult(stdout, stderr, process.returncode, False, False, seconds)
