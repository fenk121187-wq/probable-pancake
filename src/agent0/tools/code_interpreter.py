"""Safe code execution stub used by Executor's multi-turn rollout.

This file intentionally contains a minimal, cautious implementation. Executing
arbitrary code is dangerous; replace the `execute_code` stub with a sandboxed
executor (e.g., Docker, Firejail, remote runner) before running untrusted code.
"""
import subprocess
import shlex
from typing import Tuple


def execute_code(code: str, timeout: int = 5) -> Tuple[str, str, str]:
    """Execute `code` in a subprocess python -c invocation and return (stdout, stderr, tag).

    NOTE: This is a simple, unsafe placeholder. Do not use with untrusted inputs.
    """
    try:
        cmd = ["python3", "-c", code]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        stdout = proc.stdout
        stderr = proc.stderr
        tag = "```output\n" + stdout + "\n```" if stdout else "```output\n(no output)\n```"
        return stdout, stderr, tag
    except Exception as e:
        return "", str(e), "```output\n(error)\n```"
