"""Safe code execution stub.

This module provides a placeholder for executing code snippets safely. **DO NOT** use
this stub to execute untrusted code in production. Consider containers, Firejail,
or remote sandboxes for real execution.
"""
import subprocess
from typing import Tuple


def execute_code(code: str, timeout: int = 5) -> Tuple[str, str, str]:
    """Execute Python code in a subprocess and return (stdout, stderr, tag).

    This is a minimal example that writes `code` to a temporary file and runs
    `python` on it. It is intended only for local experiments.
    """
    try:
        proc = subprocess.run(["python", "-c", code], capture_output=True, text=True, timeout=timeout)
        stdout = proc.stdout
        stderr = proc.stderr
        tag = "```output\n" + stdout + "\n```"
        return stdout, stderr, tag
    except subprocess.TimeoutExpired as e:
        return "", str(e), "```output\nTIMEOUT\n```"
