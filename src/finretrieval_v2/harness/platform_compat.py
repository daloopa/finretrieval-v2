"""Windows support for the orchestrator and harness (FinRetrieval v2, Nov 2026).

The harness was written on macOS. Three things it uses don't exist on Windows: fcntl file locks,
process groups (os.killpg) and asyncio signal handlers. On macOS and Linux every function here
does exactly what the original code did; only the Windows branches are new.
"""
from __future__ import annotations

import os
import subprocess
import sys
from typing import IO


def is_windows() -> bool:
    return os.name == "nt"


def try_exclusive_lock(handle: IO, windows: bool | None = None) -> None:
    """Exclusive, non-blocking lock on an open file. Raises BlockingIOError if it's held.

    macOS/Linux: fcntl.flock, as before. Windows: msvcrt.locking on the first byte (a region
    past the end of an empty file can be locked on Windows)."""
    windows = is_windows() if windows is None else windows
    if windows:
        import msvcrt
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as err:
            raise BlockingIOError(str(err)) from err
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def new_group_kwargs(windows: bool | None = None) -> dict:
    """Extra arguments to start a child in its own process group.

    macOS/Linux: start_new_session=True, as before. Windows: CREATE_NEW_PROCESS_GROUP, so a
    Ctrl+C in the console reaches the orchestrator only (it then decides whether running jobs
    finish or stop), as a SIGINT does on macOS."""
    windows = is_windows() if windows is None else windows
    if windows:
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)}
    return {"start_new_session": True}


def terminate_tree(pid: int, windows: bool | None = None, runner=subprocess.run) -> None:
    """Terminate a child and everything it started.

    macOS/Linux: SIGTERM to its process group, as before. Windows: taskkill /T (the process tree;
    `uv run` starts python as a child) /F."""
    windows = is_windows() if windows is None else windows
    if windows:
        runner(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
    else:
        import signal
        os.killpg(pid, signal.SIGTERM)
