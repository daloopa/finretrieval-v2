"""Windows support (FinRetrieval v2): the macOS/Linux paths behave as before; the Windows branches
are exercised with stand-ins for msvcrt and taskkill, since CI runs on Linux."""
import os
import subprocess
import sys
import types

import pytest

from finretrieval_v2.harness import platform_compat as pc

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="macOS/Linux path: fcntl and os.killpg don't exist on Windows")
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="real msvcrt and taskkill: Windows only")


@posix_only
def test_posix_lock_is_exclusive(tmp_path):
    a = (tmp_path / "x.lock").open("a")
    pc.try_exclusive_lock(a, windows=False)
    b = (tmp_path / "x.lock").open("a")
    with pytest.raises(BlockingIOError):
        pc.try_exclusive_lock(b, windows=False)
    a.close(); b.close()


def test_windows_lock_uses_msvcrt_and_maps_errors(tmp_path, monkeypatch):
    calls = []
    held = {"locked": False}

    def locking(fd, mode, n):
        calls.append((mode, n))
        if held["locked"]:
            raise OSError(36, "Resource deadlock avoided")
        held["locked"] = True
    monkeypatch.setitem(sys.modules, "msvcrt", types.SimpleNamespace(locking=locking, LK_NBLCK=2))
    a = (tmp_path / "w.lock").open("a")
    pc.try_exclusive_lock(a, windows=True)
    with pytest.raises(BlockingIOError):                  # held elsewhere -> BlockingIOError, as fcntl
        pc.try_exclusive_lock((tmp_path / "w.lock").open("a"), windows=True)
    assert calls == [(2, 1), (2, 1)]


def test_group_kwargs():
    assert pc.new_group_kwargs(windows=False) == {"start_new_session": True}
    assert "creationflags" in pc.new_group_kwargs(windows=True)


def test_terminate_tree_windows_uses_taskkill_tree():
    seen = []
    pc.terminate_tree(1234, windows=True, runner=lambda cmd, **kw: seen.append(cmd))
    assert seen == [["taskkill", "/PID", "1234", "/T", "/F"]]


@posix_only
def test_terminate_tree_posix_kills_the_group():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    pc.terminate_tree(p.pid, windows=False)
    assert p.wait(timeout=10) != 0


@windows_only
def test_windows_lock_is_exclusive_for_real(tmp_path):
    # the real msvcrt lock: a second handle on the same file can't take it while the first holds it
    a = (tmp_path / "real.lock").open("a")
    pc.try_exclusive_lock(a, windows=True)
    b = (tmp_path / "real.lock").open("a")
    with pytest.raises(BlockingIOError):
        pc.try_exclusive_lock(b, windows=True)
    a.close(); b.close()
    c = (tmp_path / "real.lock").open("a")                 # released on close: can be taken again
    pc.try_exclusive_lock(c, windows=True)
    c.close()


@windows_only
def test_terminate_tree_windows_for_real():
    # a child that starts a grandchild, as `uv run` starts python; taskkill /T must end both
    code = ("import subprocess, sys, time; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code], **pc.new_group_kwargs(windows=True))
    import time
    time.sleep(2)                                          # let the grandchild start
    pc.terminate_tree(p.pid, windows=True)
    assert p.wait(timeout=10) != 0


def test_no_fcntl_at_import_time():
    # importing the orchestrator and the harness CLI must not need fcntl (absent on Windows)
    import importlib
    saved = sys.modules.pop("fcntl", None)
    sys.modules["fcntl"] = None                           # any `import fcntl` now raises ImportError
    try:
        for m in ("finretrieval_v2.harness.orchestration.harness_matrix",
                  "finretrieval_v2.harness.collection.collectors.harness.cli_args"):
            sys.modules.pop(m, None)
            importlib.import_module(m)
    finally:
        del sys.modules["fcntl"]
        if saved is not None:
            sys.modules["fcntl"] = saved
        for m in ("finretrieval_v2.harness.orchestration.harness_matrix",
                  "finretrieval_v2.harness.collection.collectors.harness.cli_args"):
            sys.modules.pop(m, None)
