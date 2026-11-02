from __future__ import annotations

import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

_SANDBOX_PRELUDE = """\
import sys
sys.dont_write_bytecode = True
{path_setup}
_BLOCKED_SOCKET_EVENTS = (
    "socket.__new__",
    "socket.connect",
    "socket.connect_ex",
    "socket.bind",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.gethostbyname_ex",
    "socket.gethostbyaddr",
    "socket.getnameinfo",
    "socket.sendmsg",
    "socket.sendto",
)
_BLOCKED_FS_EVENTS = (
    "os.mkdir",
    "os.remove",
    "os.rename",
    "os.replace",
    "os.rmdir",
    "os.link",
    "os.symlink",
    "os.truncate",
    "shutil.copyfile",
    "shutil.copymode",
    "shutil.copystat",
    "shutil.move",
)
_WRITE_MODE_CHARS = set("wax+")


def _audit(event, args):
    if event in _BLOCKED_SOCKET_EVENTS:
        raise PermissionError("blocked network activity: " + event)
    if event in _BLOCKED_FS_EVENTS:
        raise PermissionError("blocked filesystem mutation: " + event)
    if event == "open":
        path, mode, flags = args
        if mode and (_WRITE_MODE_CHARS & set(mode)):
            raise PermissionError("blocked filesystem write via open: " + repr(path))


sys.addaudithook(_audit)
"""


def _sandbox_script(module_name: str, extra_sys_path: Path | None = None) -> str:
    path_setup = f"sys.path.insert(0, {str(extra_sys_path)!r})" if extra_sys_path else ""
    prelude = _SANDBOX_PRELUDE.format(path_setup=path_setup)
    return (
        prelude
        + "\nimport importlib\n"
        + f"_module = importlib.import_module({module_name!r})\n"
        + "print('SANDBOX_IMPORT_OK')\n"
        + "print(getattr(_module, '__file__', ''))\n"
    )


def _run_sandboxed_import(
    cwd: Path, module_name: str, extra_sys_path: Path | None = None
) -> subprocess.CompletedProcess[str]:
    script = _sandbox_script(module_name, extra_sys_path)
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=30,
    )


def _write_probe_module(probe_dir: Path, name: str, body: str) -> None:
    probe_dir.mkdir(parents=True, exist_ok=True)
    (probe_dir / f"{name}.py").write_text(body, encoding="utf-8")


def test_strata_import_is_sandboxed(tmp_path):
    cwd = tmp_path / "cwd"
    cwd.mkdir()

    result = _run_sandboxed_import(cwd, "strata")

    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[0] == "SANDBOX_IMPORT_OK"

    package_file = Path(lines[1]).resolve()
    assert package_file.parent.name == "strata"
    assert "src" in package_file.parent.parts

    assert list(cwd.iterdir()) == []


def test_sandbox_rejects_socket_creation(tmp_path):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    probe_dir = tmp_path / "probes"
    _write_probe_module(
        probe_dir,
        "evil_socket",
        "import socket\nsocket.socket(socket.AF_INET, socket.SOCK_STREAM)\n",
    )

    result = _run_sandboxed_import(cwd, "evil_socket", extra_sys_path=probe_dir)

    assert result.returncode != 0
    assert "blocked network activity" in result.stderr
    assert list(cwd.iterdir()) == []


def test_sandbox_rejects_dns_resolution(tmp_path):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    probe_dir = tmp_path / "probes"
    _write_probe_module(
        probe_dir,
        "evil_dns",
        "import socket\nsocket.getaddrinfo('example.invalid', 80)\n",
    )

    result = _run_sandboxed_import(cwd, "evil_dns", extra_sys_path=probe_dir)

    assert result.returncode != 0
    assert "blocked network activity" in result.stderr
    assert list(cwd.iterdir()) == []


def test_sandbox_rejects_relative_write(tmp_path):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    probe_dir = tmp_path / "probes"
    _write_probe_module(
        probe_dir,
        "evil_write_rel",
        "open('probe_rel.txt', 'w').close()\n",
    )

    result = _run_sandboxed_import(cwd, "evil_write_rel", extra_sys_path=probe_dir)

    assert result.returncode != 0
    assert "blocked filesystem write" in result.stderr
    assert not (cwd / "probe_rel.txt").exists()


def test_sandbox_rejects_absolute_write_outside_cwd(tmp_path):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    probe_dir = tmp_path / "probes"

    target = Path(tempfile.gettempdir()) / f"strata_probe_{uuid.uuid4().hex}.txt"
    try:
        _write_probe_module(
            probe_dir,
            "evil_write_abs",
            f"open({str(target)!r}, 'w').close()\n",
        )

        result = _run_sandboxed_import(cwd, "evil_write_abs", extra_sys_path=probe_dir)

        assert result.returncode != 0
        assert "blocked filesystem write" in result.stderr
        assert not target.exists()
    finally:
        if target.exists():
            target.unlink()
