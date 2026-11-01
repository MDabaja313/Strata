import importlib
import socket
from pathlib import Path


def test_strata_imports_as_installed_src_package(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def _blocked_socket(*_args, **_kwargs):
        raise AssertionError("network access attempted during strata import")

    monkeypatch.setattr(socket, "socket", _blocked_socket)

    import strata

    importlib.reload(strata)

    package_root = Path(strata.__file__).resolve().parent
    assert package_root.name == "strata"
    assert "src" in package_root.parts

    assert list(tmp_path.iterdir()) == []
