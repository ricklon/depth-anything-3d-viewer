import hashlib
import subprocess
from pathlib import Path

import pytest

from da3d.cli import bootstrap


def test_bootstrap_dry_run_prints_expected_commands(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "PROJECT_ROOT", tmp_path)

    bootstrap.main(["--dry-run", "--skip-status"])

    output = capsys.readouterr().out
    assert "$ uv sync --python 3.12 --extra screen" in output
    assert (
        "$ git clone --no-checkout https://github.com/DepthAnything/Video-Depth-Anything "
        in output
    )
    assert f"checkout --detach {bootstrap.DEFAULT_VDA_REF}" in output
    assert "$ curl --fail -L -o " in output


def test_bootstrap_skips_existing_vda_and_checkpoint(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "PROJECT_ROOT", tmp_path)
    vendor_dir = tmp_path / "vendor" / "Video-Depth-Anything"
    (vendor_dir / "video_depth_anything").mkdir(parents=True)
    checkpoints_dir = tmp_path / "checkpoints"
    checkpoints_dir.mkdir()
    (checkpoints_dir / "video_depth_anything_vits.pth").write_bytes(b"checkpoint")

    commands = []

    def fake_run(command, cwd, check):
        commands.append(command)

    monkeypatch.setattr(bootstrap.subprocess, "run", fake_run)

    bootstrap.main(["--skip-status"])

    output = capsys.readouterr().out
    assert "[OK] Video-Depth-Anything source exists" in output
    assert "[OK] Checkpoint exists" in output
    assert commands == [["uv", "sync", "--python", "3.12", "--extra", "screen"]]


def test_bootstrap_rejects_invalid_existing_vendor_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "PROJECT_ROOT", tmp_path)
    vendor_dir = tmp_path / "vendor" / "Video-Depth-Anything"
    vendor_dir.mkdir(parents=True)
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda command, cwd, check: None)

    try:
        bootstrap.main(["--skip-status", "--skip-checkpoint"])
    except SystemExit as exc:
        assert "does not contain video_depth_anything" in str(exc)
    else:
        raise AssertionError("Expected bootstrap to reject invalid vendor directory")


def download(monkeypatch, tmp_path, content, expected_sha256):
    """Run ensure_checkpoint with curl replaced; content=None simulates an HTTP error."""

    def fake_run(command, cwd, check):
        if content is None:
            raise subprocess.CalledProcessError(22, command)
        Path(command[command.index("-o") + 1]).write_bytes(content)

    monkeypatch.setattr(bootstrap.subprocess, "run", fake_run)
    bootstrap.ensure_checkpoint(
        tmp_path, "model.pth", "https://example.test/model.pth", expected_sha256, True, False
    )


def test_checkpoint_is_installed_after_verification(tmp_path, monkeypatch):
    download(monkeypatch, tmp_path, b"weights", hashlib.sha256(b"weights").hexdigest())

    assert [path.name for path in tmp_path.iterdir()] == ["model.pth"]
    assert (tmp_path / "model.pth").read_bytes() == b"weights"


@pytest.mark.parametrize(
    ("content", "error"),
    [(b"<html>error</html>", SystemExit), (None, subprocess.CalledProcessError)],
)
def test_failed_download_keeps_existing_checkpoint(tmp_path, monkeypatch, content, error):
    (tmp_path / "model.pth").write_bytes(b"good")

    with pytest.raises(error):
        download(monkeypatch, tmp_path, content, hashlib.sha256(b"weights").hexdigest())

    assert [path.name for path in tmp_path.iterdir()] == ["model.pth"]
    assert (tmp_path / "model.pth").read_bytes() == b"good"
