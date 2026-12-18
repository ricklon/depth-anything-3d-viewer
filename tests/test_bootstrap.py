from da3d.cli import bootstrap


def test_bootstrap_dry_run_prints_expected_commands(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "PROJECT_ROOT", tmp_path)

    bootstrap.main(["--dry-run", "--skip-status"])

    output = capsys.readouterr().out
    assert "$ uv sync --python 3.12 --extra screen" in output
    assert (
        "$ git clone https://github.com/DepthAnything/Video-Depth-Anything "
        in output
    )
    assert "$ curl -L -o " in output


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
