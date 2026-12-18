#!/usr/bin/env python3
"""Bootstrap local runtime dependencies for Depth-Anything-3D."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VDA_REPO = "https://github.com/DepthAnything/Video-Depth-Anything"
# Reviewed upstream commit. Bump deliberately: this code is imported and executed.
DEFAULT_VDA_REF = "4f5ae23172ba60fd7bc11ef671cca678842c7072"
DEFAULT_CHECKPOINT_URL = (
    "https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/"
    "video_depth_anything_vits.pth"
)
DEFAULT_CHECKPOINT_SHA256 = "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609"


def run_command(command: list[str], dry_run: bool = False) -> None:
    """Run a command from the project root."""
    print("$ " + " ".join(command), flush=True)
    if dry_run:
        return
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def ensure_uv_environment(python_version: str, install_screen: bool, dry_run: bool) -> None:
    """Sync the uv environment with the expected Python version."""
    command = ["uv", "sync", "--python", python_version]
    if install_screen:
        command.extend(["--extra", "screen"])
    run_command(command, dry_run=dry_run)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_vda_source(
    vendor_dir: Path, repo_url: str, ref: str | None, dry_run: bool
) -> None:
    """Clone the unpackaged Video-Depth-Anything source if it is missing."""
    package_dir = vendor_dir / "video_depth_anything"
    if package_dir.exists():
        print(f"[OK] Video-Depth-Anything source exists at {vendor_dir}", flush=True)
        return

    if vendor_dir.exists():
        raise SystemExit(
            f"{vendor_dir} already exists but does not contain video_depth_anything. "
            "Remove it first, then rerun bootstrap."
        )

    vendor_dir.parent.mkdir(parents=True, exist_ok=True)
    if not ref:
        run_command(["git", "clone", repo_url, str(vendor_dir)], dry_run=dry_run)
        return
    # Delay the checkout so a failed pin never leaves unpinned code in place.
    run_command(["git", "clone", "--no-checkout", repo_url, str(vendor_dir)], dry_run=dry_run)
    run_command(["git", "-C", str(vendor_dir), "checkout", "--detach", ref], dry_run=dry_run)


def ensure_checkpoint(
    checkpoints_dir: Path,
    checkpoint_name: str,
    checkpoint_url: str,
    expected_sha256: str | None,
    force: bool,
    dry_run: bool,
) -> None:
    """Download the default realtime checkpoint if it is missing."""
    checkpoint_path = checkpoints_dir / checkpoint_name
    if checkpoint_path.exists() and checkpoint_path.stat().st_size > 0 and not force:
        size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
        print(f"[OK] Checkpoint exists at {checkpoint_path} ({size_mb:.1f}MB)", flush=True)
        return

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    # Download beside the target and only move it into place once it is verified.
    partial_path = checkpoint_path.with_name(checkpoint_path.name + ".part")
    try:
        run_command(
            ["curl", "--fail", "-L", "-o", str(partial_path), checkpoint_url],
            dry_run=dry_run,
        )
        if dry_run:
            return
        if expected_sha256:
            actual = sha256_of(partial_path)
            if actual != expected_sha256.lower():
                raise SystemExit(
                    f"Checksum mismatch for {checkpoint_url}\n"
                    f"  expected {expected_sha256}\n  got      {actual}"
                )
        os.replace(partial_path, checkpoint_path)
    finally:
        partial_path.unlink(missing_ok=True)


def run_status(python_version: str, dry_run: bool) -> None:
    """Run the status command after setup."""
    run_command(["uv", "run", "--python", python_version, "da3d", "status"], dry_run=dry_run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bootstrap Depth-Anything-3D runtime dependencies.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--python",
        default="3.12",
        help="Python version to use for uv sync/run. 3.13 is untested.",
    )
    parser.add_argument(
        "--vendor-dir",
        type=Path,
        default=Path("vendor/Video-Depth-Anything"),
        help="Local Video-Depth-Anything checkout path.",
    )
    parser.add_argument(
        "--vda-repo",
        default=DEFAULT_VDA_REPO,
        help="Video-Depth-Anything git repository URL.",
    )
    parser.add_argument(
        "--vda-ref",
        help="Commit or tag to check out. Defaults to a reviewed commit for the default repo.",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory for model checkpoints.",
    )
    parser.add_argument(
        "--checkpoint-name",
        default="video_depth_anything_vits.pth",
        help="Checkpoint filename to create.",
    )
    parser.add_argument(
        "--checkpoint-url",
        default=DEFAULT_CHECKPOINT_URL,
        help="Checkpoint download URL.",
    )
    parser.add_argument(
        "--checkpoint-sha256",
        help="Expected checkpoint SHA-256. Known automatically for the default URL.",
    )
    parser.add_argument(
        "--no-screen-extra",
        action="store_true",
        help="Skip installing the screen capture extra.",
    )
    parser.add_argument(
        "--skip-vda",
        action="store_true",
        help="Skip cloning Video-Depth-Anything.",
    )
    parser.add_argument(
        "--skip-checkpoint",
        action="store_true",
        help="Skip downloading the default checkpoint.",
    )
    parser.add_argument(
        "--skip-status",
        action="store_true",
        help="Skip the final da3d status check.",
    )
    parser.add_argument(
        "--force-checkpoint",
        action="store_true",
        help="Redownload the checkpoint if it already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without running them.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    print("Bootstrapping Depth-Anything-3D", flush=True)
    print(f"Project root: {PROJECT_ROOT}", flush=True)

    ensure_uv_environment(
        python_version=args.python,
        install_screen=not args.no_screen_extra,
        dry_run=args.dry_run,
    )

    vendor_dir = args.vendor_dir
    if not vendor_dir.is_absolute():
        vendor_dir = PROJECT_ROOT / vendor_dir
    if not args.skip_vda:
        vda_ref = args.vda_ref
        if vda_ref is None and args.vda_repo == DEFAULT_VDA_REPO:
            vda_ref = DEFAULT_VDA_REF
        ensure_vda_source(
            vendor_dir=vendor_dir,
            repo_url=args.vda_repo,
            ref=vda_ref,
            dry_run=args.dry_run,
        )

    checkpoints_dir = args.checkpoints_dir
    if not checkpoints_dir.is_absolute():
        checkpoints_dir = PROJECT_ROOT / checkpoints_dir
    if not args.skip_checkpoint:
        checkpoint_sha256 = args.checkpoint_sha256
        if checkpoint_sha256 is None and args.checkpoint_url == DEFAULT_CHECKPOINT_URL:
            checkpoint_sha256 = DEFAULT_CHECKPOINT_SHA256
        ensure_checkpoint(
            checkpoints_dir=checkpoints_dir,
            checkpoint_name=args.checkpoint_name,
            checkpoint_url=args.checkpoint_url,
            expected_sha256=checkpoint_sha256,
            force=args.force_checkpoint,
            dry_run=args.dry_run,
        )

    if not args.skip_status:
        run_status(python_version=args.python, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
