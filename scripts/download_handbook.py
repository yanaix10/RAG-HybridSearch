#!/usr/bin/env python3
"""Download 400+ real company handbook Markdown docs from PostHog's public handbook."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_URL = "https://github.com/PostHog/posthog.com.git"
SPARSE_SUBDIR = "contents/handbook"


def download_posthog_handbook(target_dir: Path, force: bool = False) -> int:
    """Fetch PostHog handbook markdown/mdx docs via git sparse-checkout."""
    if target_dir.exists() and not force:
        existing = list(target_dir.rglob("*.md")) + list(target_dir.rglob("*.mdx"))
        if len(existing) >= 200:
            print(f"[download] Found {len(existing)} existing docs in {target_dir}; skipping download (use --force to refresh).")
            return len(existing)

    with tempfile.TemporaryDirectory(prefix="posthog_handbook_") as tmp:
        tmp_repo = Path(tmp) / "posthog.com"
        print(f"[download] Sparse-cloning {SPARSE_SUBDIR} from {REPO_URL}...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                REPO_URL,
                str(tmp_repo),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(tmp_repo), "sparse-checkout", "set", SPARSE_SUBDIR],
            check=True,
        )

        src_dir = tmp_repo / SPARSE_SUBDIR
        if not src_dir.exists():
            raise RuntimeError(f"Expected directory not found: {src_dir}")

        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        for ext in ("*.md", "*.mdx"):
            for src_file in src_dir.rglob(ext):
                rel = src_file.relative_to(src_dir)
                dst_file = target_dir / rel
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                count += 1

    print(f"[download] Successfully synced {count} handbook documents to {target_dir}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PostHog public handbook docs.")
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path("data/handbook"),
        help="Destination directory for downloaded handbook docs.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if docs exist.")
    args = parser.parse_args()
    download_posthog_handbook(args.target_dir, force=args.force)


if __name__ == "__main__":
    main()
