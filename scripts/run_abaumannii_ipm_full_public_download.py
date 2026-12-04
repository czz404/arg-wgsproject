#!/usr/bin/env python3
"""Compatibility wrapper for the A. baumannii mainline download task.

The config-driven runner is the source of truth now. This wrapper remains so
older notes and commands still work, but it simply forwards to the common
task runner with the A. baumannii task id.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from wgs_project_paths import REPO_DIR


def main() -> None:
    cmd = [
        sys.executable,
        "scripts/run_mainline_download_task.py",
        "--task",
        "abaumannii_carbapenem_public",
    ]

    passthrough_args = [
        "--dry-run",
        "--allow-not-runnable",
        "--force",
        "--force-prepare",
        "--skip-prepare",
        "--skip-ncbi",
        "--skip-bvbrc",
        "--skip-qc",
        "--no-manifest-resume",
    ]
    for arg in passthrough_args:
        if arg in sys.argv[1:]:
            cmd.append(arg)

    # Preserve any explicit runner overrides not covered above.
    for key in (
        "--config",
    ):
        if key in sys.argv[1:]:
            idx = sys.argv.index(key)
            cmd.extend(sys.argv[idx : idx + 2])

    subprocess.run(cmd, cwd=str(REPO_DIR), check=True)


if __name__ == "__main__":
    main()
