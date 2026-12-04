#!/usr/bin/env python3
"""Drug-generic entry point for MLST-stratified train/test splitting.

This wrapper keeps command names readable for CAZ/CPM/CIP runs while reusing the
backward-compatible implementation in ``split_ipm_by_mlst.py``.
"""

from split_ipm_by_mlst import main


if __name__ == "__main__":
    main()
