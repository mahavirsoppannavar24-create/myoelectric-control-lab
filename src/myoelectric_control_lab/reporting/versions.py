from __future__ import annotations

import platform
import subprocess

import matplotlib
import numpy
import scipy
import sklearn

from myoelectric_control_lab import __version__


def collect_versions() -> dict[str, str | None]:
    return {
        "myoelectric_control_lab": __version__,
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "git_commit": _git_commit(),
    }


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return completed.stdout.strip()

